"""질의 v1(src/vlm_amr_queries.py)을 더 많은 사진으로 돌린다(Jetson).

- 확정110장: A1 + C1. A1은 확정 경로 정답(expected_states.path)과 비교한다. C1은 정답이 없어 답 분포만 남긴다.
- 실시간 기록 프레임(--frames, latency_frames.py 출력): A1 + C1 + B2(사람) 또는 B1(미등록 물체). 정답 없음.
실행: .venv-edgellm/bin/python evaluation/run_vlm_amr_v1.py --frames <폴더> --out <폴더>
"""
import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fast_queries import prepare_queries, query_settings, query_policy, word_token_id
from src.fast_state import encode_file
from src import vlm_amr_queries as V

MODE = 'path512_v2'
DATASETS = {'old50': ROOT / 'data/evaluation50_states_confirmed_20261014/annotations_user_review_20261016.json',
            'dev60': ROOT / 'data/video_binary_holdout_20261015/annotations_user_review_20261016.json'}


def ask(model, sp, uri, text, guide, bias=None):
    started = time.perf_counter()
    options = {'logit_bias': bias} if bias else {}
    reply = model.chat([{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': uri}},
                                                     {'type': 'text', 'text': text}]}],
                       sp(max_tokens=8, temperature=0, top_k=-1, seed=1, reuse_context=False,
                          guided_decoding=guide, **options))
    return dict(answer=reply.text, finish=reply.finish_reason, ms=(time.perf_counter() - started) * 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    from experimental.server import LLM, SamplingParams as sp
    model = LLM(model=str(ROOT / 'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    prepare_queries(model, MODE)
    _, a1_prompt, a1_labels = [q for q in query_settings(MODE) if q[0] == 'path'][0]
    a1_guide = ('regex', '(' + '|'.join(a1_labels) + ')')
    a1_bias = {word_token_id(str(model.bundle_dir), w): v for w, v in query_policy(MODE)['word_biases'].get('path', {}).items()}
    rows = []
    try:
        for dataset, path in DATASETS.items():
            ann = json.loads(path.read_text(encoding='utf-8'))
            assert ann['approved_for_evaluation']
            for ref in ann['images']:
                file = path.parent / ref['file']
                assert hashlib.sha256(file.read_bytes()).hexdigest() == ref['image_sha256']
                uri, _ = encode_file(file, 512, 'opencv_area')
                q = {'A1': ask(model, sp, uri, a1_prompt, a1_guide, a1_bias), 'C1': ask(model, sp, uri, V.C1, V.GUIDES['C1'])}
                rows.append(dict(set=dataset, number=ref['number'], file=ref['file'], path_gt=ref['expected_states']['path'], queries=q))
                print(dataset, ref['number'], ref['expected_states']['path'], {k: v['answer'] for k, v in q.items()}, flush=True)
        for f in json.loads((args.frames / 'frames.json').read_text()):
            uri = 'data:image/png;base64,' + base64.b64encode((args.frames / f['file']).read_bytes()).decode()
            q = {'A1': ask(model, sp, uri, a1_prompt, a1_guide, a1_bias), 'C1': ask(model, sp, uri, V.C1, V.GUIDES['C1'])}
            b = f['kind']
            q[b] = ask(model, sp, uri, getattr(V, b).replace('{POS}', f['pos']), V.GUIDES[b])
            rows.append(dict(set='live', file=f['file'], kind=b, pos=f['pos'], scene=f['scene'], target=f['target'], queries=q))
            print('live', f['file'], b, f['pos'], {k: v['answer'] for k, v in q.items()}, flush=True)
    finally:
        model.close()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'rows.json').write_text(json.dumps(rows, indent=1))
    summary = {'query_set': V.QUERY_SET,
               'prompt_sha256': {k: hashlib.sha256(getattr(V, k).encode()).hexdigest()[:12] for k in ('C1', 'B2', 'B1')}}
    for s in ('old50', 'dev60'):
        rs = [r for r in rows if r['set'] == s]
        summary[s] = dict(images=len(rs), a1_correct=sum(r['queries']['A1']['answer'] == r['path_gt'] for r in rs),
                          a1_confusion=dict(Counter(f"{r['path_gt']}->{r['queries']['A1']['answer']}" for r in rs)),
                          c1=dict(Counter(r['queries']['C1']['answer'] for r in rs)))
    live = [r for r in rows if r['set'] == 'live']
    summary['live'] = dict(frames=len(live), a1=dict(Counter(r['queries']['A1']['answer'] for r in live)),
                           c1=dict(Counter(r['queries']['C1']['answer'] for r in live)),
                           b2=dict(Counter(r['queries']['B2']['answer'] for r in live if 'B2' in r['queries'])),
                           b1=dict(Counter(r['queries']['B1']['answer'] for r in live if 'B1' in r['queries'])))
    ms = [v['ms'] for r in rows for v in r['queries'].values()]
    summary['query_ms_mean'] = sum(ms) / len(ms)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
