"""VLM 질의 구성별 지연 측정(Jetson). 답의 정확도는 재지 않는다(정답 없음).

조건
- base: 기존 path512_v2 세 질의(people·equipment·path), reuse_context=False
- v1: A1(path512_v2 경로) + C1(바닥 위험) + B(B2 사람 위치 또는 B1 미등록 물체 한 단어), reuse_context=False
- v1_reuse: v1과 같고 reuse_context=True, cache_generated_tokens=False (같은 이미지 앞부분 KV 재사용)
질의 문구: reports/vlm_prompt_config_v1_2026-10-26.md
실행: .venv-edgellm/bin/python evaluation/measure_query_latency.py --frames <폴더> --out <폴더>
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import statistics as st
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fast_queries import infer_queries, prepare_queries, query_settings, query_policy, word_token_id

MODE = 'path512_v2'
C1 = """Look at the floor in the passage ahead.
Is there liquid, debris, a cable, a hose or fallen goods lying on it?
Do not count floor markings, shadows or reflections.
Return ONLY one word: yes, no, unknown. No explanation."""
B2 = """Look at the person {POS}.
Where is the person relative to the floor passage the camera is facing?
Return ONLY one word:
in_path: the person stands on that floor passage.
beside: the person is at the edge of the passage, outside it but within a step.
away: the person is clearly outside the passage.
Judge position only. Do not guess movement or intent. No explanation."""
B1 = """Look at the object {POS}.
What is it? Answer with ONE common English noun, for example box, pallet, trolley, ladder.
Use only visible evidence. No other words."""


def ask(model, sp, uri, text, guide, reuse, bias=None):
    started = time.perf_counter()
    options = {'logit_bias': bias} if bias else {}
    if reuse:
        options['cache_generated_tokens'] = False
    reply = model.chat([{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': uri}},
                                                     {'type': 'text', 'text': text}]}],
                       sp(max_tokens=8, temperature=0, top_k=-1, seed=1, reuse_context=reuse,
                          guided_decoding=guide, **options))
    return dict(answer=reply.text, finish=reply.finish_reason, prompt_tokens=reply.prompt_tokens,
                ms=(time.perf_counter() - started) * 1000)


def v1_frame(model, sp, uri, frame, reuse):
    path_field, path_prompt, path_labels = [q for q in query_settings(MODE) if q[0] == 'path'][0]
    bias = {word_token_id(str(model.bundle_dir), w): v for w, v in query_policy(MODE)['word_biases'].get('path', {}).items()}
    calls = {'A1': ask(model, sp, uri, path_prompt, ('regex', '(' + '|'.join(path_labels) + ')'), reuse, bias),
             'C1': ask(model, sp, uri, C1, ('regex', '(yes|no|unknown)'), reuse)}
    if frame['kind'] == 'B2':
        calls['B2'] = ask(model, sp, uri, B2.replace('{POS}', frame['pos']), ('regex', '(in_path|beside|away)'), reuse)
    else:
        calls['B1'] = ask(model, sp, uri, B1.replace('{POS}', frame['pos']), ('regex', '[a-z]{2,20}'), reuse)
    return calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--passes', type=int, default=2)
    parser.add_argument('--checkpoint', default='models/qwen3vl2b_int4_awq_128')
    parser.add_argument('--engine-cache', default='models/edgellm')
    args = parser.parse_args()
    from experimental.server import LLM, SamplingParams
    frames = json.loads((args.frames / 'frames.json').read_text())
    uris = {f['file']: 'data:image/png;base64,' + base64.b64encode((args.frames / f['file']).read_bytes()).decode() for f in frames}
    model = LLM(model=str((ROOT / args.checkpoint).resolve()), cache_dir=str((ROOT / args.engine_cache).resolve()),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    prepare_queries(model, MODE)
    # 준비: 첫 실행 지연을 측정에서 뺀다.
    for f in frames[:3]:
        infer_queries(model, SamplingParams, uris[f['file']], MODE)
        v1_frame(model, SamplingParams, uris[f['file']], f, False)
    rows = []
    for p in range(args.passes):
        for condition in ('base', 'v1', 'v1_reuse'):
            for f in frames:
                started = time.perf_counter()
                if condition == 'base':
                    _, calls = infer_queries(model, SamplingParams, uris[f['file']], MODE)
                    per = {c['field']: dict(answer=c['response'], ms=c['inference_ms'], prompt_tokens=c['prompt_tokens']) for c in calls}
                else:
                    per = v1_frame(model, SamplingParams, uris[f['file']], f, condition == 'v1_reuse')
                rows.append(dict(pass_=p, condition=condition, file=f['file'], kind=f['kind'], pos=f['pos'],
                                 frame_ms=(time.perf_counter() - started) * 1000, queries=per))
    model.close()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'rows.json').write_text(json.dumps(rows, indent=1))
    summary = {}
    for condition in ('base', 'v1', 'v1_reuse'):
        rs = [r for r in rows if r['condition'] == condition]
        ms = sorted(r['frame_ms'] for r in rs)
        per_query = {}
        for r in rs:
            for q, v in r['queries'].items():
                per_query.setdefault(q, []).append(v['ms'])
        summary[condition] = dict(frames=len(rs), frame_ms_mean=st.mean(ms), frame_ms_p95=ms[int(.95 * (len(ms) - 1))],
                                  frame_ms_max=ms[-1], per_query_ms_mean={q: st.mean(v) for q, v in per_query.items()})
    # 재사용이 답을 바꾸는지 같은 프레임·같은 회차로 비교
    same = total = 0
    for r in rows:
        if r['condition'] != 'v1':
            continue
        other = next(x for x in rows if x['condition'] == 'v1_reuse' and x['file'] == r['file'] and x['pass_'] == r['pass_'])
        for q in r['queries']:
            total += 1
            same += r['queries'][q]['answer'] == other['queries'][q]['answer']
    summary['reuse_answer_match'] = f'{same}/{total}'
    summary['b1_answers'] = sorted({r['queries']['B1']['answer'] for r in rows if 'B1' in r['queries']})
    summary['prompt_sha256'] = {k: hashlib.sha256(v.encode()).hexdigest()[:12] for k, v in (('C1', C1), ('B2', B2), ('B1', B1))}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
