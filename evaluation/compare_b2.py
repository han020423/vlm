"""B2 문구 수정 전후 비교(Jetson). in_path 정의 한 줄만 바꾼다.

정답은 사용자가 확인 페이지에서 고른 labels.json(--labels)이 있을 때만 채점한다. 없으면 답만 남긴다.
실행: .venv-edgellm/bin/python evaluation/compare_b2.py --frames <폴더> --out <폴더> [--labels labels.json]
"""
import argparse
import base64
import collections
import hashlib
import json
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.measure_query_latency import ask
from src.vlm_amr_queries import B2 as B2_OLD, GUIDES

B2_NEW = B2_OLD.replace('in_path: the person stands on that floor passage.',
                        'in_path: the person stands on the open floor straight ahead of the camera.')
assert B2_NEW != B2_OLD
VARIANTS = {'B2_old': B2_OLD, 'B2_new': B2_NEW}


def score(rows, labels):
    out = {}
    for name in VARIANTS:
        rs = [r for r in rows if r['variant'] == name and r['file'] in labels]
        out[name] = dict(labeled=len(rs), correct=sum(r['answer'] == labels[r['file']] for r in rs),
                         confusion=dict(collections.Counter(f"{labels[r['file']]}->{r['answer']}" for r in rs)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--score-only', action='store_true', help='저장된 rows.json을 labels로 다시 채점만 한다(Jetson 불필요)')
    args = parser.parse_args()
    if args.score_only:
        rows = json.loads((args.out / 'rows.json').read_text())
    else:
        from experimental.server import LLM, SamplingParams
        frames = [f for f in json.loads((args.frames / 'frames.json').read_text()) if f['kind'] == 'B2']
        model = LLM(model=str((ROOT / 'models/qwen3vl2b_int4_awq_128').resolve()), cache_dir=str((ROOT / 'models/edgellm').resolve()),
                    engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                    max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
        rows = []
        try:
            for f in frames:
                uri = 'data:image/png;base64,' + base64.b64encode((args.frames / f['file']).read_bytes()).decode()
                for name, text in VARIANTS.items():
                    r = ask(model, SamplingParams, uri, text.replace('{POS}', f['pos']), GUIDES['B2'], False)
                    rows.append(dict(file=f['file'], pos=f['pos'], variant=name, **r))
        finally:
            model.close()
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'rows.json').write_text(json.dumps(rows, indent=1))
    summary = {name: dict(answers=dict(collections.Counter(r['answer'] for r in rows if r['variant'] == name)),
                          ms_mean=st.mean(r['ms'] for r in rows if r['variant'] == name),
                          sha256=hashlib.sha256(text.encode()).hexdigest()[:12]) for name, text in VARIANTS.items()}
    summary['per_frame'] = {r['file']: {v: x['answer'] for x in rows if x['file'] == r['file'] for v in [x['variant']]}
                            for r in rows}
    if args.labels:
        labels = json.loads(args.labels.read_text(encoding='utf-8'))['labels']
        summary['score'] = score(rows, labels)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_frame'}, indent=1))


if __name__ == '__main__':
    main()
