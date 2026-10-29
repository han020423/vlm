"""프레임 단위 '통로 안에 사람이 한 명이라도 있나' yes/no 비교(Jetson). 한 항목만 바꾼다.

- P0: 좌표 없음
- P1: P0 맨 앞에 탐지된 사람 전원의 박스(0~1000 비율)·거리 목록만 추가
정답은 사용자가 고른 labels_any_person.json(--labels)이 있을 때만 채점한다.
실행: .venv-edgellm/bin/python evaluation/compare_any_person.py --frames <폴더> --out <폴더> [--labels ...] [--score-only]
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

P0 = """Look at the floor passage straight ahead of the camera.
Is any person standing on the open floor of that passage?
Return ONLY one word:
yes: at least one person stands on that open floor.
no: no person stands on it.
Judge position only. No explanation."""
HEADER = 'Detected people (box as [x1, y1, x2, y2] on a 0-1000 scale, distance from the camera):'
GUIDE = ('regex', '(yes|no)')


def people_block(people):
    lines = []
    for i, p in enumerate(people, 1):
        line = f"- person {i}: [{', '.join(str(v) for v in p['box1000'])}]"
        if p.get('distance_m'):
            line += f", about {p['distance_m']:.1f} m away"
        lines.append(line)
    return HEADER + '\n' + '\n'.join(lines) + '\n'


def prompts(frame):
    return {'P0': P0, 'P1': people_block(frame['people']) + P0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--score-only', action='store_true')
    args = parser.parse_args()
    if args.score_only:
        rows = json.loads((args.out / 'rows.json').read_text())
    else:
        from experimental.server import LLM, SamplingParams
        frames = json.loads((args.frames / 'frames.json').read_text())
        model = LLM(model=str((ROOT / 'models/qwen3vl2b_int4_awq_128').resolve()), cache_dir=str((ROOT / 'models/edgellm').resolve()),
                    engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                    max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
        rows = []
        try:
            first = 'data:image/png;base64,' + base64.b64encode((args.frames / frames[0]['file']).read_bytes()).decode()
            ask(model, SamplingParams, first, P0, GUIDE, False)  # 첫 호출 준비 시간을 측정에서 뺀다
            for f in frames:
                uri = 'data:image/png;base64,' + base64.b64encode((args.frames / f['file']).read_bytes()).decode()
                for name, text in prompts(f).items():
                    r = ask(model, SamplingParams, uri, text, GUIDE, False)
                    rows.append(dict(file=f['file'], people=len(f['people']), variant=name, prompt=text, **r))
        finally:
            model.close()
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'rows.json').write_text(json.dumps(rows, indent=1))
    summary = {v: dict(answers=dict(collections.Counter(r['answer'] for r in rows if r['variant'] == v)),
                       ms_mean=st.mean(r['ms'] for r in rows if r['variant'] == v),
                       prompt_tokens_mean=st.mean(r['prompt_tokens'] for r in rows if r['variant'] == v))
               for v in ('P0', 'P1')}
    summary['P0_sha256'] = hashlib.sha256(P0.encode()).hexdigest()[:12]
    if args.labels:
        labels = json.loads(args.labels.read_text(encoding='utf-8'))['labels']
        for v in ('P0', 'P1'):
            rs = [r for r in rows if r['variant'] == v and r['file'] in labels]
            summary[v]['score'] = dict(labeled=len(rs), correct=sum(r['answer'] == labels[r['file']] for r in rs),
                                       confusion=dict(collections.Counter(f"{labels[r['file']]}->{r['answer']}" for r in rs)),
                                       multi_person_correct=f"{sum(r['answer'] == labels[r['file']] for r in rs if r['people'] > 1)}/"
                                                            f"{sum(1 for r in rs if r['people'] > 1)}")
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
