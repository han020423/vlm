"""B1·C1 문구 수정 전후 비교(Jetson). 한 질의에 한 항목만 바꾼다. 정확도 정답은 없다(답 분포·지연·사람 확인용).

- B1: 예시 단어(box, pallet, trolley, ladder)만 뺀다.
- C1: unknown의 뜻만 적는다(통로 바닥 자체가 안 보일 때만).
실행: .venv-edgellm/bin/python evaluation/compare_b1_c1.py --frames <폴더> --out <폴더>
"""
import argparse
import base64
import collections
import hashlib
import json
from pathlib import Path
import statistics as st
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.measure_query_latency import B1 as B1_OLD, C1 as C1_OLD, ask

B1_NEW = """Look at the object {POS}.
What is it? Answer with ONE common English noun.
Use only visible evidence. No other words."""
C1_NEW = """Look at the floor in the passage ahead.
Is there liquid, debris, a cable, a hose or fallen goods lying on it?
Do not count floor markings, shadows or reflections.
Return ONLY one word:
yes: such an item is visible on the passage floor.
no: the passage floor is visible and no such item is on it.
unknown: the passage floor itself cannot be seen.
No explanation."""
VARIANTS = {'C1_old': (C1_OLD, ('regex', '(yes|no|unknown)')), 'C1_new': (C1_NEW, ('regex', '(yes|no|unknown)')),
            'B1_old': (B1_OLD, ('regex', '[a-z]{2,20}')), 'B1_new': (B1_NEW, ('regex', '[a-z]{2,20}'))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--passes', type=int, default=2)
    args = parser.parse_args()
    from experimental.server import LLM, SamplingParams
    frames = json.loads((args.frames / 'frames.json').read_text())
    uris = {f['file']: 'data:image/png;base64,' + base64.b64encode((args.frames / f['file']).read_bytes()).decode() for f in frames}
    model = LLM(model=str((ROOT / 'models/qwen3vl2b_int4_awq_128').resolve()), cache_dir=str((ROOT / 'models/edgellm').resolve()),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    for f in frames[:3]:
        ask(model, SamplingParams, uris[f['file']], C1_OLD, VARIANTS['C1_old'][1], False)
    rows = []
    for p in range(args.passes):
        for f in frames:
            for name, (text, guide) in VARIANTS.items():
                if name.startswith('B1') and f['kind'] != 'B1':
                    continue
                r = ask(model, SamplingParams, uris[f['file']], text.replace('{POS}', f['pos']), guide, False)
                rows.append(dict(pass_=p, file=f['file'], kind=f['kind'], pos=f['pos'], variant=name, **r))
    model.close()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'rows.json').write_text(json.dumps(rows, indent=1))
    summary = {}
    for name in VARIANTS:
        rs = [r for r in rows if r['variant'] == name]
        summary[name] = dict(n=len(rs), answers=dict(collections.Counter(r['answer'] for r in rs)),
                             ms_mean=st.mean(r['ms'] for r in rs), prompt_tokens=rs[0]['prompt_tokens'],
                             sha256=hashlib.sha256(VARIANTS[name][0].encode()).hexdigest()[:12],
                             repeat_same=sum(1 for r in rs if r['pass_'] == 1 and r['answer'] == next(
                                 x['answer'] for x in rs if x['pass_'] == 0 and x['file'] == r['file'])))
    summary['b1_per_frame'] = {f['file']: dict(pos=f['pos'], old=next(r['answer'] for r in rows if r['file'] == f['file'] and r['variant'] == 'B1_old'),
                                               new=next(r['answer'] for r in rows if r['file'] == f['file'] and r['variant'] == 'B1_new'))
                               for f in frames if f['kind'] == 'B1'}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
