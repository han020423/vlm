"""4B status 문구 비교: --variants의 STATUS_LINES 키들을 노트북 시험 판단 장면에 같은 입력으로 묻는다(11/17 amr_cable vs amr_strict).

여러 시험은 --data를 여러 번 준다(패키지마다 결과에 이름이 붙음).

장면: 시험 때 4B가 판단한 시각마다, IPC 기록(1초 1장)에서 끝 장과 1·2초 앞 장에 가장 가까운 사진 3장,
      끝 장에 가장 가까운 Jetson 물체 결과, 그 3초 안 2B 분류(후보 힌트), meta camera_k(전송 사진 기준).
실행(Jetson): PYTHONPATH=.cache/video/python .venv-edgellm/bin/python evaluation/run_status_compare.py --data <패키지> [--data ...] --variants amr_cable,amr_strict --out <폴더>
패키지(개발 PC에서 만듦): record/ 사진·meta 일부, objects.jsonl, responses.jsonl, situation.jsonl.
"""
import argparse
import base64
import bisect
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import situation as S

def scenes(d):
    imgs = sorted(int(p.name[:19]) for p in (d / 'record').glob('*_image.png'))
    obj = sorted((r['stamp_ns'], r['objects']) for r in (json.loads(l) for l in (d / 'objects.jsonl').open(encoding='utf-8')))
    os_ = [o[0] for o in obj]
    named = []
    for l in (d / 'responses.jsonl').open(encoding='utf-8'):
        r = json.loads(l)
        n = (r.get('amr_queries') or {}).get('named') or []
        if n:
            named.append((r['stamp_ns'], n))
    for s in (json.loads(l) for l in (d / 'situation.jsonl').open(encoding='utf-8')):
        last = s['stamps_ns'][-1]
        picks = []
        for want in (last - 2e9, last - 1e9, last):
            k = min(imgs, key=lambda x: abs(x - want))
            picks.append(k if abs(k - want) <= .6e9 else None)
        if None in picks or len(set(picks)) < 3:
            continue
        j = bisect.bisect_right(os_, last) - 1
        objects = obj[j][1] if j >= 0 and last - obj[j][0] <= .6e9 else []
        objects = S.attach_categories(objects, [x for x in named if last - 3e9 <= x[0] <= last], last)
        meta = json.loads((d / 'record' / f'{picks[-1]}_meta.json').read_text(encoding='utf-8'))
        yield dict(stamp=last, live=s.get('status'), live_answer=s.get('answer'), picks=picks, objects=objects, k=meta['camera_k'],
                   gap_s=round((picks[-1] - picks[0]) / 2e9, 1), images=[(d / 'record' / f'{p}_image.png').read_bytes() for p in picks])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, action='append', required=True)
    ap.add_argument('--variants', default='amr_cable,amr_strict')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    variants = a.variants.split(',')
    assert all(v in S.STATUS_LINES for v in variants), variants
    a.out.mkdir(parents=True, exist_ok=True)
    from experimental.server import LLM, SamplingParams
    model = LLM(model=str(ROOT / 'models/qwen3vl4b_int4_awq_128_512'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    with (a.out / 'compare.jsonl').open('w', encoding='utf-8') as out:
        for n, (pkg, sc) in enumerate(((d.name, sc) for d in a.data for sc in scenes(d)), 1):
            target, marked = S.pick(sc['objects'])
            imgs = list(sc['images'])
            if marked:
                last = cv2.imdecode(np.frombuffer(imgs[-1], np.uint8), cv2.IMREAD_COLOR)
                imgs[-1] = cv2.imencode('.png', S.draw_marks(last, marked))[1].tobytes()
            row = dict(pkg=pkg, stamp=sc['stamp'], picks=sc['picks'], live=sc['live'], live_answer=sc['live_answer'],
                       marked=[dict(n=i, class_id=o.get('class_id'), bbox=o['bbox']) for i, o in enumerate(marked, 1)])
            for v in variants:
                prompt = S.build_prompt(sc['gap_s'], marked, sc['k'], 1.0, v, True)
                content = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(r).decode()}} for r in imgs]
                content.append({'type': 'text', 'text': prompt})
                tick = time.perf_counter()
                reply = model.chat([{'role': 'user', 'content': content}], SamplingParams(max_tokens=170, temperature=0, top_k=-1, seed=1, reuse_context=False))
                answer, state = S.parse(reply.text)
                row[v] = dict(answer=answer, status=(answer or {}).get('status') if state == 'ok' else None, ms=round((time.perf_counter() - tick) * 1e3))
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            out.flush()
            print(n, pkg, row['live'], *[row[v]['status'] for v in variants], flush=True)


if __name__ == '__main__':
    main()
