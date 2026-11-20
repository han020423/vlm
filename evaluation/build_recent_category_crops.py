"""최근 노트북 실시간 기록에서 2B가 실제로 분류를 물은 물체를 잘라 모은다(정답 없음, 선택지 점수 시험용).

응답(responses.jsonl)의 amr_queries.named 중 asked=True이고, 같은 stamp의 기록 사진(record/<stamp>_image.png)이 있는 것만 쓴다.
자르기는 실시간과 같은 src.vlm_amr_queries.crop_png. 같은 추적 번호는 3초에 1개만 남긴다(비슷한 사진 반복 줄이기).
"""
import argparse
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vlm_amr_queries as V


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out', type=Path)
    ap.add_argument('runs', nargs='+', type=Path, help='IPC 결과 폴더(ipc_YYYYMMDD_...)')
    a = ap.parse_args()
    (a.out / 'crops').mkdir(parents=True, exist_ok=True)
    items = []
    for run in a.runs:
        last = {}
        for line in (run / 'responses.jsonl').open(encoding='utf-8'):
            r = json.loads(line)
            q = r.get('amr_queries') or {}
            image = run / 'record' / f"{r.get('stamp_ns')}_image.png"
            if not isinstance(q, dict) or not image.exists():
                continue
            frame = None
            for n in q.get('named') or []:
                if not n.get('asked', True):
                    continue
                key = (run.name, n['id'])
                if r['stamp_ns'] - last.get(key, -10**18) < 3e9:
                    continue
                last[key] = r['stamp_ns']
                frame = cv2.imread(str(image)) if frame is None else frame
                name = f"{run.name[4:]}_{r['stamp_ns']}_{n['id']}.png"
                (a.out / 'crops' / name).write_bytes(V.crop_png(frame, n['bbox']))
                items.append(dict(run=run.name, stamp_ns=r['stamp_ns'], id=n['id'], live=n['category'], facts=n.get('facts'),
                                  distance_m=n.get('distance_m'), crop=name))
    (a.out / 'items.json').write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding='utf-8')
    print(len(items), {r.name: sum(i['run'] == r.name for i in items) for r in a.runs})


if __name__ == '__main__':
    main()
