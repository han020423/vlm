"""이름 없는 물체 잘라내기(VLM 물체 질문 시험용). Jetson 기본 python3.

입력: check_objects_core 결과(json, 프레임별 물체·512 좌표 box)와 같은 기록 폴더.
조건: 등록 이름 없음, 거리 ≤ max_m, 박스 짧은 변 ≥ min_px(512 전송 사진 기준), 가까운 순 최대 per_frame개.
잘라내기: 박스 둘레 pad(20%) 여유, 사진 밖은 자름. 크기는 바꾸지 않는다(512 전송 사진 그대로).
실행: python3 evaluation/crop_objects_prepare.py --session <기록> --core <core.json> --out <폴더>
"""
import argparse
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation'))
from check_objects_core import transmit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, required=True)
    ap.add_argument('--core', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--max-m', type=float, default=3.0)
    ap.add_argument('--min-px', type=float, default=32)
    ap.add_argument('--per-frame', type=int, default=3)
    ap.add_argument('--pad', type=float, default=0.2)
    args = ap.parse_args()
    frames = json.loads(args.core.read_text())['frames']
    scenes = sorted(args.session.glob('*_scene.json'))
    (args.out / 'crops').mkdir(parents=True, exist_ok=True)
    (args.out / 'frames').mkdir(exist_ok=True)
    items, skipped = [], dict(named=0, far=0, small=0, over_limit=0)
    for f in frames:
        path = scenes[f['frame']]
        scene = json.loads(path.read_text())
        base = str(path).replace('_scene.json', '')
        small, _, _, _ = transmit(scene, cv2.imread(base + '_rgb.png'), cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED))
        h, w = small.shape[:2]
        cands = []
        for o in f['objects']:
            x1, y1, x2, y2 = o['box']
            d = o['distance_m']
            if o.get('name'):
                skipped['named'] += 1
            elif not (d == d and d <= args.max_m):
                skipped['far'] += 1
            elif min(x2 - x1, y2 - y1) < args.min_px:
                skipped['small'] += 1
            else:
                cands.append(o)
        cands.sort(key=lambda o: o['distance_m'])
        skipped['over_limit'] += max(0, len(cands) - args.per_frame)
        chosen = cands[:args.per_frame]
        if not chosen:
            continue
        cv2.imwrite(str(args.out / 'frames' / f"f{f['frame']:03d}.png"), small)
        for rank, o in enumerate(chosen):
            x1, y1, x2, y2 = o['box']
            px, py = (x2 - x1) * args.pad, (y2 - y1) * args.pad
            cx1, cy1 = max(0, int(round(x1 - px))), max(0, int(round(y1 - py)))
            cx2, cy2 = min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))
            name = f"f{f['frame']:03d}_{o['id']}.png"
            cv2.imwrite(str(args.out / 'crops' / name), small[cy1:cy2, cx1:cx2])
            items.append(dict(frame=f['frame'], rank=rank, id=o['id'], source=o['source'], box=o['box'],
                              crop_box=[cx1, cy1, cx2, cy2], distance_m=o['distance_m'], crop=name,
                              score=o.get('score')))
    manifest = dict(params=vars(args) | dict(session=str(args.session), core=str(args.core), out=str(args.out)),
                    frames_with_crops=len({i['frame'] for i in items}), crops=len(items), skipped=skipped, items=items)
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k != 'items'}, indent=1, default=str))


if __name__ == '__main__':
    main()
