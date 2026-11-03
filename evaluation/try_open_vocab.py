"""열린 어휘 검출기(YOLOE) 시험: 기록 프레임에 박스·이름을 내고, 깊이 먼저 방식(A2)과 나란히 그린다(WSL GPU).

- text: 단어 목록(CLASSES)을 주는 YOLOE 분할 모델
- pf: 목록 없이 내장 어휘를 쓰는 YOLOE 분할 모델(-pf)
가중치는 --models 폴더에서 ultralytics가 처음 실행 때 내려받는다.
단어 목록 방식은 clip 패키지가 필요하다(amr_detection .venv에 있음, Windows에서 --records로 WSL 기록 경로 지정).
실행: python evaluation/try_open_vocab.py --frames results/gt_objects_20261103/frames.json --a2 results/footprint_20261103/boxes.json --out results/open_vocab_20261103 --models models/yoloe_20261103
"""
import argparse
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['person', 'robot', 'desk', 'table', 'chair', 'office chair', 'cardboard box', 'box', 'shelf', 'cabinet', 'locker',
           'cart', 'trolley', 'pallet', 'forklift', 'pallet jack', 'door', 'pillar', 'partition', 'kiosk', 'monitor',
           'trash can', 'plant', 'cable']


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inter(a, b):
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def suppress(objs):
    objs = sorted(objs, key=lambda o: -area(o['box']))
    keep = []
    for o in objs:
        if any(area(o['box']) and inter(o['box'], k['box']) / area(o['box']) >= 0.7 for k in keep):
            continue
        keep.append(o)
    return keep


def depth_of(box, depth_m):
    """박스 아래쪽 절반의 깊이 중앙값(바닥에 닿은 물체 기준)."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    patch = depth_m[(y1 + y2) // 2:y2, x1:x2]
    v = patch[patch > 0]
    return float(np.median(v)) if v.size else float('nan')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--frames', type=Path, required=True)
    ap.add_argument('--a2', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--models', type=Path, required=True)
    ap.add_argument('--size', default='s')
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--records', nargs='+', type=Path,
                    default=[Path(os.path.expanduser('~/amr_vision_records')), ROOT / 'data/laptop_live_20261030/amr_vision_records'])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.models.mkdir(parents=True, exist_ok=True)
    frames = json.loads(args.frames.read_text())['frames']
    a2 = json.loads(args.a2.read_text())['A2_depth+sam_footprint']
    args.out = args.out.resolve()
    args.records = [r.resolve() for r in args.records]
    os.chdir(args.models)  # 가중치 내려받는 위치
    from ultralytics import YOLOE
    text = YOLOE(f'yoloe-11{args.size}-seg.pt')
    text.set_classes(CLASSES, text.get_text_pe(CLASSES))
    pf = YOLOE(f'yoloe-11{args.size}-seg-pf.pt')
    records = args.records
    rows, out, times = [], {}, {'text': [], 'pf': []}
    for f in frames:
        root = next(r for r in records if (r / f['session']).is_dir())
        scene = sorted((root / f['session']).glob('*_scene.json'))[f['frame']]
        base = str(scene).replace('_scene.json', '')
        bgr = cv2.imread(base + '_rgb.png')
        depth_m = cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        res = {}
        for name, model in (('text', text), ('pf', pf)):
            t0 = time.perf_counter()
            r = model.predict(bgr, conf=args.conf, verbose=False)[0]
            times[name].append((time.perf_counter() - t0) * 1e3)
            dets = []
            for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                box = [float(v) for v in b]
                dets.append(dict(box=box, name=r.names[int(c)], conf=float(s), dist=depth_of(box, depth_m)))
            res[name] = dets
        key = f"{f['session']}:{f['frame']}"
        res['a2'] = suppress([o for o in a2[key] if o['dist'] == o['dist'] and o['dist'] is not None and o['dist'] <= 3])
        out[f['name']] = res
        tiles = []
        for name, title in (('a2', 'A2 depth+SAM'), ('text', 'YOLOE word list'), ('pf', 'YOLOE prompt-free')):
            im = bgr.copy()
            for d in res[name]:
                x1, y1, x2, y2 = (int(v) for v in d['box'])
                far = not (d['dist'] == d['dist'] and d['dist'] <= 3)
                col = (150, 150, 150) if far and name != 'a2' else (255, 120, 0) if name == 'a2' else (0, 200, 255)
                cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
                if name != 'a2':
                    label = f"{d['name']} {d['conf']:.2f}"
                    cv2.rectangle(im, (x1, y1), (x1 + 8 * len(label), y1 + 16), (0, 0, 0), -1)
                    cv2.putText(im, label, (x1 + 2, y1 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
            cv2.rectangle(im, (0, 0), (330, 22), (0, 0, 0), -1)
            cv2.putText(im, f"{f['name']} {title}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(im)
        rows.append(cv2.resize(np.hstack(tiles), (1440, 360)))
    for i in range(0, len(rows), 6):
        cv2.imwrite(str(args.out / f'sheet_{i // 6:02d}.jpg'), np.vstack(rows[i:i + 6]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    summary = {k: dict(mean_ms=round(float(np.mean(v[3:])), 1)) for k, v in times.items()}
    for name in ('text', 'pf'):
        names = {}
        for r in out.values():
            for d in r[name]:
                names[d['name']] = names.get(d['name'], 0) + 1
        summary[name]['boxes_per_frame'] = round(sum(len(r[name]) for r in out.values()) / len(out), 2)
        summary[name]['names'] = dict(sorted(names.items(), key=lambda x: -x[1])[:25])
    (args.out / 'detections.json').write_text(json.dumps(out, indent=1))
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
