"""110장에서 FastSAM으로 가까운 물체를 잘라 VLM 이름 질문 시험 자료를 만든다(WSL python3, OpenVINO). 깊이가 없어 깊이 사실은 없다.

사진은 전송과 같이 폭 512로 줄인다(AREA). FastSAM은 실시간 물체 노드와 같은 코드·입력(폭 640)이다.
물체 후보: 짧은 변 32px 이상, 사진의 35% 이하 넓이, 박스 아래 끝이 사진 위 30%보다 아래. 아래 끝이 낮은(가까운) 순으로 사진당 최대 4개, 박스 IoU 0.5 이상 겹치면 뺀다.
잘라내기: 둘레 20% 여유(실시간과 같음).
실행: python3 evaluation/crop_110_prepare.py --models <FastSAM 폴더> --out results/vlm_crop_110_20261105
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.objects import core

SETS = {'old50': ROOT / 'data/evaluation50_states_confirmed_20261014/annotations_user_review_20261016.json',
        'dev60': ROOT / 'data/video_binary_holdout_20261015/annotations_user_review_20261016.json'}


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / u if u else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    sam, _ = core.load_models(a.models, 'openvino')
    (a.out / 'crops').mkdir(parents=True, exist_ok=True)
    items = []
    for name, path in SETS.items():
        for im in json.loads(path.read_text(encoding='utf-8'))['images']:
            img = cv2.imread(str(path.parent / im['file']))
            r = 512 / img.shape[1]
            small = cv2.resize(img, (512, round(img.shape[0] * r)), interpolation=cv2.INTER_AREA)
            h, w = small.shape[:2]
            proc = cv2.resize(small, (640, round(h * 1.25)), interpolation=cv2.INTER_LINEAR)
            tensor, _, pad = core.letterbox(proc)
            o0, o1 = sam(tensor)
            boxes = []
            for mk in core.sam_masks(o0, o1, pad[1]):
                if mk.any():
                    x1, y1, x2, y2 = [v * .8 for v in core.cell_box(mk)]
                    x2, y2 = min(x2, w), min(y2, h)
                    if min(x2 - x1, y2 - y1) >= 32 and (x2 - x1) * (y2 - y1) <= .35 * w * h and y2 >= .3 * h:
                        boxes.append((x1, y1, x2, y2))
            kept = []
            for b in sorted(boxes, key=lambda b: -b[3]):
                if all(iou(b, k) < .5 for k in kept):
                    kept.append(b)
                if len(kept) == 4:
                    break
            for i, (x1, y1, x2, y2) in enumerate(kept):
                px, py = (x2 - x1) * .2, (y2 - y1) * .2
                cx1, cy1, cx2, cy2 = max(0, int(round(x1 - px))), max(0, int(round(y1 - py))), min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))
                crop = f"{name}_{im['number']:02d}_{i}.png"
                cv2.imwrite(str(a.out / 'crops' / crop), small[cy1:cy2, cx1:cx2])
                items.append(dict(set=name, number=im['number'], rank=i, crop=crop, box=[round(v, 1) for v in (x1, y1, x2, y2)]))
    (a.out / 'manifest.json').write_text(json.dumps(dict(items=items), indent=0))
    print(len(items))


if __name__ == '__main__':
    main()
