"""상황 판단 시험의 마지막 사진에 진행 통로(src.corridor, 폭 1.5m × 앞 0.3~4m)를 초록으로 칠해 둔다(개발 PC).

실제 기록: 그 프레임의 기록된 바닥 평면과 카메라 K. 110장·생성 사진: 바닥 정보가 없어 가정 평면
(카메라 높이 NOMINAL_H, 기울기 0, 화각은 Gemini 335L 컬러 640폭 K를 폭 비율로 맞춤)이라 실제 통로와 다를 수 있다.
결과: <out>/<group>/<id>.png (폭 512). Jetson 시험은 time_status_jetson.py --corridor로 이 파일을 마지막 사진으로 쓴다.
실행: python evaluation/corridor_prepare.py --out results/corridor_20261109
"""
import argparse
import glob
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.real_event_prepare import SESSIONS
from evaluation.run_status_vlm import SRC
from evaluation.run_situation_110 import items
from src.corridor import corridor_polygon, draw_corridor

NOMINAL_H = .45
K640 = 369.07


def nominal(w, h):
    f = K640 * w / 640
    return [f, 0, w / 2, 0, f, h / 2, 0, 0, 1], {'normal': [0., -1., 0.], 'd': NOMINAL_H}


def paint(bgr, k, plane, scale=1.):
    return draw_corridor(bgr, corridor_polygon(k, plane), scale)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    for g in ('fallen', 'hazard', 'real', '110'):
        (a.out / g).mkdir(parents=True, exist_ok=True)
    for g in ('fallen', 'hazard'):
        for p in sorted((SRC[g] / 'images').glob('*.png')):
            img = cv2.imread(str(p))
            k, plane = nominal(img.shape[1], img.shape[0])
            cv2.imwrite(str(a.out / g / p.name), paint(img, k, plane))
    for e in json.loads((SRC['real'] / 'events.json').read_text(encoding='utf-8')):
        scene = json.load(open(sorted(glob.glob(str(ROOT / SESSIONS[e['session']] / '*_scene.json')))[e['frame']], encoding='utf-8'))
        img = cv2.imread(str(SRC['real'] / 'images' / f"{e['files'][-1]}.png"))
        floor = scene.get('floor') or {}
        if floor.get('plane'):
            out = paint(img, scene['camera_k'], floor['plane'], img.shape[1] / scene.get('image_width', 640))
        else:
            k, plane = nominal(img.shape[1], img.shape[0])
            out = paint(img, k, plane)
            print('no floor plane, nominal:', e['id'])
        cv2.imwrite(str(a.out / 'real' / f"{e['id']}.png"), out)
    for it in items():
        img = cv2.imread(it['path'])
        img = cv2.resize(img, (512, round(img.shape[0] * 512 / img.shape[1])), interpolation=cv2.INTER_AREA)
        k, plane = nominal(img.shape[1], img.shape[0])
        cv2.imwrite(str(a.out / '110' / f"{it['id']}.png"), paint(img, k, plane))


if __name__ == '__main__':
    main()
