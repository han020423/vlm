"""DINOv2 정규화 컷 나누기 미리보기: 받아들임 기준 없이(항상 나눔) 1단계·2단계로 나눈 결과를 색으로 그린다(WSL).
실행: python3 evaluation/dino_split_preview.py --frames results/gt_objects_20261103/frames.json --names 1030_087 ... --out <폴더>"""
import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'evaluation'))
from src.objects import core
from floor_from_scene import optical_plane
from check_objects_core import transmit, split

COLORS = [(255, 120, 0), (0, 200, 255), (0, 220, 0), (255, 0, 200), (0, 0, 255), (255, 255, 0), (128, 0, 255), (0, 128, 255)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--frames', type=Path, required=True)
    ap.add_argument('--names', nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = {f['name']: f for f in json.loads(args.frames.read_text())['frames']}
    sam, dino = core.load_models(ROOT / 'models/jetson_sam_dino_20261102', 'openvino')
    roots = [Path(os.path.expanduser('~/amr_vision_records')), ROOT / 'data/laptop_live_20261030/amr_vision_records']
    rows = []
    for name in args.names:
        f = frames[name]
        root = next(r for r in roots if (r / f['session']).is_dir())
        p = sorted((root / f['session']).glob('*_scene.json'))[f['frame']]
        scene = json.loads(p.read_text()); base = str(p).replace('_scene.json', '')
        small, d, k, dets = transmit(scene, cv2.imread(base + '_rgb.png'), cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED))
        pbgr, pdepth, pk, s = core.to_processing(small, d, k)
        amr, people = split(dets, s)
        tiles = []
        for title, extra in (('A0', {}), ('DINO cut x1', dict(dino_split=True, dino_max_ncut=2.0, dino_depth=1)),
                             ('DINO cut x2', dict(dino_split=True, dino_max_ncut=2.0))):
            cfg = dict(core.DEFAULTS, mode='depth', min_area_m2=0.02, split_eps_m=0.10, **extra)
            log = []
            if extra.get('dino_depth') == 1:
                orig = core.ncut_split
                core.ncut_split = lambda feat, tau, mx, mp, depth=0, max_depth=2, log=None: orig(feat, tau, mx, mp, depth, 1, log)
            objs, _ = core.segment(pbgr, pdepth, pk, optical_plane(scene), amr, people, [], sam, cfg, dino=dino, log=log)
            if extra.get('dino_depth') == 1:
                core.ncut_split = orig
            im = pbgr.copy()
            over = im.copy()
            for i, o in enumerate(objs):
                c = COLORS[i % len(COLORS)]
                m = o['cells'].repeat(core.CELL, 0).repeat(core.CELL, 1)
                over[m] = c
                x1, y1, x2, y2 = (int(v) for v in o['box'])
                cv2.rectangle(im, (x1, y1), (x2, y2), c, 2)
            im = cv2.addWeighted(over, 0.35, im, 0.65, 0)
            cv2.rectangle(im, (0, 0), (420, 22), (0, 0, 0), -1)
            cv2.putText(im, f'{name} {title} objects {len(objs)} ncut {",".join(f"{v:.2f}" for v in log[:4])}', (4, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            tiles.append(im)
        rows.append(cv2.resize(np.hstack(tiles), (1440, 360)))
    cv2.imwrite(str(args.out / 'preview.jpg'), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == '__main__':
    main()
