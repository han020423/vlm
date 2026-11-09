"""통합 시험의 깊이 박스가 많은 원인 확인: 같은 기록 프레임을 물체 처리(src/objects/core.py)에 벽 없이 / 기록의 amr 벽과 함께 넣어 물체 수를 비교한다.

기록 재생기(fake_camera_amr.py, replay_vlm_live.py)는 /amr/vision/walls를 빈 배열로 냈다. 실제 amr은 벽 상자(scene.json walls)를 낸다.
실행(Jetson 기본 python3): python3 evaluation/check_walls_effect.py --session <기록> [--session ...] --every 4 --limit 40 --out <json>
"""
import argparse
import json
from pathlib import Path
import statistics as st
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'evaluation'))
from src.objects import core
from floor_from_scene import optical_plane
from check_objects_core import split, transmit


def scene_walls(scene):
    out = []
    for w in scene.get('walls') or []:
        b = w.get('box_optical')
        if b:
            out.append((list(b['center']), np.array(b['axes'], float).T, list(b['size'])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, action='append', required=True)
    ap.add_argument('--every', type=int, default=4)
    ap.add_argument('--limit', type=int, default=40)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    sam, _ = core.load_models(ROOT / 'models/jetson_sam_dino_20261102', 'trt')
    rows = []
    for folder in a.session:
        for path in sorted(folder.glob('*_scene.json'))[::a.every][:a.limit]:
            scene = json.loads(path.read_text())
            base = str(path).replace('_scene.json', '')
            bgr, depth = cv2.imread(base + '_rgb.png'), cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED)
            if bgr is None or depth is None or scene.get('floor') is None or bgr.shape[:2] != (480, 640):
                continue
            small, d, k, dets = transmit(scene, bgr, depth)
            pbgr, pdepth, pk, s = core.to_processing(small, d, k)
            amr, people = split(dets, s)
            walls = scene_walls(scene)
            row = dict(session=folder.name, frame=path.name, n_walls=len(walls))
            for tag, w in (('no_walls', []), ('with_walls', walls)):
                objects, _ = core.segment(pbgr, pdepth, pk, optical_plane(scene), amr, people, w, sam)
                row[tag] = len(objects)
                row[tag + '_sources'] = {src: sum(o['source'] == src for o in objects) for src in {o['source'] for o in objects}}
            rows.append(row)
        sel = [r for r in rows if r['session'] == folder.name]
        if sel:
            print(folder.name, 'frames', len(sel), 'walls/frame med', st.median(r['n_walls'] for r in sel),
                  'objects med no_walls', st.median(r['no_walls'] for r in sel), 'with_walls', st.median(r['with_walls'] for r in sel), flush=True)
    a.out.write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
