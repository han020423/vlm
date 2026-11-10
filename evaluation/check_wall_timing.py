"""Jetson 물체 처리에서 벽이 빠지지 않는 원인 확인: 같은 프레임의 amr 벽 / 이전 기록 프레임의 벽(시각 어긋남) / 벽 없음을 비교한다.

amr 기록(scene.json walls, 1초 간격)을 기본 설정(config/jetson_objects.yaml)으로 처리하고,
amr 벽 상자(box_xyxy)와 절반 이상 겹치는 깊이 물체 박스 수(벽에 남은 박스)를 센다. 사람 박스 빼기도 노드와 같게 한다.
실행(Jetson 기본 python3): python3 evaluation/check_wall_timing.py --session <amr 기록> --out <json>
"""
import argparse
import json
from pathlib import Path
import statistics as st
import sys

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'evaluation'))
from src.objects import core
from floor_from_scene import optical_plane
from check_objects_core import split, transmit
from check_walls_effect import scene_walls


def on_wall(box, walls_xyxy):
    x1, y1, x2, y2 = box
    area = max(1., (x2 - x1) * (y2 - y1))
    for a in walls_xyxy:
        iw = max(0., min(x2, a[2]) - max(x1, a[0]))
        ih = max(0., min(y2, a[3]) - max(y1, a[1]))
        if iw * ih >= .5 * area:
            return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    params = yaml.safe_load(open(ROOT / 'config/jetson_objects.yaml'))['jetson_objects']['ros__parameters']
    cfg = {k: type(v)(params[k]) if k in params else v for k, v in core.DEFAULTS.items()}
    sam, _ = core.load_models(ROOT / 'models/jetson_sam_dino_20261102', 'trt')
    paths = sorted(a.session.glob('*_scene.json'))
    rows, prev = [], None
    for path in paths:
        scene = json.loads(path.read_text())
        walls = scene_walls(scene)
        if walls and prev is not None:
            base = str(path).replace('_scene.json', '')
            bgr, depth = cv2.imread(base + '_rgb.png'), cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED)
            small, d, k, dets = transmit(scene, bgr, depth)
            pbgr, pdepth, pk, s = core.to_processing(small, d, k)
            amr, people = split(dets, s)
            for x1, y1, x2, y2 in people:
                pdepth[max(0, int(y1)):max(0, int(-(-y2 // 1))), max(0, int(x1)):max(0, int(-(-x2 // 1)))] = 0
            xyxy = [w['box_xyxy'] for w in scene['walls']]
            row = dict(frame=path.name, walls=len(walls))
            for tag, w in (('same', walls), ('previous', scene_walls(prev)), ('none', [])):
                objs, _ = core.segment(pbgr, pdepth, pk, optical_plane(scene), amr, people, w, sam, cfg)
                row[tag] = dict(objects=len(objs), on_wall=sum(on_wall(o['box'], xyxy) for o in objs),
                                boxes=[dict(box=[float(v) for v in o['box']], z=float(o['distance_m']), source=o['source'], wall=on_wall(o['box'], xyxy)) for o in objs])
            rows.append(row)
        prev = scene
    a.out.write_text(json.dumps(rows, indent=1))
    print('frames with walls', len(rows))
    for tag in ('same', 'previous', 'none'):
        print(tag, 'objects mean', round(st.mean(r[tag]['objects'] for r in rows), 2), 'on-wall boxes mean', round(st.mean(r[tag]['on_wall'] for r in rows), 2),
              'frames with on-wall', sum(r[tag]['on_wall'] > 0 for r in rows))


if __name__ == '__main__':
    main()
