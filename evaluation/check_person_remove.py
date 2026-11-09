"""사람 빼기 방식 비교: shape(SAM 모양 칸만, 예전) / box(amr 사람 박스 안 깊이를 통째로 지움). A2 기본 설정, 사람이 있는 기록 프레임만.

지표(프레임당): 박스 수, 사람 조각(박스 절반 이상이 사람 박스 안), 사람을 삼킨 큰 박스(사람 박스 절반 이상을 덮고 1.5배 이상 큼).
11/04 비교(results/depth_vs_a2_20261104/README.md)와 같은 정의다.
실행(Jetson 기본 python3): python3 evaluation/check_person_remove.py --session <기록> [--session ...] --out <json>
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


def inter(a, b):
    return max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))


def area(a):
    return max(0., a[2] - a[0]) * max(0., a[3] - a[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, action='append', required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    params = yaml.safe_load(open(ROOT / 'config/jetson_objects.yaml'))['jetson_objects']['ros__parameters']
    cfg = {k: type(v)(params[k]) if k in params else v for k, v in core.DEFAULTS.items()}
    sam, _ = core.load_models(ROOT / 'models/jetson_sam_dino_20261102', 'trt')
    rows = []
    for folder in a.session:
        for path in sorted(folder.glob('*_scene.json')):
            scene = json.loads(path.read_text())
            if not any(d['class_id'] == 'person' for d in scene.get('detections', [])):
                continue
            base = str(path).replace('_scene.json', '')
            bgr, depth = cv2.imread(base + '_rgb.png'), cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED)
            if bgr is None or depth is None or scene.get('floor') is None or bgr.shape[:2] != (480, 640):
                continue
            small, d, k, dets = transmit(scene, bgr, depth)
            pbgr, pdepth, pk, s = core.to_processing(small, d, k)
            amr, people = split(dets, s)
            row = dict(frame=f'{folder.name}/{path.name}', people=len(people))
            for mode in ('shape', 'box'):
                dd = pdepth.copy()
                if mode == 'box':
                    for x1, y1, x2, y2 in people:
                        dd[max(0, int(y1)):max(0, int(-(-y2 // 1))), max(0, int(x1)):max(0, int(-(-x2 // 1)))] = 0
                objs, _ = core.segment(pbgr, dd, pk, optical_plane(scene), amr, people, scene_walls(scene), sam, cfg)
                boxes = [o['box'] for o in objs]
                row[mode] = dict(boxes=len(boxes),
                                 pieces=sum(any(inter(b, p) >= .5 * area(b) for p in people) for b in boxes),
                                 swallow=sum(any(inter(b, p) >= .5 * area(p) and area(b) >= 1.5 * area(p) for p in people) for b in boxes))
            rows.append(row)
    a.out.write_text(json.dumps(rows, indent=1))
    print('frames with people', len(rows))
    for mode in ('shape', 'box'):
        print(mode, {k: round(st.mean(r[mode][k] for r in rows), 2) for k in ('boxes', 'pieces', 'swallow')})


if __name__ == '__main__':
    main()
