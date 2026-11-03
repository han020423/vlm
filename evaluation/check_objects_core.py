"""물체 노드 처리 모듈(src/objects/core.py)을 기록에 직접 돌린다(ROS 없음). IPC 전송(512)을 흉내 낸 입력을 쓴다.

비교 기준 두 가지를 만든다:
- 시험 코드(evaluation/registry_poc/sam_depth_objects.py --leftover amr5 --sim512 --no-walls)와 같은 물체가 나오는지
- ROS 재생(check_objects_node.py)으로 노드를 거친 결과와 같은지
실행(Jetson 기본 python3): python3 evaluation/check_objects_core.py --session <기록> --photos <photo_boxes.json> --photo-dir <폴더> --out <json>
"""
import argparse
import json
from pathlib import Path
import statistics as st
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'evaluation'))
from src.objects import core
from floor_from_scene import optical_plane

RATIO = 0.8  # 640 → 512


def transmit(scene, bgr, depth):
    """ipc_vlm과 같은 전송 입력: 영상 INTER_AREA 512, 깊이 최근접 512, K·박스 0.8배."""
    small = cv2.resize(bgr, (512, 384), interpolation=cv2.INTER_AREA)
    d = cv2.resize(depth, (512, 384), interpolation=cv2.INTER_NEAREST)
    k = list(scene['camera_k'])
    for i in (0, 2, 4, 5):
        k[i] *= RATIO
    dets = []
    for x in scene['detections']:
        x1, y1, x2, y2 = (v * RATIO for v in x['box_xyxy'])
        dets.append(dict(id=x['id'], class_id=x['class_id'], box=[x1, y1, x2, y2], position=x['position_xyz']))
    return small, d, k, dets


def split(dets, s):
    amr, people = [], []
    for x in dets:
        box = [v * s for v in x['box']]
        if x['class_id'] == 'obstacle' or x['class_id'].startswith('registered:'):
            pos = x['position']
            amr.append(dict(id=x['id'], box=box, position=pos if pos and all(v == v for v in pos) else None))
        elif x['class_id'] == 'person':
            people.append(box)
    return amr, people


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, required=True)
    ap.add_argument('--models', type=Path, default=ROOT / 'models/jetson_sam_dino_20261102')
    ap.add_argument('--backend', default='trt')
    ap.add_argument('--photos', type=Path)
    ap.add_argument('--photo-dir', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    sam, dino = core.load_models(args.models, args.backend)
    gallery = None
    if args.photos:
        photos = [dict(name=p['name'], box=p['box'], image=str(args.photo_dir / Path(p['source']).name))
                  for p in json.loads(args.photos.read_text())['photos']]
        gallery = core.Gallery(photos, sam, dino)
    frames, times = [], []
    for k_, path in enumerate(sorted(args.session.glob('*_scene.json'))):
        scene = json.loads(path.read_text())
        base = str(path).replace('_scene.json', '')
        bgr, depth = cv2.imread(base + '_rgb.png'), cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED)
        if bgr is None or depth is None or scene.get('floor') is None:
            continue
        small, d, k, dets = transmit(scene, bgr, depth)
        t0 = time.perf_counter()
        pbgr, pdepth, pk, s = core.to_processing(small, d, k)
        amr, people = split(dets, s)
        objects, seg_t = core.segment(pbgr, pdepth, pk, optical_plane(scene), amr, people, [], sam)
        reg_t = core.recognize(pbgr, objects, dino, gallery)
        if k_ >= 5:
            times.append(dict(total_ms=(time.perf_counter() - t0) * 1e3, **seg_t, **reg_t))
        frames.append(dict(frame=k_, stamp_ns=scene['stamp_ns'], objects=[
            dict(id=o['id'], source=o['source'], box=[v / s for v in o['box']], box640=o['box'], distance_m=o['distance_m'],
                 name=o.get('name'), score=o.get('score')) for o in objects]))
    summ = {key: dict(mean=st.mean(t[key] for t in times), max=max(t[key] for t in times)) for key in times[0]}
    args.out.write_text(json.dumps(dict(frames=frames, timing=summ, gallery=gallery.names if gallery else None), indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
