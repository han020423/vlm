"""물체 노드 처리 단계별 시간(기록 재생, ROS 없음). 노드와 같은 입력(512 PNG·compressedDepth)부터 잰다.

실행(Jetson): python3 evaluation/profile_objects_core.py --session <기록> --photos <json> --photo-dir <폴더> --out <json> [--frames 120]
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'evaluation'))
from src.objects import core
from scripts.ipc_vlm import encode_depth
from floor_from_scene import optical_plane
from check_objects_core import transmit, split


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, required=True)
    ap.add_argument('--photos', type=Path, required=True)
    ap.add_argument('--photo-dir', type=Path, required=True)
    ap.add_argument('--frames', type=int, default=120)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    sam, dino = core.load_models(ROOT / 'models/jetson_sam_dino_20261102')
    photos = [dict(name=p['name'], box=p['box'], image=str(args.photo_dir / Path(p['source']).name))
              for p in json.loads(args.photos.read_text())['photos']]
    gallery = core.Gallery(photos, sam, dino)
    T = defaultdict(list)
    frames = []
    for k_, path in enumerate(sorted(args.session.glob('*_scene.json'))[:args.frames]):
        scene = json.loads(path.read_text())
        base = str(path).replace('_scene.json', '')
        small, d, k, dets = transmit(scene, cv2.imread(base + '_rgb.png'), cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED))
        png = cv2.imencode('.png', small, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
        draw = encode_depth(d, 1.0)
        plane = optical_plane(scene)
        t = [time.perf_counter()]
        mark = lambda: t.append(time.perf_counter())
        bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR); mark()
        depth = core.decode_depth('16UC1; compressedDepth png', draw); mark()
        pbgr, pdepth, pk, s = core.to_processing(bgr, depth, k); mark()
        amr, people = split(dets, s)
        tensor, r, pad = core.letterbox(pbgr); mark()
        o0, o1 = sam(tensor); mark()
        masks = core.sam_masks(o0, o1, pad[1]); mark()
        objects, _ = core.segment(pbgr, pdepth, pk, plane, amr, people, [], sam); mark()
        core.recognize(pbgr, objects, dino, gallery); mark()
        names = ['png_decode', 'depth_decode', 'upscale', 'letterbox', 'sam_infer', 'sam_masks', 'segment_total(재실행)', 'recognize']
        if k_ >= 5:
            for n, a, b in zip(names, t, t[1:]):
                T[n].append((b - a) * 1e3)
        frames.append(len(objects))
    # segment 내부(같은 프레임 마지막 것으로 세부)
    summary = {n: dict(mean=round(float(np.mean(v)), 2), max=round(float(np.max(v)), 2)) for n, v in T.items()}
    args.out.write_text(json.dumps(dict(summary=summary, objects_mean=float(np.mean(frames))), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
