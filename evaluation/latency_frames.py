"""질의 지연 측정용 프레임을 live_monitor 기록에서 고른다(WSL).

사람이 있는 프레임(B2)과, 사람 없이 진행 통로 안에 미등록 장애물이 있는 프레임(B1)을 같은 수만큼 고르고
IPC와 같은 512px PNG(scripts.ipc_vlm.encode_image)와 B 질의용 위치 문구를 저장한다.
통로 범위는 초안 값(|x| ≤ 0.45m, 0.3 ≤ z ≤ 1.5m)이며 지연 측정용이다(정답 아님).
"""
import argparse
import glob
import json
import math
import os
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ipc_vlm import encode_image, send_ratio
from src.object_context import horizontal


def position(det, width):
    cx = (det['box_xyxy'][0] + det['box_xyxy'][2]) / 2
    words = f'at the {horizontal(cx, width)} of the image'
    z = (det.get('position_xyz') or [None, None, None])[2]
    if isinstance(z, (int, float)) and math.isfinite(z) and z > 0:
        words += f', about {max(0.5, round(z * 2) / 2):.1f} m away'
    return words


def in_corridor(det, half_w=.45, min_z=.3, max_z=1.5):
    p = det.get('position_xyz')
    return bool(p) and abs(p[0]) <= half_w and min_z <= p[2] <= max_z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', default='~/vlm/results/registry_live_20261023')
    parser.add_argument('--per-kind', type=int, default=10)
    parser.add_argument('--b1-half-w', type=float, default=.45, help='B1 대상 통로 반폭(m). 문구 시험에서는 넓혀 쓸 수 있다')
    parser.add_argument('--b1-max-z', type=float, default=1.5, help='B1 대상 최대 거리(m)')
    parser.add_argument('--distinct', action='store_true',
                        help='B1 대상이 서로 다른 물체가 되게 고른다(세션·위치·거리 칸이 겹치지 않게)')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    scenes = sorted(glob.glob(os.path.expanduser(args.records) + '/*/*_scene.json'))
    picked = {'B2': [], 'B1': []}
    seen = set()
    step = 1 if args.distinct else max(1, len(scenes) // 400)
    for path in scenes[::step]:
        data = json.load(open(path))
        dets = data['detections']
        persons = [d for d in dets if d['class_id'] == 'person']
        obstacles = [d for d in dets if d['class_id'] == 'obstacle' and in_corridor(d, args.b1_half_w, .3, args.b1_max_z)]
        kind = 'B2' if persons else ('B1' if obstacles else None)
        if kind is None or len(picked[kind]) >= args.per_kind:
            continue
        target = sorted(persons or obstacles, key=lambda d: (d.get('position_xyz') or [0, 0, 99])[2])[0]
        if args.distinct:
            # 같은 세션의 같은 위치·거리 칸 물체는 한 번만 쓴다(같은 물체 반복 방지).
            p = target.get('position_xyz') or [0, 0, 0]
            key = (kind, Path(path).parent.name, round(p[0] / .3), round(p[2] / .3))
            if key in seen:
                continue
            seen.add(key)
        picked[kind].append(dict(scene=path, kind=kind, target=target['id'], pos=position(target, data['image_width'])))
        if all(len(v) >= args.per_kind for v in picked.values()):
            break
    args.out.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, item in enumerate(picked['B2'] + picked['B1']):
        image = cv2.imread(item['scene'].replace('_scene.json', '_rgb.png'), cv2.IMREAD_COLOR)
        file = f'{i:02d}.png'
        (args.out / file).write_bytes(encode_image(image))
        frames.append(dict(item, file=file))
    (args.out / 'frames.json').write_text(json.dumps(frames, indent=1))
    print({k: len(v) for k, v in picked.items()}, 'scenes scanned', len(scenes))


if __name__ == '__main__':
    main()
