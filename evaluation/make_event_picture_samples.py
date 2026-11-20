"""ACS 이벤트 사진 오프라인 샘플(11/20): amr 기록 한 장(scene.json + rgb)으로 후처리본·원본을 만든다(ROS·카메라 없음).

IPC가 이벤트 때 쓰는 scripts/ipc_vlm.Link.event_picture를 그대로 부른다. 기록의 detections를 IPC가 받는 형식(bbox 중심·크기, 카메라 화소)으로,
objects3d(detections와 같은 순서)를 3D 상자로 넣는다. 칸 번호 영상(분할 색칠)은 기록에 없어 빠진다.
막힘 샘플은 가장 가까운 물체를 막은 물체로, 4B 샘플은 가장 가까운 물체를 대상 1번으로 둔다.
실행: python evaluation/make_event_picture_samples.py --scene <..._scene.json> [--scene ...] --out results/acs_event_picture_20261120
"""
import argparse
from collections import OrderedDict
import json
from pathlib import Path
import sys
import threading
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ipc_vlm import Link, encode_image  # noqa: E402


def scene_link(scene):
    """기록 한 장의 amr 결과를 담은 Link 대역(event_picture가 쓰는 것만)."""
    items, boxes = [], {}
    for det, obj in zip(scene['detections'], scene.get('objects3d') or [None] * len(scene['detections'])):
        x1, y1, x2, y2 = det['box_xyxy']
        items.append(dict(id=det['id'], class_id=det['class_id'], score=det.get('score'),
                          bbox=[(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1], position=det.get('position_xyz')))
        if obj and obj.get('axes') and obj.get('size'):
            boxes[det['id']] = (np.array(obj['center'], np.float32), np.array(obj['axes'], np.float32).T, np.array(obj['size'], np.float32))
    stamp = scene['stamp_ns']
    link = types.SimpleNamespace(config=dict(ipc={}), lock=threading.Lock(), amr_history=OrderedDict({stamp: (0., items)}),
                                 boxes3d=OrderedDict({stamp: boxes}), label_grids=OrderedDict(), last_result=None, event_font=None,
                                 camera=types.SimpleNamespace(actual=dict(width=scene['image_width']), info=types.SimpleNamespace(k=scene['camera_k'])))
    for name in ('amr_at', 'view3d', 'event_picture'):
        setattr(link, name, getattr(Link, name).__get__(link))
    return link, items


def main():
    import cv2
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', type=Path, action='append', required=True)
    parser.add_argument('--out', type=Path, default=ROOT / 'results/acs_event_picture_20261120')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.scene:
        scene = json.loads(path.read_text(encoding='utf-8'))
        frame = cv2.imread(str(path.with_name(scene['rgb_file'])), cv2.IMREAD_COLOR)
        raw = encode_image(frame)  # 전송과 같은 512
        link, items = scene_link(scene)
        ratio = 512 / max(frame.shape[:2])
        nearest = min((o for o in items if o.get('position')), key=lambda o: o['position'][2])
        send_box = [v * ratio for v in nearest['bbox']]
        block = dict(state='blocked', held_s=5.2, objects=[dict(id=nearest['id'], bbox=send_box)])
        stamp = scene['stamp_ns']
        for kind, kwargs in (('blocked', dict(block_item=block)), ('abnormal', dict(marked=[dict(n=1, bbox=send_box)]))):
            post, overlay = link.event_picture(raw, stamp, **kwargs)
            name = f'{stamp}_{kind}'
            (args.out / f'{name}_post.png').write_bytes(post)
            (args.out / f'{name}_raw.png').write_bytes(raw)
            print(f'{name}: 후처리 {len(post)/1024:.0f} KB, 원본 {len(raw)/1024:.0f} KB, 그림 {overlay}, 물체 {len(items)}, 막은 물체 {nearest["id"]}')


if __name__ == '__main__':
    main()
