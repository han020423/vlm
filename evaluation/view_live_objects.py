"""Jetson 물체 노드 결과 보기 창: IPC가 보낸 영상(/vlm_live/image/compressed) 위에 같은 stamp의 /vlm_live/objects 박스를 그린다.

물체 결과가 영상보다 늦게 오므로(약 0.2초) 화면은 그만큼 늦게 나온다. 기존 IPC 프로그램과 별개(구독만 함).
색: 사람 파랑, 등록 물체 보라, 장애물 주황(3m 이내 굵게, 밖은 얇게), 그 밖의 YOLO 이름 초록.
실행(IPC, ROS 환경): python3 evaluation/view_live_objects.py [--prefix /vlm_live] [--save-dir 폴더]
키: q 종료, s 현재 화면 저장. --auto-save-s 초마다 자동 저장(기본 2초, 0이면 끔)
"""
import argparse
from collections import OrderedDict
from datetime import datetime
import math
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from vision_msgs.msg import Detection2DArray


def stamp_key(h):
    return h.stamp.sec * 1_000_000_000 + h.stamp.nanosec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prefix', default='/vlm_live')
    ap.add_argument('--near-m', type=float, default=3.0)
    ap.add_argument('--scale', type=float, default=1.5, help='창 확대 배율')
    ap.add_argument('--save-dir', type=Path, default=Path('view_live_objects'))
    ap.add_argument('--auto-save-s', type=float, default=2.0, help='이 간격(초)마다 화면 자동 저장. 0이면 끔')
    args = ap.parse_args()
    rclpy.init()
    node = Node('view_live_objects')
    images, latest = OrderedDict(), {'frame': None, 'objects': [], 'stamp': None, 'delay_ms': None, 'count': 0}

    def on_image(m):
        images[stamp_key(m.header)] = (bytes(m.data), time.monotonic())
        while len(images) > 30:
            images.popitem(last=False)

    def on_objects(m):
        k = stamp_key(m.header)
        if k not in images:
            return
        data, at = images[k]
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        objs = []
        for d in m.detections:
            if not d.results:
                continue
            r = d.results[0]
            cx, cy, w, h = d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x, d.bbox.size_y
            z = r.pose.pose.position.z
            objs.append(dict(id=d.id, cls=r.hypothesis.class_id, score=r.hypothesis.score,
                             box=[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], z=z if math.isfinite(z) else None))
        latest.update(frame=frame, objects=objs, stamp=k, delay_ms=(time.monotonic() - at) * 1e3, count=latest['count'] + 1)

    node.create_subscription(CompressedImage, args.prefix + '/image/compressed', on_image,
                             QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
    node.create_subscription(Detection2DArray, args.prefix + '/objects', on_objects, 10)
    cv2.namedWindow('jetson objects', cv2.WINDOW_NORMAL)
    shown = None
    session_dir = args.save_dir / datetime.now().strftime('%Y%m%d_%H%M%S')
    last_auto = 0.0
    view = None
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.02)
        if latest['frame'] is not None and latest['stamp'] != shown:
            shown = latest['stamp']
            im = latest['frame'].copy()
            near_n = 0
            for o in latest['objects']:
                near = o['z'] is not None and o['z'] <= args.near_m
                near_n += near
                if o['cls'] == 'person':
                    col = (255, 120, 0)
                elif o['cls'].startswith('registered:'):
                    col = (220, 0, 220)
                elif o['cls'] == 'obstacle':
                    col = (0, 140, 255)
                else:
                    col = (0, 200, 0)
                x1, y1, x2, y2 = (int(v) for v in o['box'])
                cv2.rectangle(im, (x1, y1), (x2, y2), col, 2 if near else 1)
                label = o['cls'].replace('registered:', 'R:') + (f" {o['z']:.1f}m" if o['z'] else '')
                cv2.putText(im, label, (x1 + 2, max(10, y1 + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
            cv2.rectangle(im, (0, 0), (im.shape[1], 18), (0, 0, 0), -1)
            cv2.putText(im, f"objects {len(latest['objects'])} (<= {args.near_m:.0f}m: {near_n})  image->objects {latest['delay_ms']:.0f}ms",
                        (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            view = cv2.resize(im, None, fx=args.scale, fy=args.scale)
            cv2.imshow('jetson objects', view)
            if args.auto_save_s > 0 and time.monotonic() - last_auto >= args.auto_save_s:
                last_auto = time.monotonic()
                session_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(session_dir / f"auto_{datetime.now().strftime('%H%M%S_%f')[:-3]}.jpg"), im)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s') and view is not None:
            session_dir.mkdir(parents=True, exist_ok=True)
            path = session_dir / f"objects_{datetime.now().strftime('%H%M%S')}.jpg"
            cv2.imwrite(str(path), view)
            print('saved', path, flush=True)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
