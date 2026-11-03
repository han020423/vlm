"""실환경 물체 결과 장면 저장(Jetson, 구독만): 일정 간격으로 영상 위에 같은 stamp 물체 박스를 그려 저장한다.
실행: python3 evaluation/snap_live_objects.py --seconds 90 --every 10 --out <폴더>"""
import argparse
from collections import OrderedDict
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seconds', type=float, default=90)
    ap.add_argument('--every', type=float, default=10)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = Node('snap_live_objects')
    images, state = OrderedDict(), {'last': 0.0, 'n': 0}
    key = lambda h: h.stamp.sec * 1_000_000_000 + h.stamp.nanosec

    def on_image(m):
        images[key(m.header)] = bytes(m.data)
        while len(images) > 30:
            images.popitem(last=False)

    def on_objects(m):
        k = key(m.header)
        if k not in images or time.monotonic() - state['last'] < args.every:
            return
        state['last'] = time.monotonic()
        im = cv2.imdecode(np.frombuffer(images[k], np.uint8), cv2.IMREAD_COLOR)
        for d in m.detections:
            if not d.results:
                continue
            r = d.results[0]
            cls, z = r.hypothesis.class_id, r.pose.pose.position.z
            cx, cy, w, h = d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x, d.bbox.size_y
            col = (255, 120, 0) if cls == 'person' else (220, 0, 220) if cls.startswith('registered:') else (0, 140, 255) if cls == 'obstacle' else (0, 200, 0)
            near = math.isfinite(z) and z <= 3.0
            cv2.rectangle(im, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)), col, 2 if near else 1)
            cv2.putText(im, cls.replace('registered:', 'R:') + (f' {z:.1f}m' if math.isfinite(z) else ''),
                        (int(cx - w / 2) + 2, max(10, int(cy - h / 2) + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
        state['n'] += 1
        cv2.imwrite(str(args.out / f'snap_{state["n"]:02d}.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 90])

    node.create_subscription(CompressedImage, '/vlm_live/image/compressed', on_image, QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
    node.create_subscription(Detection2DArray, '/vlm_live/objects', on_objects, 10)
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    print('saved', state['n'])
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
