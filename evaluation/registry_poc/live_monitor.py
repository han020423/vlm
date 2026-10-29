#!/usr/bin/python3
"""실시간 등록 물체 검색 결과를 터미널에 보여 주고, 평가용 프레임을 저장한다(amr 기록 모드 없이).

/amr/vision/detections와 같은 stamp의 /camera/color/image_raw를 묶어 save_hz마다
<out>/<세션>/<stamp>_rgb.png, <stamp>_scene.json(make_review.py 형식)을 저장한다.
실행(WSL, ROS 환경): python3 live_monitor.py --out ~/vlm/results/registry_live_<날짜> [--save-hz 1]
"""
import argparse
from collections import Counter, OrderedDict
from datetime import datetime
import json
import math
from pathlib import Path
import time
import uuid

import cv2
import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray


def to_bgr(msg):
    rows = np.frombuffer(msg.data, np.uint8, count=msg.step * msg.height).reshape(msg.height, msg.step)
    frame = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    return frame[:, :, ::-1].copy() if msg.encoding == 'rgb8' else frame.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--save-hz', type=float, default=1.0)
    args = parser.parse_args()
    session = datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8]
    folder = args.out.expanduser() / session
    folder.mkdir(parents=True)
    rclpy.init()
    node = rclpy.create_node('registry_live_monitor')
    frames = OrderedDict()
    state = dict(last_save=0., last_print=0., messages=0, saved=0, registered=Counter(), info=None)

    def on_image(msg):
        frames[msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec] = msg
        while len(frames) > 30:
            frames.popitem(last=False)

    def on_info(msg):
        state['info'] = json.loads(msg.data)
        print(f"registry_info: gallery {state['info'].get('gallery_version')} "
              f"objects {[o['name'] for o in state['info'].get('objects', [])]}", flush=True)

    def on_detections(msg):
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        state['messages'] += 1
        items = []
        for d in msg.detections:
            r = d.results[0]
            p = r.pose.pose.position
            cx, cy, w, h = d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x, d.bbox.size_y
            position = [p.x, p.y, p.z] if all(math.isfinite(v) for v in (p.x, p.y, p.z)) else None
            items.append(dict(id=d.id, class_id=r.hypothesis.class_id, score=float(r.hypothesis.score),
                              box_xyxy=[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], position_xyz=position))
        for item in items:
            if item['class_id'].startswith('registered:'):
                state['registered'][item['class_id'][11:]] += 1
        now = time.monotonic()
        if now - state['last_print'] >= 0.5:
            state['last_print'] = now
            shown = [f"{i['class_id'].replace('registered:', 'REG:')}"
                     f"{'(%.2f)' % i['score'] if i['class_id'].startswith('registered:') else ''}"
                     f"@{i['position_xyz'][2]:.1f}m" if i['position_xyz'] else i['class_id'] for i in items]
            print(f"[{state['messages']:5d}] " + (', '.join(shown) if shown else '(박스 없음)'), flush=True)
        image = frames.get(stamp)
        if image is not None and now - state['last_save'] >= 1 / args.save_hz:
            state['last_save'] = now
            cv2.imwrite(str(folder / f'{stamp}_rgb.png'), to_bgr(image))
            (folder / f'{stamp}_scene.json').write_text(json.dumps(dict(
                record='registry_live_monitor', schema_version=1, stamp_ns=stamp, frame_id=msg.header.frame_id,
                image_width=image.width, image_height=image.height, registry_info=state['info'], detections=items)))
            state['saved'] += 1

    node.create_subscription(Image, '/camera/color/image_raw', on_image, qos_profile_sensor_data)
    node.create_subscription(Detection2DArray, '/amr/vision/detections', on_detections,
                             QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE))
    node.create_subscription(String, '/amr/vision/registry_info', on_info,
                             QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    print(f'저장 폴더: {folder}  (Ctrl+C로 종료)', flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        print(f"\n종료: detections {state['messages']}건, 저장 {state['saved']}프레임, 등록 물체 검출 {dict(state['registered'])}", flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
