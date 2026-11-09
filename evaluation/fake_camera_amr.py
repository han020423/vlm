"""카메라 드라이버와 amr_detection 대신 기록을 실제 토픽으로 낸다(카메라 없는 장비에서 IPC 전체 시험용).

기록 한 장(1초 간격 기록)을 hold_s초 동안 fps로 반복해 실제 시간 흐름과 맞춘다. 프레임마다 0~1 잡음을 더한다.
--session을 여러 번 주면 chunk_s초마다 다음 기록으로 넘어가며 돌린다(기록마다 이어서 재생).
--monitor: Jetson 결과(<prefix>/objects, result, situation)와 /diagnostics를 받아, 카메라 토픽 발행부터 각 결과 도착까지 시간을 JSON으로 저장한다.
내는 것(같은 stamp): /camera/color/image_raw(rgb8 640×480), /camera/depth/image_raw(16UC1 mm, 컬러 정렬),
/camera/color/camera_info, /amr/vision/detections(기록의 amr 박스, 640 좌표), /amr/vision/walls(빈 배열),
/amr/vision/floor_plane(JSON, 광학 좌표, TRANSIENT_LOCAL).
실행(ROS 환경): python3 evaluation/fake_camera_amr.py --session data/laptop_live_20261104/amr --seconds 600
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, Detection3DArray, ObjectHypothesisWithPose

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'evaluation'))
from floor_from_scene import floor_message


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, action='append', required=True)
    ap.add_argument('--chunk-s', type=float, default=60)
    ap.add_argument('--monitor', type=Path)
    ap.add_argument('--seconds', type=float, default=600)
    ap.add_argument('--fps', type=float, default=10)
    ap.add_argument('--hold-s', type=float, default=1.0)
    a = ap.parse_args()
    sessions = []
    for folder in a.session:
        frames = []
        sessions.append((folder.name, frames))
        for path in sorted(folder.glob('*_scene.json')):
            scene = json.loads(path.read_text())
            base = str(path).replace('_scene.json', '')
            bgr, depth = cv2.imread(base + '_rgb.png'), cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED)
            if bgr is None or depth is None or scene.get('floor') is None or bgr.shape[:2] != (480, 640):
                continue
            frames.append(dict(rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth=depth.astype(np.uint16), k=scene['camera_k'],
                               dets=scene['detections'], floor=floor_message(scene)))
        print(f'기록 {folder.name}: {len(frames)}장', flush=True)
    sessions = [s for s in sessions if s[1]]
    print(f'{len(sessions)}개 기록, {a.chunk_s}초씩 번갈아, 한 장 {a.hold_s}초, {a.fps}fps', flush=True)
    rclpy.init()
    node = Node('fake_camera_amr')
    rel = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub_rgb = node.create_publisher(Image, '/camera/color/image_raw', qos_profile_sensor_data)
    pub_depth = node.create_publisher(Image, '/camera/depth/image_raw', qos_profile_sensor_data)
    pub_info = node.create_publisher(CameraInfo, '/camera/color/camera_info', qos_profile_sensor_data)
    pub_det = node.create_publisher(Detection2DArray, '/amr/vision/detections', rel)
    pub_walls = node.create_publisher(Detection3DArray, '/amr/vision/walls', rel)
    pub_floor = node.create_publisher(String, '/amr/vision/floor_plane', latched)
    rng = np.random.default_rng(0)
    start = time.monotonic()
    count = 0
    played = {name: 0 for name, _ in sessions}
    sent = {}
    mon = dict(objects=[], result=[], situation=[], diagnostics=[], segments=[])
    if a.monitor:
        from diagnostic_msgs.msg import DiagnosticArray
        stamp_of = lambda h: h.stamp.sec * 1_000_000_000 + h.stamp.nanosec
        def on_objects(m):
            st = stamp_of(m.header)
            if st in sent:
                mon['objects'].append(dict(t=time.monotonic() - start, ms=(time.monotonic() - sent[st]) * 1e3, n=len(m.detections),
                                           registered=sum(d.results[0].hypothesis.class_id.startswith('registered:') for d in m.detections if d.results)))
        def on_result(m):
            item = json.loads(m.data)
            st = item.get('stamp_ns')
            if st in sent:
                mon['result'].append(dict(t=time.monotonic() - start, ms=(time.monotonic() - sent[st]) * 1e3, inference_ms=item.get('inference_ms'),
                                          success=item.get('success'), response=item.get('response')))
        def on_situation(m):
            item = json.loads(m.data)
            st = (item.get('stamps_ns') or [None])[-1]
            mon['situation'].append(dict(t=time.monotonic() - start, ms=(time.monotonic() - sent[st]) * 1e3 if st in sent else None,
                                         inference_ms=item.get('inference_ms'), status=item.get('status'), variant=item.get('prompt_variant'),
                                         answer=item.get('answer'), segment=mon['segments'][-1]['name'] if mon['segments'] else None))
        def on_diag(m):
            for d in m.status:
                if 'objects' in d.name:
                    mon['diagnostics'].append(dict(t=time.monotonic() - start, **{kv.key: kv.value for kv in d.values}))
        node.create_subscription(Detection2DArray, '/vlm_live/objects', on_objects, rel)
        node.create_subscription(String, '/vlm_live/result', on_result, 10)
        node.create_subscription(String, '/vlm_live/situation', on_situation, 10)
        node.create_subscription(DiagnosticArray, '/diagnostics', on_diag, 10)

    def tick():
        nonlocal count
        now = time.monotonic() - start
        name, frames = sessions[int(now / a.chunk_s) % len(sessions)]
        if not mon['segments'] or mon['segments'][-1]['name'] != name:
            mon['segments'].append(dict(t=now, name=name))
            print(f'{now:.0f}s 기록 {name}', flush=True)
        f = frames[(played[name] // max(1, int(a.hold_s * a.fps))) % len(frames)]
        played[name] += 1
        header = Image().header
        header.frame_id = 'camera_color_optical_frame'
        header.stamp = node.get_clock().now().to_msg()
        h, w = f['rgb'].shape[:2]
        rgb = f['rgb'] + (rng.integers(0, 2, f['rgb'].shape, dtype=np.uint8) & (f['rgb'] < 255))
        pub_rgb.publish(Image(header=header, height=h, width=w, encoding='rgb8', step=w * 3, data=rgb.tobytes()))
        pub_depth.publish(Image(header=header, height=h, width=w, encoding='16UC1', step=w * 2, data=f['depth'].tobytes()))
        pub_info.publish(CameraInfo(header=header, width=w, height=h, k=[float(v) for v in f['k']], distortion_model='plumb_bob'))
        out = Detection2DArray(header=header)
        for x in f['dets']:
            item = Detection2D(header=header, id=x['id'])
            x1, y1, x2, y2 = x['box_xyxy']
            item.bbox.center.position.x, item.bbox.center.position.y = (x1 + x2) / 2, (y1 + y2) / 2
            item.bbox.size_x, item.bbox.size_y = float(x2 - x1), float(y2 - y1)
            r = ObjectHypothesisWithPose()
            r.hypothesis.class_id, r.hypothesis.score = x['class_id'], float(x.get('score') or 1.0)
            pos = x.get('position_xyz') or [math.nan] * 3
            r.pose.pose.position.x, r.pose.pose.position.y, r.pose.pose.position.z = (math.nan if v is None else float(v) for v in pos)
            item.results.append(r)
            out.detections.append(item)
        pub_det.publish(out)
        pub_walls.publish(Detection3DArray(header=header))
        stamp = header.stamp.sec * 1_000_000_000 + header.stamp.nanosec
        if count % int(a.fps) == 0:
            pub_floor.publish(String(data=json.dumps(dict(f['floor'], stamp_ns=stamp))))
        sent[stamp] = time.monotonic()
        while len(sent) > 300:
            sent.pop(next(iter(sent)))
        count += 1

    node.create_timer(1 / a.fps, tick)
    while time.monotonic() - start < a.seconds:
        rclpy.spin_once(node, timeout_sec=.01)
    print('보낸 프레임', count, flush=True)
    if a.monitor:
        a.monitor.write_text(json.dumps(dict(sent=count, seconds=a.seconds, **mon), ensure_ascii=False), encoding='utf-8')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
