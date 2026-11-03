"""jetson_objects 노드 ROS 재생 시험: ipc_vlm이 보내는 것과 같은 /vlm_live 토픽을 기록으로 만들어 넣고 /vlm_live/objects를 받는다.

프레임마다 camera_info(latched), floor_plane(latched), detections, walls(빈 배열), depth, image 순서로 보내고
그 stamp의 objects가 올 때까지 기다린 뒤 다음 프레임을 보낸다. 받은 결과를 check_objects_core.py 결과와 비교한다.
실행(Jetson, ROS 환경, 노드는 따로 실행): python3 evaluation/check_objects_node.py --session <기록> --core <core json> --out <json>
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
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, Detection3DArray, ObjectHypothesisWithPose

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'evaluation'))
from scripts.ipc_vlm import encode_depth
from floor_from_scene import floor_message
from check_objects_core import transmit

SOURCE = 'replay_color_optical_frame'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, required=True)
    ap.add_argument('--core', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--timeout', type=float, default=5.0)
    args = ap.parse_args()
    rclpy.init()
    node = Node('check_objects_node')
    rel = lambda n: QoSProfile(depth=n, reliability=ReliabilityPolicy.RELIABLE)
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub_img = node.create_publisher(CompressedImage, '/vlm_live/image/compressed', QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    pub_depth = node.create_publisher(CompressedImage, '/vlm_live/depth/compressed', rel(5))
    pub_det = node.create_publisher(Detection2DArray, '/vlm_live/detections', rel(10))
    pub_walls = node.create_publisher(Detection3DArray, '/vlm_live/walls', rel(5))
    pub_info = node.create_publisher(CameraInfo, '/vlm_live/camera_info', latched)
    pub_floor = node.create_publisher(String, '/vlm_live/floor_plane', latched)
    got, diag = {}, {}
    from diagnostic_msgs.msg import DiagnosticArray
    def on_diag(m):
        for st in m.status:
            if st.name == 'jetson_objects':
                diag.update({kv.key: kv.value for kv in st.values})
    node.create_subscription(DiagnosticArray, '/diagnostics', on_diag, 10)
    node.create_subscription(Detection2DArray, '/vlm_live/objects',
                             lambda m: got.__setitem__(m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec, m), rel(5))
    # 노드가 구독을 만들 때까지 기다린다.
    end = time.monotonic() + 60
    while pub_img.get_subscription_count() == 0 and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    results, sent, timeouts, latencies = [], 0, 0, []
    for k_, path in enumerate(sorted(args.session.glob('*_scene.json'))):
        scene = json.loads(path.read_text())
        base = str(path).replace('_scene.json', '')
        bgr, depth = cv2.imread(base + '_rgb.png'), cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED)
        if bgr is None or depth is None or scene.get('floor') is None:
            continue
        small, d, k, dets = transmit(scene, bgr, depth)
        stamp = scene['stamp_ns']
        header = CompressedImage().header
        header.frame_id = SOURCE
        header.stamp.sec, header.stamp.nanosec = divmod(stamp, 1_000_000_000)
        info = CameraInfo(width=512, height=384, k=[float(v) for v in k], distortion_model='plumb_bob')
        info.header = header
        pub_info.publish(info)
        pub_floor.publish(String(data=json.dumps(floor_message(scene))))
        out = Detection2DArray(header=header)
        for x in dets:
            item = Detection2D(header=header, id=x['id'])
            x1, y1, x2, y2 = x['box']
            item.bbox.center.position.x, item.bbox.center.position.y = (x1 + x2) / 2, (y1 + y2) / 2
            item.bbox.size_x, item.bbox.size_y = x2 - x1, y2 - y1
            r = ObjectHypothesisWithPose()
            r.hypothesis.class_id, r.hypothesis.score = x['class_id'], 1.0
            pos = x['position'] or [math.nan] * 3
            r.pose.pose.position.x, r.pose.pose.position.y, r.pose.pose.position.z = (float(v) for v in pos)
            item.results.append(r)
            out.detections.append(item)
        pub_det.publish(out)
        pub_walls.publish(Detection3DArray(header=header))
        dmsg = CompressedImage(header=header, format='16UC1; compressedDepth png', data=encode_depth(d, 1.0))
        pub_depth.publish(dmsg)
        ok, png = cv2.imencode('.png', small, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        time.sleep(0.02)  # 깊이·박스가 먼저 도착하게(ipc_vlm과 같은 순서)
        t0 = time.monotonic()
        pub_img.publish(CompressedImage(header=header, format='bgr8; png compressed bgr8', data=png.tobytes()))
        sent += 1
        end = t0 + args.timeout
        while stamp not in got and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.01)
        if stamp not in got:
            timeouts += 1
            continue
        latencies.append((time.monotonic() - t0) * 1e3)
        m = got.pop(stamp)
        objs = []
        for x in m.detections:
            r = x.results[0]
            cx, cy, w, h = x.bbox.center.position.x, x.bbox.center.position.y, x.bbox.size_x, x.bbox.size_y
            objs.append(dict(id=x.id, class_id=r.hypothesis.class_id, score=r.hypothesis.score,
                             box=[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
        results.append(dict(frame=k_, stamp_ns=stamp, objects=objs))
        time.sleep(0.21)  # 노드 rate_hz 5
    # check_objects_core 결과와 비교(YOLO 통과 항목은 제외하고 s·o 물체만)
    core_frames = {f['stamp_ns']: f for f in json.loads(args.core.read_text())['frames']}
    same_frames, diffs = 0, []
    for r in results:
        c = core_frames.get(r['stamp_ns'])
        if c is None:
            continue
        mine = sorted((o['id'], o['class_id'], tuple(round(v, 2) for v in o['box'])) for o in r['objects']
                      if o['class_id'] == 'obstacle' or o['class_id'].startswith('registered:'))
        ref = sorted((o['id'], f"registered:{o['name']}" if o['name'] else 'obstacle', tuple(round(v, 2) for v in o['box']))
                     for o in c['objects'])
        if mine == ref:
            same_frames += 1
        else:
            diffs.append(dict(frame=r['frame'], node=mine, core=ref))
    report = dict(sent=sent, received=len(results), timeouts=timeouts, same_as_core=same_frames, different=len(diffs),
                  publish_to_objects_ms=dict(mean=float(np.mean(latencies)), p95=float(np.percentile(latencies, 95)),
                                             max=float(np.max(latencies))) if latencies else None,
                  node_diagnostics=dict(diag), diffs=diffs[:5])
    args.out.write_text(json.dumps(dict(report=report, frames=results), indent=1))
    print(json.dumps(report, indent=1)[:3000])
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
