"""IPC(ipc_vlm)가 보내는 /vlm_live 토픽을 기록으로 계속 재생하고 Jetson VLM 결과(/vlm_live/result)를 받는다.

보내는 것(프레임마다, stamp는 현재 시각): camera_info·floor_plane(latched), detections(amr 박스, 512 좌표), walls(빈 배열),
depth(compressedDepth), image(PNG). 받는 것: result의 지연(영상 발행→결과), object_context 상태·물체, v1 사람 상태.
실행(Jetson, ROS 환경): python3 evaluation/replay_vlm_live.py --session <기록> --seconds 90 --fps 5 --out <json>
"""
import argparse
from collections import Counter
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
from diagnostic_msgs.msg import DiagnosticArray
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
    ap.add_argument('--seconds', type=float, default=90)
    ap.add_argument('--fps', type=float, default=5)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--noise', action='store_true', help='프레임마다 0~1 잡음을 더한다. 기록을 반복해도 같은 사진이 다시 가지 않아 실제 카메라처럼 된다')
    args = ap.parse_args()
    frames = []
    for path in sorted(args.session.glob('*_scene.json')):
        scene = json.loads(path.read_text())
        base = str(path).replace('_scene.json', '')
        bgr, depth = cv2.imread(base + '_rgb.png'), cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED)
        if bgr is None or depth is None or scene.get('floor') is None:
            continue
        small, d, k, dets = transmit(scene, bgr, depth)
        ok, png = cv2.imencode('.png', small, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        frames.append(dict(small=small, png=png.tobytes(), depth=encode_depth(d, 1.0), k=k, dets=dets, floor=json.dumps(floor_message(scene))))
    rclpy.init()
    node = Node('replay_vlm_live')
    rel = lambda n: QoSProfile(depth=n, reliability=ReliabilityPolicy.RELIABLE)
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub_img = node.create_publisher(CompressedImage, '/vlm_live/image/compressed', QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    pub_depth = node.create_publisher(CompressedImage, '/vlm_live/depth/compressed', rel(5))
    pub_det = node.create_publisher(Detection2DArray, '/vlm_live/detections', rel(10))
    pub_walls = node.create_publisher(Detection3DArray, '/vlm_live/walls', rel(5))
    pub_info = node.create_publisher(CameraInfo, '/vlm_live/camera_info', latched)
    pub_floor = node.create_publisher(String, '/vlm_live/floor_plane', latched)
    sent_at, results = {}, []

    def on_result(m):
        item = json.loads(m.data)
        stamp = item.get('stamp_ns')
        if stamp in sent_at:
            item['_latency_ms'] = (time.monotonic() - sent_at[stamp]) * 1e3
            results.append(item)
    node.create_subscription(String, '/vlm_live/result', on_result, 10)
    objects_at, diag = {}, {}

    def on_objects(m):
        stamp = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
        if stamp in sent_at:
            objects_at[stamp] = (time.monotonic() - sent_at[stamp]) * 1e3

    def on_diag(m):
        for st in m.status:
            if 'objects' in st.name:
                diag.update({kv.key: kv.value for kv in st.values})
    node.create_subscription(Detection2DArray, '/vlm_live/objects', on_objects, 10)
    node.create_subscription(DiagnosticArray, '/diagnostics', on_diag, 10)
    i = {'k': 0}
    rng = np.random.default_rng(0)

    def tick():
        f = frames[i['k'] % len(frames)]
        i['k'] += 1
        header = CompressedImage().header
        header.frame_id = SOURCE
        header.stamp = node.get_clock().now().to_msg()
        stamp = header.stamp.sec * 1_000_000_000 + header.stamp.nanosec
        info = CameraInfo(width=512, height=384, k=[float(v) for v in f['k']], distortion_model='plumb_bob')
        info.header = header
        pub_info.publish(info)
        pub_floor.publish(String(data=f['floor']))
        out = Detection2DArray(header=header)
        for x in f['dets']:
            item = Detection2D(header=header, id=x['id'])
            x1, y1, x2, y2 = x['box']
            item.bbox.center.position.x, item.bbox.center.position.y = (x1 + x2) / 2, (y1 + y2) / 2
            item.bbox.size_x, item.bbox.size_y = x2 - x1, y2 - y1
            r = ObjectHypothesisWithPose()
            r.hypothesis.class_id, r.hypothesis.score = x['class_id'], 1.0
            pos = x['position'] or [math.nan] * 3
            r.pose.pose.position.x, r.pose.pose.position.y, r.pose.pose.position.z = (math.nan if v is None else float(v) for v in pos)
            item.results.append(r)
            out.detections.append(item)
        pub_det.publish(out)
        pub_walls.publish(Detection3DArray(header=header))
        pub_depth.publish(CompressedImage(header=header, format='16UC1; compressedDepth png', data=f['depth']))
        sent_at[stamp] = time.monotonic()
        data = f['png']
        if args.noise:
            data = cv2.imencode('.png', f['small'] + (rng.integers(0, 2, f['small'].shape, dtype=np.uint8) & (f['small'] < 255)), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
        pub_img.publish(CompressedImage(header=header, format='bgr8; png compressed bgr8', data=data))

    node.create_timer(1 / args.fps, tick)
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.01)
    lat = [r['_latency_ms'] for r in results if r.get('success')]
    for r in results:  # 이 결과가 쓴 영상의 물체 결과 도착(영상 발행 기준), 그 뒤 결과까지 걸린 시간
        if r.get('stamp_ns') in objects_at:
            r['_objects_ms'] = objects_at[r['stamp_ns']]
            r['_after_objects_ms'] = r['_latency_ms'] - r['_objects_ms']
    obj_lat = list(objects_at.values())
    stat = lambda v: dict(mean=float(np.mean(v)), p95=float(np.percentile(v, 95)), max=float(np.max(v))) if v else None
    ctx = Counter((r.get('object_context') or {}).get('status') for r in results)
    labels = Counter(o['class_id'] for r in results for o in (r.get('object_context') or {}).get('objects', []))
    person = Counter(((r.get('amr_queries') or {}).get('person') or {}).get('status') for r in results)
    texts = [(r.get('object_context') or {}).get('text') for r in results if (r.get('object_context') or {}).get('text')]
    report = dict(sent=i['k'], results=len(results), success=sum(bool(r.get('success')) for r in results),
                  latency_ms=dict(mean=float(np.mean(lat)), p95=float(np.percentile(lat, 95)), max=float(np.max(lat)),
                                  over_1s=int(sum(v > 1000 for v in lat))) if lat else None,
                  inference_ms_mean=float(np.mean([r['inference_ms'] for r in results if r.get('inference_ms')])) if results else None,
                  objects_ms_all=stat(obj_lat), objects_received=len(obj_lat),
                  used_objects_ms=stat([r['_objects_ms'] for r in results if '_objects_ms' in r]),
                  used_after_objects_ms=stat([r['_after_objects_ms'] for r in results if '_after_objects_ms' in r]),
                  objects_node_diagnostics=diag,
                  object_context=dict(ctx), labels=dict(labels.most_common(12)), v1_person=dict(person),
                  context_text_examples=[t for t in texts if 'registered' in t][:2] or texts[:2])
    args.out.write_text(json.dumps(dict(report=report, results=results), ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False, indent=1))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
