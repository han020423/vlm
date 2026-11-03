"""실환경 물체 결과 지연 기록(Jetson에서 실행). 같은 stamp의 영상 도착 → 물체 결과 도착, 영상 stamp → 도착, 노드 진단 마지막 값.

실행: python3 evaluation/probe_live_objects.py --seconds 300 --out <json>
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from vision_msgs.msg import Detection2DArray


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seconds', type=float, default=300)
    ap.add_argument('--prefix', default='/vlm_live')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    rclpy.init()
    node = Node('probe_live_objects')
    image_at, rows, diag, diag_samples = {}, [], {}, []
    key = lambda h: h.stamp.sec * 1_000_000_000 + h.stamp.nanosec

    def on_image(m):
        image_at[key(m.header)] = time.time()

    def on_objects(m):
        k, now = key(m.header), time.time()
        rows.append(dict(stamp_ns=k, image_to_objects_ms=(now - image_at[k]) * 1e3 if k in image_at else None,
                         stamp_to_objects_ms=(now - k / 1e9) * 1e3, n=len(m.detections)))

    def on_diag(m):
        for st in m.status:
            if st.name == 'jetson_objects':
                diag.update({kv.key: kv.value for kv in st.values})
                diag_samples.append(dict(diag))
    node.create_subscription(CompressedImage, args.prefix + '/image/compressed', on_image,
                             QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
    node.create_subscription(Detection2DArray, args.prefix + '/objects', on_objects, 10)
    node.create_subscription(DiagnosticArray, '/diagnostics', on_diag, 10)
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    stat = lambda v: dict(mean=float(np.mean(v)), p95=float(np.percentile(v, 95)), max=float(np.max(v))) if v else None
    lat = [r['image_to_objects_ms'] for r in rows if r['image_to_objects_ms'] is not None]
    report = dict(images=len(image_at), objects=len(rows), image_to_objects_ms=stat(lat),
                  stamp_to_objects_ms=stat([r['stamp_to_objects_ms'] for r in rows]), diagnostics=diag)
    args.out.write_text(json.dumps(dict(report=report, rows=rows, diagnostics_samples=diag_samples), ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False, indent=1))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
