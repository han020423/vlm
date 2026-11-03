"""ipc_vlm depth_enable 실제 ROS 확인: 기록 프레임을 카메라 토픽으로 재생하고, Jetson 쪽이 받을 토픽을 검사한다.

재생: /camera/color/image_raw(bgr8), /camera/depth/image_raw(16UC1, 같은 stamp), /camera/color/camera_info
검사: /vlm_live/image/compressed와 /vlm_live/depth/compressed가 같은 header로 오는지, 깊이를 풀면 그 프레임 원본을
      512로 최근접 축소한 값과 같은지, /vlm_live/camera_info의 K가 0.8배인지, 메시지 크기.
실행(WSL, ROS 환경, 별도 domain): python3 evaluation/check_depth_link.py --session <amr 기록> --seconds 20 --out <json>
ipc_vlm은 따로 `scripts/ipc_vlm.py --camera-source ros --depth --headless`로 실행한다.
"""
import argparse
import json
from pathlib import Path
import struct
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, required=True)
    ap.add_argument('--seconds', type=float, default=20)
    ap.add_argument('--fps', type=float, default=10)
    ap.add_argument('--frames', type=int, default=40)
    ap.add_argument('--prefix', default='/vlm_live')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--amr', action='store_true', help='amr detections·walls도 재생하고 /vlm_live/detections·walls 중계를 검사(ipc_vlm --detections)')
    args = ap.parse_args()
    scenes = sorted(args.session.glob('*_scene.json'))[:args.frames]
    frames = []
    for path in scenes:
        base = str(path).replace('_scene.json', '')
        scene = json.loads(path.read_text())
        frames.append((cv2.imread(base + '_rgb.png'), cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED),
                       scene['camera_k'], scene['detections']))
    rclpy.init()
    node = Node('check_depth_link')
    pub_c = node.create_publisher(Image, '/camera/color/image_raw', qos_profile_sensor_data)
    pub_d = node.create_publisher(Image, '/camera/depth/image_raw', qos_profile_sensor_data)
    pub_i = node.create_publisher(CameraInfo, '/camera/color/camera_info', qos_profile_sensor_data)
    sent = {}  # stamp_ns -> frame index
    got_img, got_depth, infos, got_det, got_walls = {}, {}, [], {}, {}
    if args.amr:
        from vision_msgs.msg import Detection2D, Detection2DArray, Detection3D, Detection3DArray, ObjectHypothesisWithPose
        rel5 = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        pub_det = node.create_publisher(Detection2DArray, '/amr/vision/detections', rel5)
        pub_walls = node.create_publisher(Detection3DArray, '/amr/vision/walls', rel5)
        ns_of = lambda h: h.stamp.sec * 1_000_000_000 + h.stamp.nanosec
        node.create_subscription(Detection2DArray, args.prefix + '/detections',
                                 lambda m: got_det.__setitem__(ns_of(m.header), (m.header.frame_id, len(m.detections))), rel5)
        node.create_subscription(Detection3DArray, args.prefix + '/walls',
                                 lambda m: got_walls.__setitem__(ns_of(m.header), (m.header.frame_id, [(d.id, d.bbox.size.x, d.header.frame_id) for d in m.detections])), rel5)

    def on_img(msg):
        got_img[msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec] = (msg.header.frame_id, len(msg.data))

    def on_depth(msg):
        got_depth[msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec] = (msg.header.frame_id, msg.format, bytes(msg.data))

    node.create_subscription(CompressedImage, args.prefix + '/image/compressed', on_img,
                             QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT))
    node.create_subscription(CompressedImage, args.prefix + '/depth/compressed', on_depth,
                             QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
    node.create_subscription(CameraInfo, args.prefix + '/camera_info', lambda m: infos.append(m),
                             QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    k = {'i': 0}

    def tick():
        idx = k['i'] % len(frames)
        k['i'] += 1
        bgr, depth, K, dets = frames[idx]
        stamp = node.get_clock().now().to_msg()
        ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        sent[ns] = idx
        c = Image(height=480, width=640, encoding='bgr8', step=640 * 3, data=bgr.tobytes())
        d = Image(height=480, width=640, encoding='16UC1', step=640 * 2, data=depth.astype('<u2').tobytes())
        info = CameraInfo(width=640, height=480, distortion_model='plumb_bob', k=[float(v) for v in K],
                          p=[K[0], 0., K[2], 0., 0., K[4], K[5], 0., 0., 0., 1., 0.])
        for m in (c, d, info):
            m.header.stamp, m.header.frame_id = stamp, 'camera_color_optical_frame'
        pub_d.publish(d)
        pub_i.publish(info)
        pub_c.publish(c)
        if args.amr:
            out = Detection2DArray()
            out.header = c.header
            for x in dets:
                item = Detection2D(header=c.header, id=x['id'])
                x1, y1, x2, y2 = x['box_xyxy']
                item.bbox.center.position.x, item.bbox.center.position.y = (x1 + x2) / 2, (y1 + y2) / 2
                item.bbox.size_x, item.bbox.size_y = x2 - x1, y2 - y1
                r = ObjectHypothesisWithPose()
                r.hypothesis.class_id = x['class_id']
                item.results.append(r)
                out.detections.append(item)
            pub_det.publish(out)
            walls = Detection3DArray()
            walls.header = c.header
            w = Detection3D(header=c.header, id='w0')
            w.bbox.center.position.z, w.bbox.center.orientation.w = 3.0, 1.0
            w.bbox.size.x, w.bbox.size.y, w.bbox.size.z = 2.0, 1.0, 0.2
            walls.detections.append(w)
            pub_walls.publish(walls)

    node.create_timer(1 / args.fps, tick)
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    # 검사
    paired = [s for s in got_img if s in got_depth]
    mismatch, sizes = 0, []
    for s in paired:
        frame_id, fmt, raw = got_depth[s]
        head = struct.unpack('<iff', raw[:12])
        dec = cv2.imdecode(np.frombuffer(raw[12:], np.uint8), cv2.IMREAD_UNCHANGED)
        ref = cv2.resize(frames[sent[s]][1], (512, 384), interpolation=cv2.INTER_NEAREST)
        ok = fmt == '16UC1; compressedDepth png' and head == (1, 0., 0.) and dec is not None and np.array_equal(dec, ref) \
            and frame_id == got_img[s][0]
        mismatch += not ok
        sizes.append(len(raw))
    info = infos[-1] if infos else None
    K0 = frames[0][2]
    amr_report = None
    if args.amr:
        with_walls = [s for s in got_img if s in got_walls]
        amr_report = dict(detections=len(got_det), walls=len(got_walls), images_with_walls=len(with_walls),
                          walls_header_ok=sum(got_walls[s][0] == got_img[s][0] and all(fid == got_img[s][0] for _, _, fid in got_walls[s][1])
                                              and [(i, sx) for i, sx, _ in got_walls[s][1]] == [('w0', 2.0)] for s in with_walls))
    report = dict(published=len(sent), images=len(got_img), depths=len(got_depth), paired=len(paired), mismatch=mismatch,
                  depth_bytes_mean=float(np.mean(sizes)) if sizes else None,
                  image_bytes_mean=float(np.mean([v[1] for v in got_img.values()])) if got_img else None,
                  camera_info=dict(width=info.width, height=info.height, k=list(info.k), frame_id=info.header.frame_id) if info else None,
                  amr=amr_report,
                  camera_info_k_expected=[round(K0[0] * 0.8, 4), round(K0[2] * 0.8, 4), round(K0[4] * 0.8, 4), round(K0[5] * 0.8, 4)])
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
