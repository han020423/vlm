"""Two-host ROS topic round-trip test; run with system Python after ROS setup."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import statistics
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from std_msgs.msg import String
from sensor_msgs.msg import CompressedImage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=['responder', 'probe'])
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=30)
    parser.add_argument('--timeout', type=float, default=90)
    parser.add_argument('--image', type=Path)
    args = parser.parse_args()
    rclpy.init()
    node = Node('vlm_link_' + args.role)
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST)
    prefix = '/vlm_link_test/' + args.run_id
    replies = []
    counts = {'text': 0, 'image': 0}
    pub_reply = node.create_publisher(String, prefix + '/reply', qos) if args.role == 'responder' else None

    def reply(value):
        value['responder'] = socket.gethostname()
        pub_reply.publish(String(data=json.dumps(value)))

    def on_request(msg):
        packet = json.loads(msg.data)
        counts['text'] += 1
        reply(packet)

    def on_image(msg):
        counts['image'] += 1
        reply({'kind': 'image', 'seq': msg.header.stamp.sec,
               'sha256': hashlib.sha256(bytes(msg.data)).hexdigest(), 'bytes': len(msg.data)})

    if args.role == 'responder':
        node.create_subscription(String, prefix + '/request', on_request, qos)
        node.create_subscription(CompressedImage, prefix + '/image', on_image, qos)
        deadline = time.monotonic() + args.timeout
        print('RESPONDER_READY ' + socket.gethostname(), flush=True)
        try:
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.2)
        finally:
            result = {'role': args.role, 'host': socket.gethostname(), 'counts': counts}
    else:
        sub_reply = node.create_subscription(String, prefix + '/reply', lambda m: replies.append(json.loads(m.data)), qos)
        pub_text = node.create_publisher(String, prefix + '/request', qos)
        pub_image = node.create_publisher(CompressedImage, prefix + '/image', qos)
        deadline = time.monotonic() + min(args.timeout, 30)
        while time.monotonic() < deadline and (pub_text.get_subscription_count() == 0 or sub_reply.get_publisher_count() == 0):
            rclpy.spin_once(node, timeout_sec=.1)
        if pub_text.get_subscription_count() == 0 or sub_reply.get_publisher_count() == 0:
            result = {'success': False, 'error': 'peer discovery timeout', 'host': socket.gethostname()}
        else:
            rows = []
            media = args.image.read_bytes() if args.image else None
            digest = hashlib.sha256(media).hexdigest() if media else None
            for kind, count in [('text', args.count), ('image', 10 if media else 0)]:
                for seq in range(count):
                    started = time.monotonic()
                    if kind == 'text':
                        pub_text.publish(String(data=json.dumps({'kind': kind, 'seq': seq, 'sender': socket.gethostname()})))
                    else:
                        msg = CompressedImage()
                        msg.header.stamp.sec = seq
                        msg.header.frame_id = 'test_camera'
                        msg.format = 'png'
                        msg.data = media
                        pub_image.publish(msg)
                    matched = None
                    while time.monotonic() - started < 5:
                        rclpy.spin_once(node, timeout_sec=.02)
                        matched = next((x for x in replies if x.get('kind') == kind and x.get('seq') == seq), None)
                        if matched:
                            break
                    good = bool(matched) and (kind != 'image' or matched.get('sha256') == digest)
                    rows.append({'kind': kind, 'seq': seq, 'success': good,
                                 'rtt_ms': (time.monotonic() - started) * 1000, 'reply': matched})
                    print(json.dumps(rows[-1]), flush=True)
                    if not good:
                        break
            times = sorted(row['rtt_ms'] for row in rows if row['success'])
            result = {'role': args.role, 'host': socket.gethostname(), 'run_id': args.run_id,
                      'success': len(rows) == args.count + (10 if media else 0) and all(x['success'] for x in rows),
                      'rows': rows, 'image_bytes': len(media) if media else 0,
                      'mean_rtt_ms': statistics.mean(times) if times else None,
                      'p95_rtt_ms': times[max(0, int(len(times) * .95) - 1)] if times else None,
                      'max_rtt_ms': max(times) if times else None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('SUMMARY ' + json.dumps({k: v for k, v in result.items() if k != 'rows'}), flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0 if result.get('success', True) else 1


if __name__ == '__main__':
    raise SystemExit(main())
