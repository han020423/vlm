#!/usr/bin/python3
"""깊이 막힘(D) 노드. Jetson 물체 결과가 올 때마다 '앞길을 오래 막는 물체' 상태를 계산해 낸다(VLM 없음).

받는 것: <prefix>/objects (Detection2DArray, 전송 사진 좌표·광학 좌표 위치), <prefix>/camera_info (전송 사진 기준 K, latched),
         설정 jetson.block.odom_topic이 있으면 nav_msgs/Odometry(로봇이 서 있을 때만 시간을 센다).
내는 것: <prefix>/block (JSON 문자열, 물체 결과마다). state none/suspect/blocked, transition suspect/blocked/still_blocked/cleared.
이벤트(ACS 쪽)는 IPC(ipc_vlm.py)가 이 상태로 만든다. 4B 노드는 suspect에서 다음 질문을 당긴다.
규칙과 기준값은 src/blocking.py, 설정은 config/ipc_vlm.json jetson.block.
"""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
import uuid

ROOT = Path(os.environ.get('VLM_PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT))

ODOM_STALE_S = .5


def objects_from_msg(msg):
    """Detection2DArray → src/situation과 같은 물체 dict 목록."""
    items = []
    for d in msg.detections:
        if not d.results:
            continue
        r, p = d.results[0], d.results[0].pose.pose.position
        items.append(dict(id=d.id, class_id=r.hypothesis.class_id, score=float(r.hypothesis.score),
                          bbox=[d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x, d.bbox.size_y],
                          position=[p.x, p.y, p.z] if all(math.isfinite(v) for v in (p.x, p.y, p.z)) else None))
    return items


def serve(args, settings):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import CameraInfo
    from std_msgs.msg import String
    from vision_msgs.msg import Detection2DArray
    from src.blocking import BlockTracker
    cfg = settings['jetson'].get('block', {})
    prefix = settings['network']['topic_prefix'].rstrip('/')
    tracker = BlockTracker.from_config(cfg)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node('jetson_block')
    pub = node.create_publisher(String, prefix+'/block', 10)
    run_id = uuid.uuid4().hex[:8]  # 노드를 다시 켜면 block_id가 1부터 다시 시작하므로 이벤트 번호에 붙인다
    state = dict(k=None, speed=None, speed_at=0.)
    counts = dict(objects=0, suspect=0, blocked=0, still_blocked=0, cleared=0, no_camera_info=0)
    stopped = threading.Event()
    log = (args.output_dir/'block.jsonl').open('w', buffering=1)
    def on_info(msg):
        state['k'] = list(msg.k)
    def on_odom(msg):
        v = msg.twist.twist.linear
        state.update(speed=math.hypot(v.x, v.y), speed_at=time.monotonic())
    def on_objects(msg):
        counts['objects'] += 1
        if state['k'] is None:
            counts['no_camera_info'] += 1
        stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
        speed = state['speed'] if time.monotonic()-state['speed_at'] <= ODOM_STALE_S else None
        out = tracker.update(stamp, objects_from_msg(msg), state['k'], speed)
        out.update(schema_version=1, run_id=run_id, source_id=msg.header.frame_id, stamp_ns=stamp, speed_mps=speed)
        pub.publish(String(data=json.dumps(out, ensure_ascii=False)))
        if out['transition']:
            counts[out['transition']] += 1
            o = out['object'] or {}
            print(f"BLOCK {out['transition']} #{out['block_id']} | {o.get('class_id')} {o.get('distance_m')} m | {out['held_s']:.1f}s", flush=True)
        if out['state'] != 'none' or out['transition']:
            log.write(json.dumps(out, ensure_ascii=False)+'\n')
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(CameraInfo, prefix+'/camera_info', on_info, latched)
    node.create_subscription(Detection2DArray, prefix+'/objects', on_objects, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
    if cfg.get('odom_topic'):
        from nav_msgs.msg import Odometry
        node.create_subscription(Odometry, cfg['odom_topic'], on_odom, 10)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.set())
    session = dict(role='jetson_block', run_id=run_id, started=datetime.now().isoformat(), block=cfg, topic=prefix+'/block')
    print(f"깊이 막힘 노드 | {prefix}/objects → {prefix}/block | {cfg.get('max_z_m', .8)} m 안, "
          f"{cfg.get('suspect_s', 2.)}초 의심, {cfg.get('event_s', 5.)}초 막힘 | 로그 {args.output_dir}", flush=True)
    started = time.monotonic()
    try:
        while not stopped.is_set() and not (args.duration and time.monotonic()-started >= args.duration):
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        session.update(ended=datetime.now().isoformat(), counts=counts)
        (args.output_dir/'session.json').write_text(json.dumps(session, ensure_ascii=False, indent=2))
        log.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/ipc_vlm.json')
    parser.add_argument('--topic-prefix', help='ROS 토픽 접두사 덮어쓰기')
    parser.add_argument('--duration', type=float, default=0)
    parser.add_argument('--output-dir', type=Path)
    from rclpy.utilities import remove_ros_args
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    if args.duration < 0:
        parser.error('duration은 0 이상이어야 합니다.')
    args.output_dir = (args.output_dir or ROOT/'results/ipc_vlm'/('block_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    args.output_dir.mkdir(parents=True)
    settings = json.loads(args.config.read_text())
    if args.topic_prefix:
        settings['network']['topic_prefix'] = args.topic_prefix
    return serve(args, settings)


if __name__ == '__main__':
    raise SystemExit(main())
