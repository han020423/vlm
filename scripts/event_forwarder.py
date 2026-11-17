#!/usr/bin/python3
"""IPC 이벤트를 ACS로 넘기는 노드(11/17, ACS 형식 정해지기 전 시험판).

<prefix>/event(std_msgs/String JSON: 막힘 blocked·still_blocked·cleared·blocked_detail, 4B abnormal)를 받아
--acs-url로 HTTP POST(JSON)한다. 이벤트의 image(IPC 결과 폴더의 사진 경로)가 있으면 사진을 image_png_b64로 붙인다.
보내기는 따로 도는 스레드가 순서대로 하고, 실패하면 1초 간격으로 --retries번 다시 보낸다(ROS 콜백은 막지 않음).
보낸 결과는 결과 폴더 forward.jsonl에 남긴다. ACS 형식이 정해지면 to_acs()만 바꾼다.
"""
import argparse
import base64
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time
import urllib.request

ROOT = Path(os.environ.get('VLM_PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()


def to_acs(event):
    """IPC 이벤트 dict → ACS로 보낼 dict. 지금은 그대로 두고 사진만 base64로 붙인다."""
    out = dict(event)
    path = event.get('image')
    if path and Path(path).is_file():
        out['image_png_b64'] = base64.b64encode(Path(path).read_bytes()).decode()
    return out


def post(url, body, timeout=3.):
    """JSON POST. 반환: HTTP 상태 코드(예외는 부르는 쪽)."""
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode('utf-8'),
                                 headers={'Content-Type': 'application/json; charset=utf-8'}, method='POST')
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return res.status


def sender(url, jobs, log, retries, stopped):
    while not stopped.is_set() or not jobs.empty():
        try:
            event = jobs.get(timeout=.2)
        except queue.Empty:
            continue
        row = dict(event_id=event.get('event_id'), kind=event.get('kind'), queued=event.pop('_queued'))
        for attempt in range(1, retries + 2):
            try:
                row.update(status=post(url, to_acs(event)), attempts=attempt, error=None)
                break
            except Exception as exc:  # 연결 실패·시간 초과·HTTP 오류 모두 다시 시도
                row.update(status=None, attempts=attempt, error=f'{type(exc).__name__}: {exc}')
                if attempt <= retries:
                    time.sleep(1.)
        row['sent_s'] = round(time.monotonic() - row['queued'], 3)
        log.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f"ACS {'OK' if row['status'] == 200 else 'FAIL'} {row['kind']} {row['event_id'] or ''} {row['sent_s']}s"
              + (f" {row['error']}" if row['error'] else ''), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acs-url', required=True, help='예: http://127.0.0.1:8080/events')
    parser.add_argument('--config', type=Path, default=ROOT / 'config/ipc_vlm.json')
    parser.add_argument('--topic-prefix')
    parser.add_argument('--retries', type=int, default=3)
    parser.add_argument('--duration', type=float, default=0)
    parser.add_argument('--output-dir', type=Path)
    from rclpy.utilities import remove_ros_args
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    prefix = args.topic_prefix or json.loads(args.config.read_text(encoding='utf-8'))['network'].get('topic_prefix', '/vlm_live')
    out = (args.output_dir or ROOT / 'results/ipc_vlm' / ('acs_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    out.mkdir(parents=True)
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from std_msgs.msg import String
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node('event_forwarder')
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.set())
    jobs = queue.Queue()
    log = (out / 'forward.jsonl').open('w', buffering=1)

    def on_event(msg):
        try:
            event = json.loads(msg.data)
        except ValueError:
            return
        if isinstance(event, dict):
            event['_queued'] = time.monotonic()
            jobs.put(event)
    node.create_subscription(String, prefix + '/event', on_event, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
    thread = threading.Thread(target=sender, args=(args.acs_url, jobs, log, args.retries, stopped), daemon=True)
    thread.start()
    print(f'이벤트 전달 | {prefix}/event → {args.acs_url} | {out}', flush=True)
    started = time.monotonic()
    try:
        while not stopped.is_set() and not (args.duration and time.monotonic() - started >= args.duration):
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        stopped.set()
        thread.join(timeout=10)
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
