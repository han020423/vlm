#!/usr/bin/python3
"""Jetson 온도·팬·전력 기록 노드(11/13). Jetson launch와 같이 켜져 시험마다 온도를 남긴다.

period_s(기본 2초)마다 /sys/class/thermal 온도(cpu·gpu·tj 등), 팬 PWM·RPM, INA3221 입력 전력(있으면)을 읽어
결과 폴더 thermal.jsonl에 쓰고, /diagnostics(diagnostic_msgs/DiagnosticArray, 이름 jetson_thermal)로 낸다.
tj가 95°C(Jetson 감속 시작) 이상이면 WARN, 99°C 이상이면 ERROR. 끝날 때 session.json에 최고·평균을 남긴다.
"""
import argparse
from datetime import datetime
import glob
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

ROOT = Path(os.environ.get('VLM_PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()
WARN_C, ERROR_C = 95., 99.


def read_int(path):
    try:
        return int(Path(path).read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def sample():
    """{'temps': {이름: °C}, 'pwm', 'rpm', 'power_w'}."""
    temps = {}
    for zone in sorted(glob.glob('/sys/class/thermal/thermal_zone*')):
        name = Path(zone, 'type').read_text().strip() if Path(zone, 'type').exists() else Path(zone).name
        v = read_int(Path(zone, 'temp'))
        if v is not None and v > -40000:
            temps[name.replace('-thermal', '')] = round(v / 1000, 1)
    pwm = next((v for v in (read_int(p) for p in glob.glob('/sys/class/hwmon/hwmon*/pwm1')) if v is not None), None)
    rpm = next((v for v in (read_int(p) for p in glob.glob('/sys/class/hwmon/hwmon*/rpm')) if v is not None), None)
    power = None
    for d in glob.glob('/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*'):
        for label in glob.glob(d + '/in*_label'):
            if Path(label).read_text().strip() in ('VDD_IN', 'VIN_SYS_5V0'):
                ch = Path(label).name.split('_')[0][2:]
                mv, ma = read_int(f'{d}/in{ch}_input'), read_int(f'{d}/curr{ch}_input')
                if mv is not None and ma is not None:
                    power = round(mv * ma / 1e6, 2)
    return dict(temps=temps, pwm=pwm, rpm=rpm, power_w=power)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--period-s', type=float, default=2.0)
    parser.add_argument('--duration', type=float, default=0)
    parser.add_argument('--output-dir', type=Path)
    from rclpy.utilities import remove_ros_args
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    out = (args.output_dir or ROOT/'results/ipc_vlm'/('thermal_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    out.mkdir(parents=True)
    import rclpy
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node('jetson_thermal')
    pub = node.create_publisher(DiagnosticArray, '/diagnostics', 10)
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.set())
    log = (out/'thermal.jsonl').open('w', buffering=1)
    tj_all, started = [], time.monotonic()
    print(f'온도 기록 | {args.period_s:.0f}초마다 | {out}', flush=True)
    try:
        while not stopped.is_set() and not (args.duration and time.monotonic()-started >= args.duration):
            s = sample()
            s.update(time=datetime.now().isoformat(timespec='seconds'), t_s=round(time.monotonic()-started, 1))
            log.write(json.dumps(s, ensure_ascii=False)+'\n')
            tj = s['temps'].get('tj', max(s['temps'].values(), default=0.))
            tj_all.append(tj)
            msg = DiagnosticArray()
            msg.header.stamp = node.get_clock().now().to_msg()
            st = DiagnosticStatus(name='jetson_thermal', hardware_id='jetson')
            st.level = DiagnosticStatus.ERROR if tj >= ERROR_C else DiagnosticStatus.WARN if tj >= WARN_C else DiagnosticStatus.OK
            st.message = f'tj {tj:.1f}C'
            st.values = [KeyValue(key=k, value=str(v)) for k, v in s['temps'].items()] + \
                        [KeyValue(key=k, value=str(s[k])) for k in ('pwm', 'rpm', 'power_w') if s[k] is not None]
            msg.status = [st]
            pub.publish(msg)
            if tj >= WARN_C and len(tj_all) % 15 == 1:
                print(f'온도 경고: tj {tj:.1f}C', flush=True)
            stopped.wait(args.period_s)
    finally:
        log.close()
        summary = dict(role='jetson_thermal', samples=len(tj_all), tj_max=max(tj_all, default=None),
                       tj_mean=round(sum(tj_all)/len(tj_all), 1) if tj_all else None, seconds=round(time.monotonic()-started))
        (out/'session.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"온도 기록 끝 | tj 최고 {summary['tj_max']} 평균 {summary['tj_mean']}", flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
