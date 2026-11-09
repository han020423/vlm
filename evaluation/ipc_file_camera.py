"""카메라 없이 IPC 프로그램(scripts/ipc_vlm.py)을 그대로 돌린다. 카메라 대신 사진 순서표를 실시간처럼 읽는다.

순서표 구간: (사진 목록, 구간 초). 구간 안에서 사진을 차례로 돌려 15fps로 내고, 프레임마다 0~1 잡음을 더해 같은 사진이 다시 가지 않게 한다.
기본 순서: 11/04 기록 40초 → 쓰러진 사람(GPT) 25초 → 쏟아진 짐(GPT) 25초 → 11/04 기록 40초, 반복.
그 밖의 인자는 ipc_vlm.py 그대로 넘긴다(ROS 환경에서 실행).
실행(WSL Ubuntu-24.04): VLM_ROS_PEER=192.168.0.26 source scripts/ros2_link_env.sh; python3 evaluation/ipc_file_camera.py --duration 600
"""
from collections import deque
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import ipc_vlm

RECORD = sorted((ROOT / 'data/laptop_live_20261104/amr').glob('*_rgb.png'))
GPT = ROOT / 'output/warehouse_camera_test_20261106'
HAZ = ROOT / 'output/warehouse_hazards_14_20261106'
PLAN = [(RECORD[:80], 40), ([GPT / 'fallen_2.png'], 25), ([HAZ / 'spill_goods_1.png'], 25), (RECORD[80:], 40)]
FPS = 15


class FileCamera:
    """ipc_vlm.Camera와 같은 snapshot() 형식: (번호, 수집 monotonic, stamp_ns, BGR 640×480)."""
    def __init__(self, config, stop):
        self.config, self.stop = config, stop
        self.lock = threading.Lock()
        self.latest, self.error = None, '사진 읽는 중'
        self.count = self.reconnects = 0
        self.times = deque(maxlen=90)
        self.device, self.actual = 'files', dict(width=640, height=480, fps=FPS)
        self.segment = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def snapshot(self):
        with self.lock:
            fps = (len(self.times)-1)/(self.times[-1]-self.times[0]) if len(self.times) > 1 and self.times[-1] > self.times[0] else 0
            return self.latest, self.error, fps

    def run(self):
        import cv2
        import numpy as np
        cache = {}
        def load(path):
            if path not in cache:
                cache[path] = cv2.resize(cv2.imread(str(path)), (640, 480), interpolation=cv2.INTER_AREA)
            return cache[path]
        rng = np.random.default_rng(0)
        last_stamp = 0
        while not self.stop.is_set():
            for n, (paths, seconds) in enumerate(PLAN):
                self.segment = n
                print(f'FILE_CAMERA 구간 {n}: {paths[0].name} 외 {len(paths)-1}장, {seconds}초', flush=True)
                start = time.monotonic()
                i = 0
                while not self.stop.is_set() and time.monotonic()-start < seconds:
                    base = load(paths[int((time.monotonic()-start)/seconds*len(paths)) % len(paths)])
                    frame = np.clip(base.astype(np.int16) + rng.integers(0, 2, base.shape, dtype=np.int16), 0, 255).astype(np.uint8)
                    captured = time.monotonic()
                    last_stamp = max(time.time_ns(), last_stamp+1)
                    with self.lock:
                        self.count += 1
                        self.latest = (self.count, captured, last_stamp, frame)
                        self.times.append(captured)
                        self.error = None
                    i += 1
                    self.stop.wait(max(0., start + i / FPS - time.monotonic()))


if __name__ == '__main__':
    ipc_vlm.Camera = FileCamera
    raise SystemExit(ipc_vlm.main())
