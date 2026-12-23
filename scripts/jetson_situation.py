#!/usr/bin/python3
"""큰 VLM(4B) 상황 판단 노드. 일정 간격(기본 3초)마다 최근 사진 3장으로 정상/이상을 묻는다.

jetson_vlm.py(2B)와 따로 도는 프로세스다. IPC가 보내는 사진(<prefix>/image/compressed)과
Jetson 물체 노드 결과(<prefix>/objects), 바닥 평면(<prefix>/floor_plane, 카메라 K)을 받아 쓰고,
결과를 <prefix>/situation(JSON)으로 낸다. 이전 질문이 안 끝났으면 그 차례는 건너뛴다.
amr 앞길 막힘(IPC가 중계한 <prefix>/path_block)이 새로 BLOCKED가 되면 그 순간의 사진 3장을 잡아 두고(BlockQuestions) 다음 질문을 바로 당겨
그 사진으로 묻는다(11/23). 그 답에 block_id를 붙인다(설명용). 4B가 바빠 몇 초 뒤에 물어도 막힌 때의 장면을 설명한다.
막힘 질문 글(12/23): 설정 jetson.situation_block_prompt(launch block_prompt) scene(기본) = 평소 질문과 같은 글 / stop_fact = 맨 앞에 정지 사실(IPC <prefix>/block_context:
정지 종류·앞/뒤·거리)을 넣고 막힘 여부 대신 대상이 무엇을 하나·곧 비킬까·직원이 할 일을, 번호 대신 이름으로 묻는다(src/situation.build_block_prompt). 답 키·status 줄은 같다.
프롬프트·대상 고르기는 src/situation.py. 5번 status 줄은 설정 jetson.situation_status(11/17 기본 amr_strict4 = 사람이 지금 조치할 위험만 이상 / amr_cable = 11/16판). 시스템 Python은 ROS만, 자식 프로세스는 VLM 가상환경만 쓴다.
"""
import argparse
import base64
from collections import OrderedDict, deque
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import threading
import time
import traceback
import queue
import uuid

ROOT = Path(os.environ.get('VLM_PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT))
from scripts.jetson_vlm import MAX_PNG, png_dimensions

DEFAULT_CHECKPOINT = 'models/qwen3vl4b_int4_awq_128_512'
GAP_S = 1.0       # 사진 3장 간격
GAP_SLOP_S = .45  # 원하는 시각과 실제 사진 시각의 허용 차이


def earlier_frames(frames, last, gap_s=GAP_S, slop_s=GAP_SLOP_S):
    """끝 장 last보다 2·gap_s, gap_s 앞에 가장 가까운 사진 두 장. 모자라면 None."""
    picks = []
    for back in (2, 1):
        want = last[0] - back * gap_s * 1e9
        best = min(frames, key=lambda f: abs(f[0] - want))
        if abs(best[0] - want) > slop_s * 1e9 or best[0] >= last[0] or (picks and best[0] <= picks[-1][0]):
            return None
        picks.append(best)
    return picks


def choose_frames(frames, objects_ready, now, gap_s=GAP_S, slop_s=GAP_SLOP_S):
    """frames: 시각 순 [(stamp_ns, received_at, request_id)]. 끝 장은 물체 결과가 온 가장 새 사진(1초 이내),
    없으면 가장 새 사진. 앞 두 장은 끝 장보다 gap_s·2·gap_s 앞에 가장 가까운 사진. 모자라면 None."""
    if not frames or now - frames[-1][1] > 1:
        return None
    last = next((f for f in reversed(frames) if f[2] in objects_ready and now - f[1] <= 1), frames[-1])
    earlier = earlier_frames(frames, last, gap_s, slop_s)
    return earlier + [last] if earlier else None


class BlockQuestions:
    """막힘 질문 대기열(11/23, ROS 없음). 새 block_id가 BLOCKED가 되면 그 순간(since = 막힘 판정 stamp - held_s)의 사진 3장·마지막 장의
    물체 결과·카메라 값·2B 분류를 잡아 두고, 차례가 되면 그것으로 묻는다.
    - 마지막 장: since에 가장 가까운 사진(slop_s 안) 중 물체 결과가 온 것. 앞 두 장은 choose_frames와 같은 1초 간격.
    - 물체 결과는 막힘 판정을 받은 뒤 wait_s까지 기다린다. 근거: 11/23 17:07 실측 64건에서 사진을 받고 물체 결과까지 갖춰 묻는 데(queue_ms)
      중앙 0.29초·95% 0.5초·최대 0.76초. 그때까지 안 오면 물체 결과 없이(사진만) 묻는다.
    - 사진이 모자라면 picks가 None이고, 부르는 쪽이 예전처럼 최신 사진으로 묻는다(결과 photo_moment 'now').
    - 질문을 예약한 판정 메시지의 stamp(tag_ns)를 답에 그대로 돌려준다(block_stamp_ns). IPC가 그것으로 막힘을 찾는다.
    - 같은 번호는 한 번만 묻는다. 한 막힘 안에서 BLOCKED가 풀렸다 다시 되는 깜빡임(실측 196구간 중 14개)도 같은 막힘이다.
      판정이 gap_new_s 넘게 끊긴 뒤(amr 재시작은 실측 5.4초) 같은 번호가 다른 시각에 BLOCKED가 되면 새 막힘으로 묻는다.
    - 최근 keep개만 두고(넘치면 오래된 것을 버림) max_age_s가 지나면 버린다. 막힘 질문을 연달아 하지 않는다(사이에 지금 장면을 한 번 묻는다).
    PNG는 frames가 4초 뒤 지워지므로 따로 들고 있는다."""

    def __init__(self, keep=2, wait_s=1., max_age_s=30., gap_s=GAP_S, slop_s=GAP_SLOP_S, gap_new_s=2.):
        self.gap_new_s = gap_new_s
        self.keep, self.wait_s, self.max_age_s, self.gap_s, self.slop_s = keep, wait_s, max_age_s, gap_s, slop_s
        self.asked = {}          # 물은 block_id → 마지막 BLOCKED 시작 시각 ns
        self.before_gap = {}     # 판정이 끊기기 전의 asked
        self.last = self.last_ns = 0
        self.items = deque()     # 잡아 둔 막힘, 먼저 막힌 순서
        self.served = False      # 바로 앞 질문이 막힘 질문이었나
        self.dropped = 0

    def on_block(self, block_id, blocked, stamp_ns, held_s, now, frames, pngs):
        """막힘 판정 하나. 새로 BLOCKED가 된 구간이면 잡아 두기를 시작하고 True."""
        since_ns = stamp_ns - int(held_s * 1e9)
        if block_id < self.last:  # amr을 다시 켜 번호가 처음부터 다시 시작함
            self.asked, self.before_gap = {}, {}
        elif stamp_ns - self.last_ns > self.gap_new_s * 1e9:  # 판정이 끊김: 번호가 같아도 amr을 다시 켠 것일 수 있음
            self.before_gap, self.asked = {**self.before_gap, **self.asked}, {}
        self.last, self.last_ns = block_id, stamp_ns
        if not blocked or not block_id:
            return False
        known = block_id in self.asked or (block_id in self.before_gap and abs(since_ns - self.before_gap[block_id]) <= 5e8)
        self.asked[block_id] = since_ns
        if known:
            return False
        cap = dict(block_id=block_id, tag_ns=stamp_ns, since_ns=since_ns, at=now, frames=[], pngs={}, done=False, picks=None, objects=None, floor=None, named=[])
        self.items.append(cap)
        while len(self.items) > self.keep:
            self.items.popleft()
            self.dropped += 1
        for frame in frames:
            self._keep(cap, frame, pngs.get(frame[2]))
        return True

    def _keep(self, cap, frame, png):
        around = (2 * self.gap_s + self.slop_s) * 1e9, self.slop_s * 1e9
        if png is not None and cap['since_ns'] - around[0] <= frame[0] <= cap['since_ns'] + around[1]:
            cap['frames'].append(frame)
            cap['pngs'][frame[2]] = png

    def on_image(self, frame, png):
        for cap in self.items:
            if not cap['done']:
                self._keep(cap, frame, png)

    def update(self, now, newest_ns, objects, named, floor):
        """사진·물체 결과가 갖춰졌거나 wait_s가 지난 막힘을 확정한다. objects: request_id → 물체 목록, named: 2B 분류, floor: 카메라 값 또는 None."""
        while self.items and now - self.items[0]['at'] > self.max_age_s:
            self.items.popleft()
            self.dropped += 1
        for cap in self.items:
            if cap['done']:
                continue
            near = sorted((f for f in cap['frames'] if abs(f[0] - cap['since_ns']) <= self.slop_s * 1e9), key=lambda f: abs(f[0] - cap['since_ns']))
            # since보다 새 사진까지 왔으면 가장 가까운 장이 정해진다. 그 장의 물체 결과가 오면 바로 확정
            settled = bool(near) and newest_ns >= cap['since_ns'] and near[0][2] in objects
            if not settled and now - cap['at'] < self.wait_s:
                continue
            last = next((f for f in near if f[2] in objects), near[0] if near else None)
            earlier = earlier_frames(cap['frames'], last, self.gap_s, self.slop_s) if last else None
            picks = earlier + [last] if earlier else None
            cap.update(done=True, picks=picks, objects=objects.get(last[2]) if picks else None, floor=floor, named=list(named))
            cap['pngs'] = {f[2]: cap['pngs'][f[2]] for f in picks} if picks else {}
            cap['frames'] = []

    def turn(self):
        """이번 차례에 물을 막힘(없거나 바로 앞이 막힘 질문이면 None). done이 아니면 확정될 때까지 질문을 잠깐 미룬다."""
        return self.items[0] if self.items and not self.served else None

    def asked_question(self, cap=None):
        """질문을 보냈다(cap: 막힘 질문이면 그 막힘)."""
        self.served = cap is not None
        if cap is not None:
            self.items.remove(cap)


def model_worker(args, config):
    """모델을 한 번만 올리고, 표준 입력으로 받은 질문 묶음마다 답 한 줄을 낸다."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    wire = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    model = None
    def send(value):
        wire.write(json.dumps(value, ensure_ascii=False) + '\n')
        wire.flush()
    with (args.output_dir / 'model.log').open('a', buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            import cv2
            import numpy as np
            from experimental.server import LLM, SamplingParams
            from src import situation
            started = time.monotonic()
            model = LLM(model=str((ROOT/config.get('situation_checkpoint', DEFAULT_CHECKPOINT)).resolve()),
                        cache_dir=str((ROOT/config['engine_cache']).resolve()),
                        engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                        max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
            send({'kind': 'ready', 'load_seconds': time.monotonic()-started,
                  'checkpoint': config.get('situation_checkpoint', DEFAULT_CHECKPOINT)})
            for line in sys.stdin:
                packet = json.loads(line)
                started = time.monotonic()
                result = {'kind': 'result', 'success': False, 'request_id': packet['request_id']}
                try:
                    raws = [base64.b64decode(p, validate=True) for p in packet['pngs']]
                    width, height = png_dimensions(raws[-1])
                    last = cv2.imdecode(np.frombuffer(raws[-1], dtype=np.uint8), cv2.IMREAD_COLOR)
                    if last is None or last.shape != (height, width, 3):
                        raise ValueError('PNG 디코딩 실패')
                    hint = bool(config.get('situation_category_hint', False))
                    stop_fact = packet.get('block_prompt') == 'stop_fact'
                    cause_how = None
                    if stop_fact:  # 막힘 질문 새 판: IPC가 알려 준 막은 물체·정지 거리로 로봇을 세운 물체를 상자 1로(12/23 2차). 못 찾으면 pick과 같음
                        target, marked, cause_how = situation.pick_cause(packet.get('objects') or [], packet.get('block_fact'))
                        if target is None:
                            target = marked[0] if marked else None
                    else:
                        target, marked = situation.pick(packet.get('objects') or [])
                    if marked:
                        ok, encoded = cv2.imencode('.png', situation.draw_marks(last, marked), [cv2.IMWRITE_PNG_COMPRESSION, 1])
                        if not ok:
                            raise RuntimeError('번호 상자 PNG 인코딩 실패')
                        raws[-1] = encoded.tobytes()
                    camera_k = packet.get('camera_k')
                    status_key = config.get('situation_status', 'amr_strict4')
                    if stop_fact:  # 막힘 질문 새 판(12/23): 정지 사실 + 무엇을 하나·비킬까·할 일, 이름으로
                        prompt = situation.build_block_prompt(packet['gap_s'], marked, packet.get('block_fact'), packet['stamps_ns'][-1],
                                                              camera_k, packet.get('k_scale', 1.), status_key, hint, confirmed=cause_how is not None)
                    else:
                        prompt = situation.build_prompt(packet['gap_s'], marked, camera_k, packet.get('k_scale', 1.), status_key, hint)
                    content = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(r).decode()}}
                               for r in raws]
                    content.append({'type': 'text', 'text': prompt})
                    prepared = time.monotonic()
                    reply = model.chat([{'role': 'user', 'content': content}],
                                       SamplingParams(max_tokens=170, temperature=0, top_k=-1, seed=1, reuse_context=False))
                    answer, state = situation.parse(reply.text)
                    result.update(success=state == 'ok', parse_status=state, answer=answer, raw=reply.text,
                                  status=(answer or {}).get('status') if state == 'ok' else None,
                                  prompt_variant='hints' if marked else 'photo', size_hint=bool(marked and camera_k),
                                  block_prompt=packet.get('block_prompt'), cause_how=cause_how,
                                  target=None if target is None else {'class_id': target.get('class_id'), 'kind': situation.kind(target, hint),
                                                                     'category': target.get('category'),
                                                                     'distance_m': round(target['position'][2], 2), 'bbox': target['bbox']},
                                  marked=[{'n': n, 'class_id': o.get('class_id'), 'category': o.get('category'), 'bbox': o['bbox']}
                                          for n, o in enumerate(marked, 1)],
                                  dropped_structure=sum(o.get('category') == 'structure' for o in packet.get('objects') or []),
                                  prompt=prompt, finish_reason=reply.finish_reason, generated_tokens=len(reply.token_ids),
                                  prompt_tokens=reply.prompt_tokens, inference_ms=(time.monotonic()-prepared)*1000)
                    if state != 'ok':
                        result['error'] = '답 해석 실패: ' + state
                    elif answer['status'] == 'abnormal':
                        # 이벤트에 모델이 본 끝 장(번호 상자 포함)을 그대로 붙인다.
                        result['image_png'] = base64.b64encode(raws[-1]).decode()
                except Exception as error:
                    traceback.print_exc()
                    result['error'] = f'{type(error).__name__}: {error}'
                result['pipeline_ms'] = (time.monotonic()-started)*1000
                send(result)
        except Exception as error:
            traceback.print_exc()
            send({'kind': 'fatal', 'error': f'{type(error).__name__}: {error}'})
            return 1
        finally:
            if model is not None:
                model.close()
            wire.close()
    return 0


def serve(args, settings):
    import math
    import rclpy
    from src import situation
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String
    from vision_msgs.msg import Detection2DArray
    config = settings['jetson']
    prefix = settings['network']['topic_prefix'].rstrip('/')
    interval = float(args.interval or config.get('situation_interval_s', 3.0))
    # tick: interval초 차례마다 묻고 바쁘면 그 차례를 건너뜀(실제 약 6초). continuous: 앞 질문이 끝나면 바로 다음(11/13 시험, 처리 시간만큼).
    schedule = args.schedule or config.get('situation_schedule', 'tick')
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node('jetson_situation_vlm')
    result_pub = node.create_publisher(String, prefix+'/situation', 10)
    status_pub = node.create_publisher(String, prefix+'/situation_status', 1)
    worker_id = uuid.uuid4().hex
    frames = deque()            # (stamp_ns, received_at, request_id), 시각 순
    pngs = {}                   # request_id -> base64 PNG
    objects = OrderedDict()     # request_id -> 물체 목록
    named = deque()             # (stamp_ns, 2B가 분류한 물체 목록), <prefix>/result
    blocks = BlockQuestions()   # amr 막힘: 막힌 순간 사진을 잡아 둔 질문
    block_prompt = args.block_prompt or config.get('situation_block_prompt', 'scene')
    contexts = OrderedDict()    # 막힘 번호 → IPC 정지 사실(<prefix>/block_context, stop_fact일 때만 받음)
    retry_at = 0.               # 당긴 질문의 사진이 모자라 다시 시도할 시각
    floor = {'info': None, 'at': 0.}
    counts = dict(received=0, asked=0, answered=0, failures=0, skipped_busy=0, skipped_frames=0, abnormal=0, invalid=0, block_pulls=0, block_moment=0,
                  block_dropped=0)
    source_orders = {}
    stopped = threading.Event()
    messages = queue.Queue()
    worker = None
    ready = False
    active = None
    active_at = next_at = 0.
    error = None
    exit_code = 0
    started = time.monotonic()
    session = {'role': 'jetson_situation', 'worker_id': worker_id, 'interval_s': interval, 'schedule': schedule, 'block_prompt': block_prompt, 'settings': settings,
               'started': datetime.now().isoformat(), 'policy': 'one question in flight; skip a tick when busy'}
    def save_session():
        (args.output_dir/'session.json').write_text(json.dumps(session, ensure_ascii=False, indent=2))
    def on_image(msg):
        try:
            if msg.format != 'bgr8; png compressed bgr8' or len(msg.data) > MAX_PNG:
                raise ValueError('지원하지 않는 이미지 형식/크기')
            raw = bytes(msg.data)
            png_dimensions(raw)
            source = msg.header.frame_id
            stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
            if not source or len(source) > 128 or stamp <= 0 or stamp <= source_orders.get(source, 0):
                return
            source_orders[source] = stamp
            key = f'{source}:{stamp}'
            now = time.monotonic()
            frames.append((stamp, now, key))
            pngs[key] = base64.b64encode(raw).decode()
            blocks.on_image(frames[-1], pngs[key])
            counts['received'] += 1
            while frames and (now - frames[0][1] > 4 or frames[0][0] < stamp - 4e9):
                pngs.pop(frames.popleft()[2], None)
        except (ValueError, struct.error):
            counts['invalid'] += 1
    def on_objects(msg):
        stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
        items = []
        for d in msg.detections:
            if not d.results:
                continue
            r, p = d.results[0], d.results[0].pose.pose.position
            items.append(dict(id=d.id, class_id=r.hypothesis.class_id, score=float(r.hypothesis.score),
                              bbox=[d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x, d.bbox.size_y],
                              position=[p.x, p.y, p.z] if all(math.isfinite(v) for v in (p.x, p.y, p.z)) else None))
        objects[f'{msg.header.frame_id}:{stamp}'] = items
        while len(objects) > 64:
            objects.popitem(last=False)
    def on_floor(msg):
        try:
            info = json.loads(msg.data)
        except ValueError:
            return
        if isinstance(info, dict) and info.get('camera_k') and info.get('image_width'):
            floor.update(info=info, at=time.monotonic())
    def on_result(msg):
        # 2B 결과의 이름 없는 물체 분류(amr_queries.named). 4B 물체에 붙여 후보 힌트·구조물 빼기에 쓴다.
        try:
            item = json.loads(msg.data)
            stamp, found = int(item['stamp_ns']), (item.get('amr_queries') or {}).get('named') or []
        except (ValueError, KeyError, TypeError):
            return
        if found:
            named.append((stamp, [n for n in found if isinstance(n, dict) and n.get('bbox') and n.get('category')]))
        while named and named[0][0] < stamp - 10e9:
            named.popleft()
    # amr 막힘 판정(11/13 A안): IPC가 /amr/vision/path_block을 <prefix>/path_block으로 중계한다. BLOCKED가 된 새 구간에서
    # 그 순간(stamp - held_s, 카메라 시계라 사진 stamp와 같은 시계)의 사진을 잡아 두고 질문을 당긴다(11/23).
    def on_path_block(msg):
        stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
        blocks.on_block(int(msg.block_id), msg.state == msg.BLOCKED, stamp, float(msg.held_s), time.monotonic(), frames, pngs)
    try:
        from amr_vision_msgs.msg import PathBlock
        node.create_subscription(PathBlock, prefix+'/path_block', on_path_block, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
    except ImportError:
        print('PathBlock 메시지가 없습니다(amr_vision_msgs 새 버전 필요). amr 막힘에서 질문 당기기 없이 동작합니다.', flush=True)
    def on_block_context(msg):
        try:
            item = json.loads(msg.data)
            contexts[int(item['block_id'])] = item
        except (ValueError, KeyError, TypeError):
            counts['invalid'] += 1
            return
        while len(contexts) > 20:
            contexts.popitem(last=False)
    if block_prompt == 'stop_fact':
        node.create_subscription(String, prefix+'/block_context', on_block_context, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
    node.create_subscription(CompressedImage, prefix+'/image/compressed', on_image,
                             QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT))
    node.create_subscription(Detection2DArray, prefix+'/objects', on_objects, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
    node.create_subscription(String, prefix+'/floor_plane', on_floor,
                             QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    use_named = bool(config.get('situation_category_hint'))
    if use_named:
        node.create_subscription(String, prefix+'/result', on_result, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
    def read_worker():
        try:
            for line in worker.stdout:
                messages.put(json.loads(line))
        except Exception as exc:
            messages.put({'kind': 'fatal', 'error': f'추론 통신 오류: {exc}'})
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.set())
    try:
        interpreter = (ROOT/config['python']).absolute()
        if not interpreter.is_file():
            raise FileNotFoundError(f'VLM Python이 없습니다: {interpreter}')
        env = dict(os.environ)
        env['PYTHONPATH'] = str(ROOT/'.cache/video/python')
        env['HF_HOME'] = str(ROOT/'models/huggingface_speed14')
        env['CUDA_CACHE_PATH'] = str(ROOT/'.cache/cuda_speed14')
        worker = subprocess.Popen([str(interpreter), str(Path(__file__).resolve()), '--worker', '--config', str(args.config.resolve()),
                                   '--output-dir', str(args.output_dir)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1, env=env, cwd=ROOT)
        threading.Thread(target=read_worker, daemon=True).start()
        save_session()
        print(f'상황 판단 4B 준비 중 | {interval:.1f}초 간격 | {prefix}/situation | 로그 {args.output_dir}', flush=True)
        last_status = 0.
        with (args.output_dir/'situation.jsonl').open('w', buffering=1) as stream:
            while not stopped.is_set():
                now = time.monotonic()
                if args.duration and now-started >= args.duration:
                    break
                rclpy.spin_once(node, timeout_sec=.02)
                while not messages.empty():
                    item = messages.get_nowait()
                    if item['kind'] == 'fatal':
                        raise RuntimeError(item['error'])
                    if item['kind'] == 'ready':
                        ready = True
                        next_at = time.monotonic()
                        session.update(item)
                        save_session()
                        print(f"SITUATION_READY {item['load_seconds']:.1f}s", flush=True)
                    elif item['kind'] == 'result':
                        if active is None or item['request_id'] != active['request_id']:
                            raise RuntimeError('추론 응답 프레임 식별자가 일치하지 않습니다.')
                        done = time.monotonic()
                        item.update(schema_version=1, worker_id=worker_id, source_id=active['source_id'], block_id=active.get('block_id'),
                                    stamps_ns=active['stamps_ns'], gap_s=active['gap_s'], objects_status=active['objects_status'],
                                    photo_moment=active['photo_moment'], block_stamp_ns=active.get('block_stamp_ns'), block_fact=active.get('block_fact'),
                                    queue_ms=(active_at-active['received_at'])*1000, jetson_total_ms=(done-active['received_at'])*1000)
                        item.pop('kind')
                        result_pub.publish(String(data=json.dumps(item, ensure_ascii=False)))
                        stream.write(json.dumps({k: v for k, v in item.items() if k not in ('prompt', 'image_png')}, ensure_ascii=False)+'\n')
                        counts['answered'] += 1
                        counts['failures'] += not item['success']
                        counts['abnormal'] += item.get('status') == 'abnormal'
                        a = item.get('answer') or {}
                        print(f"SITUATION {item.get('status') or item.get('error')} | {a.get('situation')} | {item.get('inference_ms', 0):.0f} ms", flush=True)
                        active = None
                if worker.poll() is not None:
                    raise RuntimeError(f'추론 프로세스 종료: {worker.returncode}; model.log 확인')
                if not ready and now-started > config['load_timeout']:
                    raise TimeoutError('모델 로딩 시간 초과')
                if active and now-active_at > config['inference_timeout']:
                    raise TimeoutError('추론 응답 시간 초과')
                info = floor['info'] if floor['info'] is not None and now-floor['at'] <= 5 else None
                blocks.update(now, frames[-1][0] if frames else 0, objects, named, info)
                counts['block_dropped'] = blocks.dropped
                cap = blocks.turn()
                # 막힘 질문을 당기거나(continuous면 쉬는 즉시) 묻는다. 사진이 모자라면 0.2초 뒤 다시.
                pull = ready and active is None and now >= retry_at and (cap is not None or schedule == 'continuous')
                holding = active is None and cap is not None and not cap['done']  # 막힌 순간 사진을 잡는 중(길어야 wait_s): 차례를 잠깐 미룸
                if not holding and (pull or (ready and now >= next_at)):
                    next_at += interval
                    if next_at < now or pull:
                        next_at = now + interval
                    if active is not None:
                        counts['skipped_busy'] += 1
                    else:
                        moment = cap is not None and cap['picks'] is not None  # 막힌 순간 사진으로 묻는다(못 잡았으면 최신 사진)
                        picks = cap['picks'] if moment else choose_frames(list(frames), objects, now)
                        if picks is None:
                            counts['skipped_frames'] += 1
                            retry_at = now + .2  # 당긴 질문은 사진이 모일 때까지 0.2초마다 다시 시도
                        else:
                            key = picks[-1][2]
                            photos = cap['pngs'] if moment else pngs
                            found = cap['objects'] if moment else objects.get(key)
                            hints = list(named)
                            if moment:  # 잡아 둘 때의 값 + 그 뒤에 온 2B 분류(같은 사진 것은 막힘 확정 뒤에 올 수 있음)
                                info = cap['floor']
                                known = {n[0] for n in hints}
                                hints += [n for n in cap['named'] if n[0] not in known]
                            width = png_dimensions(base64.b64decode(photos[key]))[0]
                            active = dict(request_id=key, source_id=key.rsplit(':', 1)[0], pngs=[photos[p[2]] for p in picks],
                                          stamps_ns=[p[0] for p in picks], gap_s=round((picks[-1][0]-picks[0][0])/2e9, 1),
                                          received_at=picks[-1][1],
                                          objects=situation.attach_categories(found, hints, picks[-1][0])
                                          if use_named and found is not None else found,
                                          objects_status='ok' if found is not None else 'unavailable',
                                          camera_k=info['camera_k'] if info else None,
                                          k_scale=float(info['image_width'])/width if info else 1.,
                                          photo_moment='block' if moment else 'now')
                            if cap is not None:
                                active.update(block_id=cap['block_id'], block_stamp_ns=cap['tag_ns'])
                                if block_prompt == 'stop_fact':
                                    # 같은 막힘의 정지 사실만(IPC를 다시 켜면 번호가 1부터라 멈춘 시각이 2초 안인 것). 없으면 '멈췄다'만 넣는다.
                                    fact = contexts.get(cap['block_id'])
                                    ok = fact is not None and isinstance(fact.get('stop_ns'), int) and abs(fact['stop_ns'] - cap['since_ns']) <= 2e9
                                    active.update(block_prompt='stop_fact', block_fact=fact if ok else None)
                                counts['block_pulls'] += 1
                                counts['block_moment'] += moment
                            blocks.asked_question(cap)
                            active_at = time.monotonic()
                            worker.stdin.write(json.dumps(active)+'\n')
                            worker.stdin.flush()
                            counts['asked'] += 1
                if now-last_status >= 1:
                    last_status = now
                    status_pub.publish(String(data=json.dumps(dict(schema_version=1, worker_id=worker_id, interval_s=interval,
                        state='loading' if not ready else ('busy' if active else 'ready'), **counts))))
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        print(error, file=sys.stderr, flush=True)
        exit_code = 1
    finally:
        if rclpy.ok():
            status_pub.publish(String(data=json.dumps({'state': 'error' if error else 'stopped', 'worker_id': worker_id, 'error': error})))
        if worker is not None:
            try:
                worker.stdin.close()
                worker.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                worker.terminate()
                try:
                    worker.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
        session.update(ended=datetime.now().isoformat(), counts=counts, error=error,
                       worker_exit_code=worker.returncode if worker else None)
        save_session()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code


def situation_block_prompts():
    from src.situation import BLOCK_PROMPTS
    return BLOCK_PROMPTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/ipc_vlm.json')
    parser.add_argument('--topic-prefix', help='ROS 토픽 접두사 덮어쓰기')
    parser.add_argument('--interval', type=float, help='질문 간격(초). 기본: 설정 jetson.situation_interval_s 또는 3')
    parser.add_argument('--schedule', choices=('tick', 'continuous'), help='묻는 방식. 기본: 설정 jetson.situation_schedule 또는 tick')
    parser.add_argument('--block-prompt', choices=situation_block_prompts(), help='막힘 질문 글: scene(평소 질문과 같음) / stop_fact(정지 사실·이름). 기본: 설정 jetson.situation_block_prompt 또는 scene')
    parser.add_argument('--duration', type=float, default=0)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    if '--worker' in sys.argv:
        args = parser.parse_args()
    else:
        from rclpy.utilities import remove_ros_args
        args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    if args.duration < 0 or (args.interval is not None and args.interval < 1):
        parser.error('duration은 0 이상, interval은 1초 이상이어야 합니다.')
    if not args.worker:
        import fcntl
        lock_dir = ROOT/'.cache/ipc_vlm'
        lock_dir.mkdir(parents=True, exist_ok=True)
        instance_lock = (lock_dir/'situation.lock').open('a')
        try:
            fcntl.flock(instance_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('상황 판단 프로그램이 이미 실행 중입니다.', flush=True)
            return 73
    args.output_dir = (args.output_dir or ROOT/'results/ipc_vlm'/('situation_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    args.output_dir.mkdir(parents=True, exist_ok=args.worker)
    settings = json.loads(args.config.read_text())
    if settings['jetson'].get('situation_block_prompt', 'scene') not in situation_block_prompts():
        parser.error('jetson.situation_block_prompt는 ' + ' 또는 '.join(situation_block_prompts()) + '이어야 합니다.')
    if args.topic_prefix:
        settings['network']['topic_prefix'] = args.topic_prefix
    return model_worker(args, settings['jetson']) if args.worker else serve(args, settings)


if __name__ == '__main__':
    raise SystemExit(main())
