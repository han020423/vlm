#!/usr/bin/python3
"""큰 VLM(4B) 상황 판단 노드. 일정 간격(기본 3초)마다 최근 사진 3장으로 정상/이상을 묻는다.

jetson_vlm.py(2B)와 따로 도는 프로세스다. IPC가 보내는 사진(<prefix>/image/compressed)과
Jetson 물체 노드 결과(<prefix>/objects), 바닥 평면(<prefix>/floor_plane, 카메라 K)을 받아 쓰고,
결과를 <prefix>/situation(JSON)으로 낸다. 이전 질문이 안 끝났으면 그 차례는 건너뛴다.
깊이 막힘 노드(<prefix>/block)가 의심(suspect)을 내면 다음 질문을 바로 당기고, 그 답에 block_id를 붙인다(설명용).
프롬프트·대상 고르기는 src/situation.py. 5번 status 줄은 설정 jetson.situation_status(기본 amr = 사람·짐 위험 + AMR 이동 방해, general = 11/09 오전판). 시스템 Python은 ROS만, 자식 프로세스는 VLM 가상환경만 쓴다.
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


def choose_frames(frames, objects_ready, now, gap_s=GAP_S, slop_s=GAP_SLOP_S):
    """frames: 시각 순 [(stamp_ns, received_at, request_id)]. 끝 장은 물체 결과가 온 가장 새 사진(1초 이내),
    없으면 가장 새 사진. 앞 두 장은 끝 장보다 gap_s·2·gap_s 앞에 가장 가까운 사진. 모자라면 None."""
    if not frames or now - frames[-1][1] > 1:
        return None
    last = next((f for f in reversed(frames) if f[2] in objects_ready and now - f[1] <= 1), frames[-1])
    picks = []
    for back in (2, 1):
        want = last[0] - back * gap_s * 1e9
        best = min(frames, key=lambda f: abs(f[0] - want))
        if abs(best[0] - want) > slop_s * 1e9 or best[0] >= last[0] or (picks and best[0] <= picks[-1][0]):
            return None
        picks.append(best)
    return picks + [last]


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
                    target, marked = situation.pick(packet.get('objects') or [])
                    if marked:
                        ok, encoded = cv2.imencode('.png', situation.draw_marks(last, marked), [cv2.IMWRITE_PNG_COMPRESSION, 1])
                        if not ok:
                            raise RuntimeError('번호 상자 PNG 인코딩 실패')
                        raws[-1] = encoded.tobytes()
                    camera_k = packet.get('camera_k')
                    prompt = situation.build_prompt(packet['gap_s'], marked, camera_k, packet.get('k_scale', 1.), config.get('situation_status', 'amr'), hint)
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
    block = {'pending': None, 'asked': set()}  # 깊이 막힘: 다음 질문을 당길 block_id, 이미 당긴 block_id
    floor = {'info': None, 'at': 0.}
    counts = dict(received=0, asked=0, answered=0, failures=0, skipped_busy=0, skipped_frames=0, abnormal=0, invalid=0, block_pulls=0)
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
    session = {'role': 'jetson_situation', 'worker_id': worker_id, 'interval_s': interval, 'schedule': schedule, 'settings': settings,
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
    def on_block(msg):
        # 의심(또는 의심을 못 보고 바로 막힘)이 처음 오면 그 block_id로 다음 질문을 당긴다. 같은 막힘은 한 번만.
        try:
            item = json.loads(msg.data)
            bid, transition = item.get('block_id'), item.get('transition')
        except (ValueError, AttributeError):
            return
        if transition in ('suspect', 'blocked') and bid is not None and bid not in block['asked']:
            block['asked'].add(bid)
            block['pending'] = bid
    node.create_subscription(String, prefix+'/block', on_block, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
    # amr 막힘 판정(11/13 A안): IPC가 /amr/vision/path_block을 <prefix>/path_block으로 중계한다. BLOCKED가 된 새 구간에서 질문을 당긴다.
    amr_block = {'asked': set(), 'last': 0}
    def on_path_block(msg):
        bid = int(msg.block_id)
        if bid < amr_block['last']:
            amr_block['asked'].clear()  # amr을 다시 켜 번호가 처음부터 다시 시작함
        amr_block['last'] = bid
        if msg.state == msg.BLOCKED and bid and bid not in amr_block['asked']:
            amr_block['asked'].add(bid)
            block['pending'] = bid
    try:
        from amr_vision_msgs.msg import PathBlock
        node.create_subscription(PathBlock, prefix+'/path_block', on_path_block, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
    except ImportError:
        print('PathBlock 메시지가 없습니다(amr_vision_msgs 새 버전 필요). amr 막힘에서 질문 당기기 없이 동작합니다.', flush=True)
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
                pull = ready and active is None and block['pending'] is not None and now >= block.get('retry_at', 0.)
                if schedule == 'continuous' and ready and active is None and now >= block.get('retry_at', 0.):
                    pull = True  # 쉬는 즉시 다음 질문(사진이 모자라면 0.2초 뒤 다시)
                if pull or (ready and now >= next_at):
                    next_at += interval
                    if next_at < now or pull:
                        next_at = now + interval
                    if active is not None:
                        counts['skipped_busy'] += 1
                    else:
                        picks = choose_frames(list(frames), objects, now)
                        if picks is None:
                            counts['skipped_frames'] += 1
                            block['retry_at'] = now + .2  # 당긴 질문은 사진이 모일 때까지 0.2초마다 다시 시도
                        else:
                            key = picks[-1][2]
                            info = floor['info'] if floor['info'] is not None and now-floor['at'] <= 5 else None
                            width = png_dimensions(base64.b64decode(pngs[key]))[0]
                            active = dict(request_id=key, source_id=key.rsplit(':', 1)[0], pngs=[pngs[p[2]] for p in picks],
                                          stamps_ns=[p[0] for p in picks], gap_s=round((picks[-1][0]-picks[0][0])/2e9, 1),
                                          received_at=picks[-1][1],
                                          objects=situation.attach_categories(objects.get(key), list(named), picks[-1][0])
                                          if use_named and key in objects else objects.get(key),
                                          objects_status='ok' if key in objects else 'unavailable',
                                          camera_k=info['camera_k'] if info else None,
                                          k_scale=float(info['image_width'])/width if info else 1.)
                            if block['pending'] is not None:
                                active['block_id'], block['pending'] = block['pending'], None
                                counts['block_pulls'] += 1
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/ipc_vlm.json')
    parser.add_argument('--topic-prefix', help='ROS 토픽 접두사 덮어쓰기')
    parser.add_argument('--interval', type=float, help='질문 간격(초). 기본: 설정 jetson.situation_interval_s 또는 3')
    parser.add_argument('--schedule', choices=('tick', 'continuous'), help='묻는 방식. 기본: 설정 jetson.situation_schedule 또는 tick')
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
    if args.topic_prefix:
        settings['network']['topic_prefix'] = args.topic_prefix
    return model_worker(args, settings['jetson']) if args.worker else serve(args, settings)


if __name__ == '__main__':
    raise SystemExit(main())
