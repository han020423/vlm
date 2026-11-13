#!/usr/bin/python3
"""ROS 이미지 수신과 기존 VLM 추론을 한 실행 명령으로 운영한다.

시스템 Python은 ROS만, 자식 프로세스는 기존 VLM 가상환경만 사용한다.
프롬프트·추론 코드는 기존 src를 재사용하며 입력 대기는 최신 한 장으로 제한한다.
"""
import argparse
import base64
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
import traceback
import uuid

ROOT = Path(os.environ.get('VLM_PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT))
MODE = 'path512_v2'
# states: 기존 세 상태, sentence: 영상 실행기의 문장 설명, append_summary: 세 상태 뒤 summary 추가
OUTPUT_MODES = ('states', 'sentence', 'append_summary')
# off: 기존과 같음, text: /vlm_live/detections를 짧은 영어 문장으로 지정 질의 앞에 넣음
OBJECT_CONTEXT_MODES = ('off', 'text')
# path512_v2: 기존 세 상태 질의, vlm_amr_v1: 경로(A1)·바닥 위험(C1)·가장 가까운 사람 위치(B2),
# vlm_amr_v2: 경로(A1)·경로 안 사람(P, amr 바닥 평면으로 통로를 칠한 사진) (src/vlm_amr_queries.py)
QUERY_SETS = ('path512_v2', 'vlm_amr_v1', 'vlm_amr_v2', 'vlm_path')
MAX_PNG = 2 * 1024 * 1024


class DetectionMatcher:
    """영상과 같은 request_id(source:stamp)의 박스 목록을 짝짓는다.

    박스는 영상보다 먼저 또는 늦게 도착할 수 있다. 영상 도착 후 wait_s까지 기다리고,
    그때까지 없으면 unavailable로 넘긴다(상태 판단은 물체 정보 없이 계속).
    """
    def __init__(self, wait_s=0.15, keep=64):
        self.wait_s, self.keep = wait_s, keep
        self.items = {}

    def add(self, request_id, objects):
        self.items[request_id] = objects
        while len(self.items) > self.keep:
            self.items.pop(next(iter(self.items)))

    def take(self, request_id, image_received_at, now):
        """(status, objects). status: ok / wait / unavailable."""
        if request_id in self.items:
            return 'ok', self.items.pop(request_id)
        if now - image_received_at < self.wait_s:
            return 'wait', None
        return 'unavailable', []


def png_dimensions(raw):
    """디코더가 메모리를 할당하기 전에 고정 입력 크기를 검사한다."""
    if len(raw) < 33 or raw[:8] != b'\x89PNG\r\n\x1a\n' or raw[12:16] != b'IHDR':
        raise ValueError('PNG 입력이 아닙니다.')
    width, height = struct.unpack('>II', raw[16:24])
    if min(width, height) < 1 or max(width, height) > 512:
        raise ValueError('입력 영상의 최대 변은 512px여야 합니다.')
    return width, height


def model_worker(args, config):
    """네이티브 SDK 출력과 JSON 통신을 분리하고 모델을 한 번만 로드한다."""
    signal.signal(signal.SIGINT,signal.SIG_IGN)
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
            from src.fast_queries import prepare_queries, infer_queries, query_settings, query_policy
            from src.semantic import parse_keyed_response
            from src import object_context
            from src import vlm_amr_queries
            # category_once: 추적 번호별 2B 분류 기억(번호당 처음 category_asks번만 묻는다). 작업자 하나에 하나.
            memory = vlm_amr_queries.CategoryMemory(args.category_asks, agree=args.category_agree) if args.category_once == 'on' else None
            # 프롬프트와 summary 검증은 영상 실행기에서 실측한 코드를 그대로 사용한다.
            from scripts.run_video_vlm import SENTENCE_PROMPT, generate_appended_summary
            saved = json.loads((ROOT/'data/scene_analysis_20261016/saved_best_path512_v2/config.json').read_text())
            if json.loads(json.dumps(query_settings(MODE))) != saved['queries'] or query_policy(MODE) != saved['policy']:
                raise RuntimeError('저장된 path512_v2 프롬프트/정책과 현재 코드가 다릅니다.')
            started = time.monotonic()
            model = LLM(model=str((ROOT/config['checkpoint']).resolve()),
                        cache_dir=str((ROOT/config['engine_cache']).resolve()),
                        engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                        max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
            if args.output_mode != 'sentence':
                prepare_queries(model, MODE)
            send({'kind': 'ready', 'load_seconds': time.monotonic()-started, 'output_mode': args.output_mode,
                  'object_context': args.object_context, 'object_context_queries': args.object_context_queries,
                  'query_set': args.query_set,
                  'path_mode': MODE, 'queries': saved['queries'], 'policy': saved['policy'],
                  'sentence_prompt': SENTENCE_PROMPT if args.output_mode == 'sentence' else None,
                  **({'v1_prompts': {'C1': vlm_amr_queries.C1, 'B2': vlm_amr_queries.B2}}
                     if args.query_set == 'vlm_amr_v1' else {}),
                  **({'v2_prompts': {'P': vlm_amr_queries.PERSON_PATH}}
                     if args.query_set == 'vlm_amr_v2' else {})})
            for line in sys.stdin:
                packet = json.loads(line)
                started = time.monotonic()
                result = {'kind': 'result', 'success': False, 'request_id': packet['request_id']}
                try:
                    raw = base64.b64decode(packet['png'], validate=True)
                    width, height = png_dimensions(raw)
                    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is None or frame.shape != (height, width, 3):
                        raise ValueError('PNG 디코딩 실패')
                    # IPC가 기존 opencv_area 방식으로 512px 축소한 무손실 PNG다.
                    # 재인코딩 없이 같은 RGB 픽셀을 기존 세 항목 질의에 공통 입력한다.
                    uri = 'data:image/png;base64,' + packet['png']
                    prepared = time.monotonic()
                    result.update(input_sha256=hashlib.sha256(raw).hexdigest(), input_size=[width,height],
                                  preprocess_ms=(prepared-started)*1000)
                    if args.output_mode == 'sentence':
                        reply = model.chat([{'role': 'user', 'content': [
                            {'type': 'image_url', 'image_url': {'url': uri}},
                            {'type': 'text', 'text': SENTENCE_PROMPT}]}],
                            SamplingParams(max_tokens=128, temperature=0, top_k=-1, seed=1,
                                           reuse_context=False, guided_decoding=None))
                        result.update(response=reply.text, finish_reason=reply.finish_reason,
                                      generated_tokens=len(reply.token_ids), prompt_tokens=reply.prompt_tokens,
                                      inference_ms=(time.monotonic()-prepared)*1000)
                        if reply.finish_reason != 'stop':
                            raise ValueError('완료되지 않은 모델 응답: ' + str(reply.finish_reason))
                        # 자유 문장을 상태값으로 추측 변환하지 않고 모델 원문을 보존한다.
                        if not reply.text.strip():
                            raise ValueError('빈 문장 응답')
                        result.update(success=True, description=reply.text)
                    elif args.query_set == 'vlm_amr_v1':
                        # A1·C1은 매 프레임, B2는 amr 결과에 사람이 있을 때 가장 가까운 1명만.
                        entry, calls = vlm_amr_queries.infer_v1(
                            model, SamplingParams, uri, packet.get('objects', []),
                            packet.get('object_context_status', 'unavailable'), width)
                        result.update(success=True, schema_version=3, query_set=args.query_set,
                                      states={'path': entry['path']}, response=vlm_amr_queries.response_text(entry),
                                      amr_queries=entry, raw_calls=calls,
                                      inference_ms=(time.monotonic()-prepared)*1000)
                    elif args.query_set == 'vlm_path':
                        # 경로 + 이름 없는 물체 이름. --detections-source objects가 아니면 경로만 묻는다.
                        entry, calls = vlm_amr_queries.infer_path(model, SamplingParams, uri, frame, packet.get('objects'),
                                                                  packet.get('object_context_status', 'off'), packet.get('floor'),
                                                                  ask_path=args.path_question == 'on', memory=memory,
                                                                  stamp_ns=int(packet.get('stamp_ns') or 0))
                        result.update(success=True, schema_version=3, query_set=args.query_set,
                                      states={'path': entry['path']}, response=vlm_amr_queries.response_text(entry),
                                      amr_queries=entry, raw_calls=calls,
                                      inference_ms=(time.monotonic()-prepared)*1000)
                    elif args.query_set == 'vlm_amr_v2':
                        # A1은 원본, P는 amr 바닥 평면으로 통로를 칠한 사진. 바닥 정보가 없으면 P를 묻지 않는다.
                        entry, calls = vlm_amr_queries.infer_v2(model, SamplingParams, uri, frame, packet.get('floor'))
                        result.update(success=True, schema_version=3, query_set=args.query_set,
                                      states={'path': entry['path']}, response=vlm_amr_queries.response_text(entry),
                                      amr_queries=entry, raw_calls=calls,
                                      inference_ms=(time.monotonic()-prepared)*1000)
                    else:
                        context = None
                        if args.object_context == 'text':
                            status = packet.get('object_context_status', 'unavailable')
                            text = object_context.context_block(packet.get('objects', []), packet.get('registry', {}),
                                                                width, status)
                            context = {field: text for field in args.object_context_queries} if text else None
                            result.update(schema_version=2, object_context=object_context.result_entry(
                                'text', status, args.object_context_queries, text, packet.get('objects', []),
                                packet.get('gallery_version')))
                        states, calls = infer_queries(model, SamplingParams, uri, MODE, prompt_context=context)
                        inferred = time.monotonic()
                        response = ';'.join(k+'='+states[f] for k, f in
                                            (('p','people'), ('e','equipment'), ('r','path')))
                        states = parse_keyed_response(response, True, omit_visibility=True)
                        result.update(success=True, states=states, response=response, raw_calls=calls,
                                      inference_ms=(inferred-prepared)*1000)
                        if args.output_mode == 'append_summary':
                            # summary 실패는 전체 success만 내리고 앞서 완료한 상태는 그대로 둔다.
                            result.update(state_success=True, state_inference_ms=result['inference_ms'])
                            result.update(generate_appended_summary(model, SamplingParams, uri, dict(states)))
                            result['inference_ms'] = result['state_inference_ms'] + result['summary_inference_ms']
                            result['success'] = result['summary_success']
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
    """ROS 콜백은 최신 이미지만 교체하고, 한 번에 한 장만 추론기로 전달한다."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String
    config = settings['jetson']
    prefix = settings['network']['topic_prefix'].rstrip('/')
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node('jetson_path512_vlm')
    image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    result_pub = node.create_publisher(String, prefix+'/result', 10)
    status_pub = node.create_publisher(String, prefix+'/status', 1)
    worker_id = uuid.uuid4().hex
    received = replaced = processed = failures = invalid = 0
    latest = active = None
    active_at = 0.
    ready = False
    error = None
    stopped = threading.Event()
    messages = queue.Queue(maxsize=4)
    worker = None
    started = time.monotonic()
    last_status = 0.
    exit_code = 0
    source_orders = {}
    session = {'role': 'jetson', 'worker_id': worker_id, 'path_mode': MODE, 'output_mode': args.output_mode,
               'object_context': args.object_context, 'object_context_queries': args.object_context_queries,
               'query_set': args.query_set, 'path_question': args.path_question, 'category_once': args.category_once,
               'category_asks': args.category_asks, 'category_agree': args.category_agree or args.category_asks,
               'detections_source': args.detections_source,
               'settings': settings, 'started': datetime.now().isoformat(),
               'policy': 'one inference in flight; latest pending image only'}
    # detections_source objects: Jetson 물체 노드 결과(/vlm_live/objects)는 영상을 처리한 뒤(약 0.2초) 오므로 더 기다린다.
    from_objects = args.detections_source == 'objects'
    matcher = DetectionMatcher(wait_s=config.get('objects_wait_s', .35) if from_objects else config.get('detections_wait_s', .15))
    # objects일 때는 최근 영상 몇 장을 들고, 물체 결과가 이미 도착한 영상 중 가장 새 것을 추론한다.
    # 최신 영상만 기다리면 기다리는 동안 새 영상이 와서 대기가 계속 다시 시작된다(11/02 시험: 결과 160→92건).
    from collections import deque
    recent = deque(maxlen=8)
    def pick_with_objects(latest, now):
        """(status, objects, packet). 결과가 온 가장 새 영상(1초 이내) → ok, 없으면 최신 영상 기준 wait/unavailable."""
        for packet in reversed(recent):
            if now - packet['received_at'] > 1:
                break
            if packet['request_id'] in matcher.items:
                while recent and recent[0]['stamp_ns'] <= packet['stamp_ns']:
                    recent.popleft()
                return 'ok', matcher.items.pop(packet['request_id']), packet
        status, objects = matcher.take(latest['request_id'], latest['received_at'], now)
        if status != 'wait':
            recent.clear()
        return status, objects, latest
    registry = {'objects': {}, 'gallery_version': None}
    context_counts = {'ok': 0, 'unavailable': 0}
    # 박스 문장(object_context text)과 v1 질의(B2 대상 선택)는 같은 /vlm_live/detections를 쓴다.
    use_detections = args.object_context == 'text' or args.query_set == 'vlm_amr_v1' or (args.query_set == 'vlm_path' and from_objects)
    # v2는 IPC가 중계하는 amr 바닥 평면(/vlm_live/floor_plane, JSON)의 최신 값을 쓴다. 오래되면 쓰지 않는다.
    floor = {'info': None, 'received_at': 0.}
    floor_stale_s = config.get('floor_plane_stale_s', 5.0)
    floor_counts = {'ok': 0, 'unavailable': 0}
    use_floor = args.query_set == 'vlm_amr_v2' or (args.query_set == 'vlm_path' and from_objects)
    if use_floor:
        from rclpy.qos import DurabilityPolicy as _Durability
        def on_floor(msg):
            try:
                info = json.loads(msg.data)
            except ValueError:
                return
            if isinstance(info, dict) and info.get('normal') is not None:
                floor.update(info=info, received_at=time.monotonic())
        node.create_subscription(String, prefix+'/floor_plane', on_floor,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                            durability=_Durability.TRANSIENT_LOCAL))
    if use_detections:
        import math
        from rclpy.qos import DurabilityPolicy
        from vision_msgs.msg import Detection2DArray
        def on_detections(msg):
            stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
            objects = []
            for d in msg.detections:
                if not d.results:
                    continue
                r, p = d.results[0], d.results[0].pose.pose.position
                position = [p.x, p.y, p.z] if all(math.isfinite(v) for v in (p.x, p.y, p.z)) else None
                objects.append(dict(id=d.id, class_id=r.hypothesis.class_id, score=float(r.hypothesis.score),
                                    bbox=[d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x, d.bbox.size_y],
                                    position=position))
            matcher.add(f'{msg.header.frame_id}:{stamp}', objects)
        def on_registry(msg):
            try:
                info = json.loads(msg.data)
                registry.update(gallery_version=info.get('gallery_version'),
                                objects={o['name']: dict(category=o.get('category'), description=o.get('description'))
                                         for o in info.get('objects', [])})
            except (ValueError, KeyError, TypeError):
                pass
        node.create_subscription(Detection2DArray, prefix+('/objects' if from_objects else '/detections'), on_detections,
                                 QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        # 등록 비교가 꺼져 있으면 이 토픽은 없다. 늦게 켜져도 마지막 목록을 받는다.
        # objects일 때는 Jetson 물체 노드가 내는 같은 형식의 등록 정보를 쓴다(amr 등록 비교를 꺼도 됨).
        registry_topic = (prefix+'/registry_info' if from_objects
                          else settings['network'].get('registry_info_topic', '/amr/vision/registry_info'))
        node.create_subscription(String, registry_topic, on_registry,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                            durability=DurabilityPolicy.TRANSIENT_LOCAL))
    def save_session():
        (args.output_dir/'session.json').write_text(json.dumps(session, ensure_ascii=False, indent=2))
    def on_image(msg):
        nonlocal latest, received, replaced, invalid
        try:
            if msg.format != 'bgr8; png compressed bgr8' or len(msg.data) > MAX_PNG:
                raise ValueError('지원하지 않는 이미지 형식/크기')
            raw = bytes(msg.data)
            png_dimensions(raw)
            source = msg.header.frame_id
            stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
            if not source or len(source) > 128 or stamp <= 0:
                raise ValueError('프레임 식별자가 잘못되었습니다.')
            if stamp <= source_orders.get(source, 0):
                return
            if len(source_orders) >= 16 and source not in source_orders:
                source_orders.pop(next(iter(source_orders)))
            source_orders[source] = stamp
            received += 1
            replaced += latest is not None
            latest = {'request_id': f'{source}:{stamp}', 'source_id': source, 'stamp_ns': stamp,
                      'png': base64.b64encode(raw).decode(), 'received_at': time.monotonic()}
            if from_objects:
                recent.append(latest)
        except (ValueError, struct.error):
            invalid += 1
    node.create_subscription(CompressedImage, prefix+'/image/compressed', on_image, image_qos)
    def read_worker():
        try:
            for line in worker.stdout:
                messages.put(json.loads(line))
        except Exception as exc:
            messages.put({'kind': 'fatal', 'error': f'추론 통신 오류: {exc}'})
    def stop_signal(*_):
        stopped.set()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop_signal)
    try:
        # venv의 python은 심볼릭 링크다. resolve()하면 시스템 Python으로 바뀐다.
        interpreter = (ROOT/config['python']).absolute()
        if not interpreter.is_file():
            raise FileNotFoundError(f'기존 VLM Python이 없습니다: {interpreter}')
        env = dict(os.environ)
        # ROS Python 경로는 자식의 NumPy/OpenCV/SDK에 섞이지 않게 한다.
        env['PYTHONPATH'] = str(ROOT/'.cache/video/python')
        env['HF_HOME'] = str(ROOT/'models/huggingface_speed14')
        env['CUDA_CACHE_PATH'] = str(ROOT/'.cache/cuda_speed14')
        worker = subprocess.Popen([str(interpreter), str(Path(__file__).resolve()), '--worker',
                                   '--config', str(args.config.resolve()), '--output-dir', str(args.output_dir),
                                   '--output-mode', args.output_mode, '--object-context', args.object_context,
                                   '--object-context-queries', ','.join(args.object_context_queries),
                                   '--query-set', args.query_set, '--path-question', args.path_question,
                                   '--category-once', args.category_once, '--category-asks', str(args.category_asks),
                                   '--category-agree', str(args.category_agree or args.category_asks)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1, env=env, cwd=ROOT)
        threading.Thread(target=read_worker, daemon=True).start()
        save_session()
        print(f'Jetson 모델 준비 중 | 출력 {args.output_mode} | 질의 {args.query_set} | {prefix} | 로그 {args.output_dir}', flush=True)
        with (args.output_dir/'responses.jsonl').open('w', buffering=1) as stream:
            while not stopped.is_set():
                now = time.monotonic()
                if args.duration and now-started >= args.duration:
                    break
                rclpy.spin_once(node, timeout_sec=.01)
                while not messages.empty():
                    item = messages.get_nowait()
                    if item['kind'] == 'fatal':
                        raise RuntimeError(item['error'])
                    if item['kind'] == 'ready':
                        ready = True
                        session.update(item)
                        save_session()
                        print(f"MODEL_READY {item['load_seconds']:.2f}s", flush=True)
                    elif item['kind'] == 'result':
                        if active is None or item['request_id'] != active['request_id']:
                            raise RuntimeError('추론 응답 프레임 식별자가 일치하지 않습니다.')
                        item.update(schema_version=item.get('schema_version', 1), worker_id=worker_id, path_mode=MODE,
                                    output_mode=args.output_mode, query_set=args.query_set,
                                    source_id=active['source_id'], stamp_ns=active['stamp_ns'],
                                    queue_ms=(active_at-active['received_at'])*1000,
                                    jetson_total_ms=(time.monotonic()-active['received_at'])*1000)
                        result_pub.publish(String(data=json.dumps(item, ensure_ascii=False)))
                        stream.write(json.dumps(item, ensure_ascii=False)+'\n')
                        processed += 1
                        failures += not item['success']
                        shown = ('request_id','success','response','inference_ms','error')
                        if args.output_mode == 'append_summary':
                            shown = ('request_id','success','response','summary_response','inference_ms','error')
                        print(json.dumps({k:item.get(k) for k in shown}), flush=True)
                        active = None
                if worker.poll() is not None:
                    raise RuntimeError(f'추론 프로세스 종료: {worker.returncode}; model.log 확인')
                if not ready and now-started > config['load_timeout']:
                    raise TimeoutError('모델 로딩 시간 초과')
                if active and now-active_at > config['inference_timeout']:
                    raise TimeoutError('추론 응답 시간 초과')
                if ready and active is None and latest is not None:
                    # 모델 로딩·연결 끊김 중 남은 과거 프레임을 새 판단으로 처리하지 않는다.
                    status, objects = ('off', None)
                    if use_detections and from_objects:
                        status, objects, latest = pick_with_objects(latest, time.monotonic())
                    elif use_detections:
                        status, objects = matcher.take(latest['request_id'], latest['received_at'], time.monotonic())
                    if time.monotonic()-latest['received_at'] > 1:
                        latest = None
                    elif status != 'wait':
                        if use_detections:
                            context_counts[status] += 1
                            latest.update(objects=objects, object_context_status=status,
                                          registry=registry['objects'], gallery_version=registry['gallery_version'])
                        if use_floor:
                            fresh = floor['info'] is not None and time.monotonic()-floor['received_at'] <= floor_stale_s
                            floor_counts['ok' if fresh else 'unavailable'] += 1
                            latest['floor'] = floor['info'] if fresh else None
                        active, latest = latest, None
                        active_at = time.monotonic()
                        worker.stdin.write(json.dumps(active)+'\n')
                        worker.stdin.flush()
                if now-last_status >= 1:
                    last_status = now
                    status_pub.publish(String(data=json.dumps(dict(schema_version=1, worker_id=worker_id,
                        state='loading' if not ready else ('busy' if active else 'ready'), path_mode=MODE,
                        output_mode=args.output_mode, object_context=args.object_context, query_set=args.query_set,
                        received=received, replaced=replaced, processed=processed, failures=failures, invalid=invalid,
                        **({'object_context_counts': dict(context_counts)} if use_detections else {}),
                        **({'floor_counts': dict(floor_counts)} if use_floor else {})))))
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        print(error, file=sys.stderr, flush=True)
        exit_code = 1
    finally:
        if rclpy.ok():
            status_pub.publish(String(data=json.dumps({'state': 'error' if error else 'stopped',
                'worker_id': worker_id, 'error': error, 'path_mode': MODE, 'output_mode': args.output_mode})))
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
        session.update(ended=datetime.now().isoformat(), received=received, replaced=replaced,
                       object_context_counts=context_counts if use_detections else None,
                       floor_counts=floor_counts if use_floor else None,
                       processed=processed, failures=failures, invalid=invalid, error=error,
                       worker_exit_code=worker.returncode if worker else None)
        save_session()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/ipc_vlm.json')
    parser.add_argument('--peer', help='실행 쉘에서 사용하는 상대 IP')
    parser.add_argument('--topic-prefix',help='ROS 토픽 접두사 덮어쓰기')
    parser.add_argument('--duration', type=float, default=0)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--output-mode', choices=OUTPUT_MODES, default='states',
                        help='states: 기존 세 상태, sentence: 영어 문장 설명, append_summary: 세 상태 + summary')
    parser.add_argument('--object-context', choices=OBJECT_CONTEXT_MODES, default='off',
                        help='off: 기존과 같음, text: /vlm_live/detections를 문장으로 질의 앞에 넣음')
    parser.add_argument('--object-context-queries', default='equipment',
                        help='text일 때 문장을 넣을 질의(쉼표 구분): people, equipment, path')
    parser.add_argument('--query-set', choices=QUERY_SETS, default='path512_v2',
                        help='path512_v2: 기존 세 상태, vlm_amr_v1: 경로·바닥 위험·가까운 사람 위치(amr 박스 필요), '
                             'vlm_amr_v2: 경로·경로 안 사람(amr 바닥 평면 필요), vlm_path: 경로 + 이름 없는 물체 카테고리(카테고리는 --detections-source objects일 때)')
    parser.add_argument('--path-question', choices=('on', 'off'), default='on',
                        help='vlm_path: 경로 질문(A1)을 묻는다(on) / 묻지 않고 물체 분류만(off, 막힘은 깊이 막힘 노드)')
    parser.add_argument('--category-once', choices=('on', 'off'), default='off',
                        help='vlm_path: 이름 없는 물체 분류를 IPC 추적 번호(o<n>)마다 처음 --category-asks번만 묻고 기억(on) / 매 프레임 묻기(off)')
    # 기본 3·2 = 두 번 같으면 끝, 다르면 3번째로 다수결(11/13 993프레임: 질문 −49%, 처음 답이 갈린 19개 중 사진 판단 맞음 7·틀림 2, 1번 방식 5·8).
    parser.add_argument('--category-asks', type=int, default=3, help='category_once on: 번호마다 최대로 묻는 횟수(다수결). 기본 3')
    parser.add_argument('--category-agree', type=int, default=2, help='category_once on: 같은 답이 이만큼 모이면 일찍 정함. 기본 2')
    parser.add_argument('--detections-source', choices=('detections', 'objects'), default='detections',
                        help='박스 정보: detections(IPC가 중계한 amr 박스) / objects(Jetson 물체 노드 결과·등록 이름)')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    # VLM 작업자는 rclpy를 import하지 않아 기존 가상환경을 유지한다.
    if '--worker' in sys.argv:
        args=parser.parse_args()
    else:
        from rclpy.utilities import remove_ros_args
        args=parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    if args.duration < 0:
        parser.error('duration은 0 이상이어야 합니다.')
    args.object_context_queries = [q for q in args.object_context_queries.split(',') if q]
    if not args.object_context_queries or any(q not in ('people', 'equipment', 'path') for q in args.object_context_queries):
        parser.error('object_context_queries는 people, equipment, path 중에서 쉼표로 고릅니다.')
    if args.object_context == 'text' and args.output_mode == 'sentence':
        parser.error('object_context text는 states / append_summary에서만 씁니다.')
    if args.query_set != 'path512_v2' and (args.output_mode != 'states' or args.object_context != 'off'):
        parser.error(f'query_set {args.query_set}은 output_mode states, object_context off에서만 씁니다.')
    if args.path_question == 'off' and args.query_set != 'vlm_path':
        parser.error('path_question off는 query_set vlm_path에서만 씁니다.')
    if args.category_once == 'on' and (args.query_set != 'vlm_path' or args.category_asks < 1):
        parser.error('category_once on은 query_set vlm_path에서, category_asks는 1 이상으로 씁니다.')
    if not args.worker:
        import fcntl
        lock_dir=ROOT/'.cache/ipc_vlm'
        lock_dir.mkdir(parents=True,exist_ok=True)
        instance_lock=(lock_dir/'jetson.lock').open('a')
        try:
            fcntl.flock(instance_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('Jetson 프로그램이 이미 실행 중입니다.',flush=True)
            return 73
    args.output_dir = (args.output_dir or ROOT/'results/ipc_vlm'/('jetson_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    args.output_dir.mkdir(parents=True, exist_ok=args.worker)
    settings = json.loads(args.config.read_text())
    if args.topic_prefix:
        settings['network']['topic_prefix'] = args.topic_prefix
    return model_worker(args, settings['jetson']) if args.worker else serve(args, settings)


if __name__ == '__main__':
    raise SystemExit(main())
