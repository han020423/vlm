#!/usr/bin/python3
"""Jetson 물체 노드: IPC가 보낸 영상·깊이·amr 박스·바닥 평면·벽으로 물체를 나누고 등록 물체 이름을 붙인다.

입력(모두 ipc_vlm 중계, 같은 header source:stamp):
  <prefix>/image/compressed (PNG bgr8, 512), <prefix>/depth/compressed (16UC1 compressedDepth), <prefix>/camera_info,
  <prefix>/detections (amr YOLO·깊이 장애물, 512 좌표), <prefix>/floor_plane (JSON, 광학 좌표), <prefix>/walls (Detection3DArray)
  objects_source=ipc(깊이 물체 IPC 일원화, 2026-11-11)면 <prefix>/object_labels(sensor_msgs/Image 16UC1 160×120, 값 v = detections[v-1])도 받는다.
출력:
  <prefix>/objects (vision_msgs/Detection2DArray, 512 좌표): YOLO 항목 그대로 + 깊이 물체.
    depth(A2): Jetson이 깊이로 묶은 물체(d<n>). ipc: IPC 후보 번호 그대로(o<n>, 나눈 조각 o<n>-<k>).
    class_id: registered:<이름> / obstacle / (YOLO 이름). score: 등록 유사도 또는 1.0(YOLO는 원래 값). position: 가까운 점(m)
  <prefix>/object_hints (amr_vision_msgs/ObjectHintArray, ipc일 때): 등록 이름·나누기·합치기 판단. IPC amr 노드가 받는다.
  /diagnostics (diagnostic_msgs/DiagnosticArray, 1Hz)
VLM과 별도 프로세스다. 시스템 python3(ROS·TensorRT·OpenCV)로 실행한다. 처리는 최신 프레임만, rate_hz 이하.
"""
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(os.environ.get('VLM_PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, Detection3DArray, ObjectHypothesisWithPose

from src.objects import core, ipc_mode

AMR_CLASSES = ('obstacle',)
YOLO_NO_NAME = ('person',)  # 등록 이름으로 덮지 않는 YOLO 클래스(사람은 안전·사람 빼기 기준)


def jetson_load():
    """Jetson GPU 사용률(%)과 가장 높은 온도(tj, °C). 읽을 수 없으면 빈 값(PC 시험)."""
    out = {}
    for path in ('/sys/devices/platform/gpu.0/load', '/sys/devices/gpu.0/load'):
        try:
            out['gpu_pct'] = round(int(Path(path).read_text()) / 10)
            break
        except (OSError, ValueError):
            continue
    try:
        for zone in Path('/sys/class/thermal').glob('thermal_zone*'):
            if (zone / 'type').read_text().strip() == 'tj-thermal':
                out['temp_c'] = round(int((zone / 'temp').read_text()) / 1000)
                break
    except (OSError, ValueError):
        pass
    return out


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def walls_from_msg(msg, pad_m=0.0, thick_base_m=0.0, thick_per_m=0.0):
    """amr 벽 상자(size x 폭, y 높이, z 두께). 화소 깊이는 amr voxel보다 흔들려 얇은 상자(≈0.2m) 앞뒤로 벽 점이 남으므로
    폭·높이는 양쪽 pad_m씩 넓히고, 두께는 최소 thick_base_m + thick_per_m × 벽 중심 거리로 잡는다(11/10 노트북 기록: 벽 조각 0.95→0.31/프레임)."""
    out = []
    for d in msg.detections:
        b, q = d.bbox, d.bbox.center.orientation
        c = [b.center.position.x, b.center.position.y, b.center.position.z]
        thick = max(b.size.z, thick_base_m + thick_per_m * math.sqrt(sum(v * v for v in c)))
        out.append((c, core.quat_to_matrix(q.x, q.y, q.z, q.w), [b.size.x + 2 * pad_m, b.size.y + 2 * pad_m, thick]))
    return out


class ObjectsNode(Node):
    def __init__(self):
        super().__init__('jetson_objects')
        p = lambda name, default: self.declare_parameter(name, default).value
        self.prefix = p('topic_prefix', '/vlm_live').rstrip('/')
        self.rate_hz = float(p('rate_hz', 5.0))
        self.detections_wait_s = float(p('detections_wait_s', 0.15))
        self.cfg = {k: type(v)(p(k, v)) for k, v in core.DEFAULTS.items()}
        # box: amr 사람 박스 안 깊이를 통째로 지운 뒤 나눈다(11/04 시험: 사람 조각 0.44→0.04/프레임). shape: SAM 모양 칸만 뺀다(예전).
        self.person_remove = p('person_remove', 'shape')
        if self.person_remove not in ('shape', 'box'):
            raise ValueError('person_remove는 shape 또는 box여야 합니다.')
        # 벽 상자 여유: 폭·높이 양쪽 wall_pad_m, 두께 최소 wall_thick_base_m + wall_thick_per_m × 거리. 모두 0이면 amr 상자 그대로
        self.wall_margin = (float(p('wall_pad_m', 0.0)), float(p('wall_thick_base_m', 0.0)), float(p('wall_thick_per_m', 0.0)))
        # 깊이 물체를 어디서 만드나: depth = Jetson이 깊이로 묶음(A2), ipc = IPC 후보(object_labels)를 받아 나누기·합치기·이름만 판단
        self.objects_source = p('objects_source', 'depth')
        if self.objects_source not in ('depth', 'ipc'):
            raise ValueError('objects_source는 depth 또는 ipc여야 합니다.')
        # ipc 나누기: 후보 칸 중 이 비율 이상인 FastSAM 조각만 나눌 근거로 쓴다(11/11 비교: 0.15는 한 물체를 잘게 자르는 경우가 많음)
        self.cfg['ipc_split_min_frac'] = float(p('ipc_split_min_frac', 0.25))
        # 여러 프레임 이름 정하기(11/12): 추적 번호(ipc의 o<n>)별 최근 비교 점수로 이름을 붙이고 지운다(src/objects/names.py).
        # depth(A2)의 d<n>은 프레임마다 새 번호라 쓰지 않는다. 기본 설정(jetson_objects.yaml)에서 켬(11/13).
        # YOLO 물체(추적 번호 t<n>, 사람 제외)도 등록 비교해 이름이 정해지면 등록 이름을 우선한다(11/16, ipc 전용).
        self.cfg_yolo_names = bool(p('yolo_names', True)) and self.objects_source == 'ipc'
        self.votes = None
        if p('name_vote', False):
            if self.objects_source != 'ipc':
                raise ValueError('name_vote는 objects_source:=ipc(추적 번호)에서만 씁니다.')
            from src.objects.names import NameVote
            self.votes = NameVote(self.cfg['threshold'], float(p('name_clear', 0.56)), int(p('name_window', 3)), int(p('name_need', 2)),
                                  int(p('name_switch', 2)), float(p('name_margin', 0.03)), float(p('name_forget_s', 3.0)))
        # ipc 힌트 다시 보내기(11/13 amr 리뷰): amr은 나누기·합치기 2초, 이름 3초 안에 다시 받아야 유지한다(src/objects/ipc_mode.HintKeeper).
        self.keeper = None
        if self.objects_source == 'ipc':
            from src.objects.ipc_mode import HintKeeper
            # name_vote가 켜져 있으면 이름 유지는 NameVote(name_forget_s) 하나로 정한다: HintKeeper는 자기 기억(ipc_name_keep_s)을
            # 쓰지 않고 NameVote가 유지한 이름(held)만 다시 보낸다(11/13 세 세션 합의, 옛 이름이 10초+amr 3초 남던 것 막음).
            name_keep_s = 0.0 if self.votes is not None else float(p('ipc_name_keep_s', 10.0))
            self.keeper = HintKeeper(float(p('ipc_hint_forget_s', 2.0)), name_keep_s)
        # 비교한 물체마다 물체별 점수 전체를 JSONL로 남긴다(이름 정하기 전후 비교용). 빈 값이면 끔.
        scores_log = p('scores_log', '')
        self.scores_log = None
        if scores_log:
            Path(scores_log).expanduser().parent.mkdir(parents=True, exist_ok=True)
            self.scores_log = Path(scores_log).expanduser().open('a', buffering=1, encoding='utf-8')
        models = Path(p('models_dir', '') or ROOT / 'models/jetson_sam_dino_20261102')
        backend = p('backend', 'trt')
        self.sam, self.dino = core.load_models(models, backend)
        self.gallery, self.gallery_info = None, dict(objects=0, photos=0, source='')
        photos_json, photos_dir = p('gallery_photos', ''), p('gallery_dir', '')
        if photos_json:
            data = json.loads(Path(photos_json).read_text(encoding='utf-8'))
            photos = [dict(name=x['name'], box=x['box'], image=str(Path(photos_dir) / Path(x['source']).name) if photos_dir else x['source'])
                      for x in data['photos']]
            t = time.perf_counter()
            self.gallery = core.Gallery(photos, self.sam, self.dino, self.cfg['padding'])
            self.gallery_info = dict(objects=len(self.gallery.names), photos=len(photos), source=photos_json,
                                     build_s=round(time.perf_counter() - t, 2))
        self.get_logger().info(f'models={models} backend={backend} gallery={self.gallery_info}')
        rel = lambda depth: QoSProfile(depth=depth, reliability=ReliabilityPolicy.RELIABLE)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.lock = threading.Lock()
        self.depths, self.dets, self.walls, self.labels = {}, {}, {}, {}
        self.info, self.floor = None, None
        self.pending = None
        self.stats = dict(images=0, processed=0, replaced=0, no_depth=0, no_info=0, no_floor=0, no_detections=0, no_labels=0,
                          hints_split=0, hints_merge=0, hints_name=0, errors=0)
        self.times = []
        self.create_subscription(CompressedImage, self.prefix + '/depth/compressed', self.on_depth, rel(5))
        self.create_subscription(Detection2DArray, self.prefix + '/detections', self.on_dets, rel(10))
        self.create_subscription(Detection3DArray, self.prefix + '/walls', self.on_walls, rel(5))
        self.create_subscription(CameraInfo, self.prefix + '/camera_info', self.on_info, latched)
        self.create_subscription(String, self.prefix + '/floor_plane', self.on_floor, latched)
        self.create_subscription(CompressedImage, self.prefix + '/image/compressed', self.on_image,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.pub = self.create_publisher(Detection2DArray, self.prefix + '/objects', rel(5))
        self.hints_pub = None
        if self.objects_source == 'ipc':
            from amr_vision_msgs.msg import ObjectHintArray
            self.create_subscription(Image, self.prefix + '/object_labels', self.on_labels, rel(5))
            self.hints_pub = self.create_publisher(ObjectHintArray, self.prefix + '/object_hints', rel(5))
        self.diag = self.create_publisher(DiagnosticArray, '/diagnostics', 10)
        # IPC가 amr 갤러리 폴더를 묶어 보내는 사진(latched). 오면 처리 사이에 갤러리 특징을 새로 만들어 교체한다.
        self.pending_registry = None
        self.create_subscription(String, self.prefix + '/registry', self.on_registry, latched)
        # amr registry_info와 같은 형식. amr 등록 비교를 끈 뒤 VLM이 등록 물체 이름·설명을 여기서 읽는다.
        self.info_pub = self.create_publisher(String, self.prefix + '/registry_info', latched)
        self.create_timer(1.0, self.publish_diagnostics)
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()

    # ----- 수신 -----
    def keep(self, store, key, value, limit=20):
        with self.lock:
            store[key] = value
            while len(store) > limit:
                store.pop(next(iter(store)))

    def on_depth(self, msg):
        self.keep(self.depths, (msg.header.frame_id, stamp_ns(msg.header)), msg)

    def on_dets(self, msg):
        self.keep(self.dets, (msg.header.frame_id, stamp_ns(msg.header)), msg)

    def on_walls(self, msg):
        self.keep(self.walls, (msg.header.frame_id, stamp_ns(msg.header)), msg)

    def on_labels(self, msg):
        self.keep(self.labels, (msg.header.frame_id, stamp_ns(msg.header)), msg)

    def on_info(self, msg):
        with self.lock:
            self.info = msg

    def on_floor(self, msg):
        try:
            info = json.loads(msg.data)
        except ValueError:
            return
        if isinstance(info, dict) and info.get('normal') is not None and info.get('d') is not None:
            with self.lock:
                self.floor = info

    def on_image(self, msg):
        with self.lock:
            self.stats['images'] += 1
            self.stats['replaced'] += self.pending is not None
            self.pending = (msg, time.monotonic())

    def on_registry(self, msg):
        with self.lock:
            self.pending_registry = msg.data

    def load_registry(self, data):
        """갤러리 묶음 → 새 Gallery로 교체. 실패하면 기존 갤러리를 유지한다."""
        try:
            package = json.loads(data)
            if package.get('schema_version') != 1:
                raise ValueError(f"알 수 없는 갤러리 묶음 schema_version: {package.get('schema_version')}")
            if package['gallery_version'] == self.gallery_info.get('version'):
                return
            t = time.perf_counter()
            photos, objects = core.photos_from_package(package)
            gallery = core.Gallery(photos, self.sam, self.dino, self.cfg['padding'])
            self.gallery = gallery
            # 화면 "갤러리: N종 M장"은 등록 물체만 센다. 오답 등록(neg_*)은 negative_*로 따로.
            neg = [p for p in photos if p['name'].startswith(core.NEGATIVE_PREFIX)]
            self.gallery_info = dict(objects=sum(not n.startswith(core.NEGATIVE_PREFIX) for n in gallery.names), photos=len(photos) - len(neg),
                                     negative_objects=sum(n.startswith(core.NEGATIVE_PREFIX) for n in gallery.names), negative_photos=len(neg),
                                     source=package.get('source', ''), version=package['gallery_version'], build_s=round(time.perf_counter() - t, 2))
            self.info_pub.publish(String(data=json.dumps(dict(
                schema_version=1, gallery_version=package['gallery_version'],
                embedding_model='DINOv2-S14 fp16 SAM-mask patch mean (jetson_objects)',
                # 오답 등록 물체(neg_*)는 비교에만 쓰고 VLM에 알리지 않는다.
                objects=[o for o in objects if not o['name'].startswith(core.NEGATIVE_PREFIX)]), ensure_ascii=False)))
            self.get_logger().info(f'gallery loaded {self.gallery_info}')
        except Exception as exc:
            self.stats['errors'] += 1
            self.get_logger().error(f'갤러리 묶음 실패(기존 갤러리 유지): {type(exc).__name__}: {exc}')

    # ----- 처리 -----
    def take(self):
        """최신 영상과 같은 key의 깊이·박스·벽. 박스는 detections_wait_s까지 기다린다(IPC가 영상보다 먼저 보냄)."""
        with self.lock:
            if self.pending is None:
                return None
            msg, received = self.pending
            key = (msg.header.frame_id, stamp_ns(msg.header))
            if key not in self.dets and time.monotonic() - received < self.detections_wait_s:
                return None
            self.pending = None
            return (msg, self.depths.pop(key, None), self.dets.pop(key, None), self.walls.pop(key, None), self.info, self.floor,
                    self.labels.pop(key, None))

    def work(self):
        period = 1.0 / self.rate_hz if self.rate_hz > 0 else 0
        last = 0.0
        while not self.stop.is_set():
            # 갤러리 교체는 같은 엔진을 쓰므로 프레임 처리 사이에 이 스레드에서 한다(그동안 프레임은 최신으로 교체됨).
            with self.lock:
                registry, self.pending_registry = self.pending_registry, None
            if registry is not None:
                self.load_registry(registry)
            # 주기가 되기 전에는 꺼내지 않는다. 그 사이 새 영상이 오면 pending이 최신으로 바뀐다.
            wait = period - (time.monotonic() - last)
            if wait > 0:
                self.stop.wait(min(wait, 0.05))
                continue
            job = self.take()
            if job is None:
                self.stop.wait(0.005)
                continue
            last = time.monotonic()
            try:
                self.process(*job)
            except Exception as exc:
                self.stats['errors'] += 1
                self.get_logger().error(f'{type(exc).__name__}: {exc}')

    def process(self, image, depth_msg, det_msg, walls_msg, info, floor, labels_msg=None):
        for name, value in (('no_depth', depth_msg), ('no_info', info), ('no_floor', floor)):
            if value is None:
                self.stats[name] += 1
                return
        if self.objects_source == 'ipc':
            return self.process_ipc(image, depth_msg, det_msg, info, floor, labels_msg)
        self.stats['no_detections'] += det_msg is None
        t0 = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(bytes(image.data), np.uint8), cv2.IMREAD_COLOR)
        depth = core.decode_depth(depth_msg.format, bytes(depth_msg.data))
        bgr, depth, k, s = core.to_processing(bgr, depth, list(info.k))
        amr, people, passthrough = [], [], []
        for d in (det_msg.detections if det_msg is not None else []):
            if not d.results:
                continue
            cls = d.results[0].hypothesis.class_id
            cx, cy, w, h = d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x, d.bbox.size_y
            box = [(cx - w / 2) * s, (cy - h / 2) * s, (cx + w / 2) * s, (cy + h / 2) * s]
            if cls in AMR_CLASSES or cls.startswith('registered:'):
                pos = d.results[0].pose.pose.position
                amr.append(dict(id=d.id, box=box, position=[pos.x, pos.y, pos.z] if all(map(math.isfinite, (pos.x, pos.y, pos.z))) else None))
            else:
                passthrough.append(d)
                if cls == 'person':
                    people.append(box)
        if self.person_remove == 'box' and people:
            depth = depth.copy()
            for x1, y1, x2, y2 in people:
                depth[max(0, int(y1)):max(0, int(math.ceil(y2))), max(0, int(x1)):max(0, int(math.ceil(x2)))] = 0
        walls = walls_from_msg(walls_msg, *self.wall_margin) if walls_msg is not None else []
        t1 = time.perf_counter()
        objects, seg_t = core.segment(bgr, depth, k, floor, amr, people, walls, self.sam, self.cfg)
        reg_t = core.recognize(bgr, objects, self.dino, self.gallery, self.cfg)
        t2 = time.perf_counter()
        self.publish(image.header, objects, passthrough, s)
        t3 = time.perf_counter()
        self.stats['processed'] += 1
        self.times.append(dict(decode_ms=(t1 - t0) * 1e3, total_ms=(t3 - t0) * 1e3, objects=len(objects), **seg_t, **reg_t))
        self.times = self.times[-200:]

    def process_ipc(self, image, depth_msg, det_msg, info, floor, labels_msg):
        """IPC 후보(object_labels 칸 = 후보)로 나누기·합치기·등록 이름만 판단한다. 깊이로 다시 묶지 않는다."""
        if det_msg is None or labels_msg is None:
            self.stats['no_detections' if det_msg is None else 'no_labels'] += 1
            return
        t0 = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(bytes(image.data), np.uint8), cv2.IMREAD_COLOR)
        depth = core.decode_depth(depth_msg.format, bytes(depth_msg.data))
        bgr, depth, k, s = core.to_processing(bgr, depth, list(info.k))
        labels = ipc_mode.labels_from_msg(labels_msg.encoding, labels_msg.height, labels_msg.width, labels_msg.step, bytes(labels_msg.data))
        candidates, passthrough, yolo = [], [], []
        for index, d in enumerate(det_msg.detections):
            if not d.results:
                continue
            cls = d.results[0].hypothesis.class_id
            cx, cy, w, h = d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x, d.bbox.size_y
            pos = d.results[0].pose.pose.position
            item = dict(id=d.id, index=index, class_id=cls, box=[(cx - w / 2) * s, (cy - h / 2) * s, (cx + w / 2) * s, (cy + h / 2) * s],
                        position=[pos.x, pos.y, pos.z] if all(map(math.isfinite, (pos.x, pos.y, pos.z))) else None)
            # YOLO 항목(t<n>·f<n>)은 amr이 등록 이름을 달아 class_id가 registered:<이름>이어도 YOLO로 다룬다(results[1]이 원래 클래스).
            if cls in AMR_CLASSES or (cls.startswith('registered:') and d.id[:1] not in ('t', 'f')):
                candidates.append(item)
            else:
                passthrough.append(d)
                # YOLO 물체도 등록 비교(11/16 사용자 결정: 등록 이름이 YOLO 이름보다 우선, 기준값 같음). 사람·추적 전(f<n>)은 제외.
                # amr이 이름 힌트를 반영하면 다음 프레임부터 class_id가 registered:<이름>으로 오므로 원래 YOLO 클래스는 results[1]에서 찾는다.
                yolo_cls = d.results[1].hypothesis.class_id if cls.startswith('registered:') and len(d.results) > 1 else cls
                if self.cfg_yolo_names and yolo_cls not in YOLO_NO_NAME and d.id[:1] == 't' and d.id[1:].isdigit():
                    yolo.append(dict(item, class_id=yolo_cls))
        t1 = time.perf_counter()
        objects, hints, seg_t = ipc_mode.judge(bgr, depth, k, floor, candidates, labels, self.sam, self.cfg, extra=yolo)
        reg_t = core.recognize(bgr, objects, self.dino, self.gallery, self.cfg)
        self.decide_names(image.header, objects)
        t2 = time.perf_counter()
        self.publish(image.header, objects, passthrough, s)
        hints = self.keeper.keep(candidates, hints, stamp_ns(image.header) / 1e9)
        classes = {c['id']: c['class_id'] for c in candidates}
        classes.update({d.id: d.results[0].hypothesis.class_id for d in passthrough})
        self.publish_hints(image.header, objects, hints, classes)
        t3 = time.perf_counter()
        self.stats['processed'] += 1
        self.times.append(dict(decode_ms=(t1 - t0) * 1e3, total_ms=(t3 - t0) * 1e3, objects=len(objects),
                               segment_ms=seg_t['judge_ms'], sam_ms=seg_t['sam_ms'], **reg_t))
        self.times = self.times[-200:]

    def decide_names(self, header, objects):
        """name_vote면 프레임 하나의 판정 대신 추적 번호별 최근 점수로 이름을 정한다. scores_log면 비교 점수를 남긴다."""
        now = stamp_ns(header) / 1e9
        logged = []
        for o in objects:
            if 'scores' in o:
                raw = o['name']
                if self.votes is not None:
                    o['name'], o['score'] = self.votes.update(o['id'], o['scores'], now)
                    # 이번 점수는 기준 이상인데 아직 횟수가 모자라 이름을 못 정함 = 판단 보류. 이때는 CLEAR_NAME을 보내지 않아
                    # amr이 넘겨준 이름(11/16 이름 넘겨주기)이나 이전 이름을 지우지 않는다.
                    o['pending'] = o['name'] is None and raw is not None
                logged.append(dict(id=o['id'], scores=o['scores'], frame_name=raw, name=o['name'],
                                   distance_m=o.get('distance_m'), box=[float(v) for v in o['box']]))
            elif self.votes is not None:
                held = self.votes.held(o['id'], now)
                if held:
                    o['name'], o['score'], o['held'] = held[0], held[1], True
        if self.votes is not None:
            self.votes.forget(now)
        if self.scores_log is not None and logged:
            self.scores_log.write(json.dumps(dict(stamp_ns=stamp_ns(header), source=header.frame_id, vote=self.votes is not None,
                                                  objects=logged), ensure_ascii=False) + '\n')

    def publish_hints(self, header, objects, hints, classes):
        """나누기·합치기 + 등록 비교한 물체의 이름(기준값 미만인데 IPC가 이름을 달고 있으면 지움)."""
        from vision_msgs.msg import BoundingBox2D
        from amr_vision_msgs.msg import ObjectHint, ObjectHintArray
        out = ObjectHintArray()
        out.header = header
        for h in hints:
            item = ObjectHint(id=h['id'])
            if h['action'] == 'split':
                item.action = ObjectHint.SPLIT
                for x1, y1, x2, y2 in h['parts']:
                    b = BoundingBox2D()
                    b.center.position.x, b.center.position.y = (x1 + x2) / 2, (y1 + y2) / 2
                    b.size_x, b.size_y = float(x2 - x1), float(y2 - y1)
                    item.parts.append(b)
                self.stats['hints_split'] += 1
            else:
                item.action, item.merge_with = ObjectHint.MERGE, h['merge_with']
                self.stats['hints_merge'] += 1
            out.hints.append(item)
        # 이름: 이번에 비교한 결과 + 비교하지 않은 물체의 유지 이름(name_vote) 또는 최근 이름을 다시 보낸다(amr 이름 기한 3초).
        for action, oid, name, score in self.keeper.name_hints(objects, classes, stamp_ns(header) / 1e9):
            if action == 'name':
                out.hints.append(ObjectHint(action=ObjectHint.NAME, id=oid, name=name, score=score))
                self.stats['hints_name'] += 1
            else:
                out.hints.append(ObjectHint(action=ObjectHint.CLEAR_NAME, id=oid, score=score))
        self.hints_pub.publish(out)

    def publish(self, header, objects, passthrough, s):
        out = Detection2DArray()
        out.header = header
        named = {o['id']: o for o in objects if o.get('yolo') and o.get('name')}
        for d in passthrough:
            item = Detection2D()
            item.header, item.id, item.bbox, item.results = header, d.id, d.bbox, d.results
            o = named.get(d.id)
            # 등록 이름이 정해진 YOLO 물체: results[0] = registered:<이름>, 그 뒤에 원래 YOLO 가설(amr이 이미 이름을 달았으면 YOLO 가설만)
            if o is not None:
                r = ObjectHypothesisWithPose()
                r.hypothesis.class_id, r.hypothesis.score = f"registered:{o['name']}", float(o['score'])
                r.pose = d.results[0].pose
                originals = [x for x in d.results if not x.hypothesis.class_id.startswith('registered:')]
                item.results = [r] + originals
            out.detections.append(item)
        for o in objects:
            if o.get('yolo'):
                continue  # YOLO 물체는 위 passthrough로 나간다
            item = Detection2D()
            item.header, item.id = header, o['id']
            x1, y1, x2, y2 = (v / s for v in o['box'])
            item.bbox.center.position.x, item.bbox.center.position.y = (x1 + x2) / 2, (y1 + y2) / 2
            item.bbox.size_x, item.bbox.size_y = x2 - x1, y2 - y1
            r = ObjectHypothesisWithPose()
            name = o.get('name')
            r.hypothesis.class_id = f'registered:{name}' if name else 'obstacle'
            r.hypothesis.score = float(o['score']) if name else 1.0
            pos = o.get('position') or [math.nan] * 3
            r.pose.pose.position.x, r.pose.pose.position.y, r.pose.pose.position.z = (float(v) for v in pos)
            item.results.append(r)
            out.detections.append(item)
        self.pub.publish(out)

    def publish_diagnostics(self):
        recent = list(self.times)
        values = dict(self.stats, **{f'gallery_{k}': v for k, v in self.gallery_info.items()})
        values.update(jetson_load())
        for key in ('total_ms', 'sam_ms', 'segment_ms', 'registry_ms', 'decode_ms', 'objects'):
            vals = [t[key] for t in recent]
            if vals:
                values[f'{key}_mean'] = round(float(np.mean(vals)), 1)
                values[f'{key}_max'] = round(float(np.max(vals)), 1)
        status = DiagnosticStatus(name='jetson_objects', hardware_id='jetson',
                                  level=DiagnosticStatus.OK if not self.stats['errors'] else DiagnosticStatus.WARN,
                                  message=f"processed {self.stats['processed']}")
        status.values = [KeyValue(key=k, value=str(v)) for k, v in values.items()]
        msg = DiagnosticArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.status = [status]
        self.diag.publish(msg)


def main():
    rclpy.init()
    node = ObjectsNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.stop.set()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
