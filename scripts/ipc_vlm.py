#!/usr/bin/python3
"""Ubuntu IPC/WSL에서 Gemini RGB 수집·ROS 송수신·실시간 화면을 함께 실행한다."""
import argparse
import base64
from collections import OrderedDict, deque
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
import uuid

ROOT = Path(os.environ.get('VLM_PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT))  # src 모듈(화면 그리기·통로)
LABELS = {'present':'있음', 'not_observed':'관찰되지 않음', 'unknown':'판단 불가',
          'clear':'열린 통로', 'blocked_suspected':'차단 의심', 'unavailable':'평가 불가'}
MODE_NAMES = {'states':'path512_v2', 'sentence':'문장 출력', 'append_summary':'path512_v2 + summary'}
V1_NAME = 'vlm_amr_v1 (경로·바닥 위험·사람 위치)'
V2_NAME = 'vlm_amr_v2 (경로·경로 안 사람)'
PATH_NAME = 'vlm_path (경로·물체 카테고리)'
CATEGORY_LABELS = {'person': '사람', 'vehicle': '운반장비', 'item': '놓인 물체', 'structure': '건물 구조'}
FLOOR_LABELS = {'yes':'있음', 'no':'없음', 'unknown':'판단 불가'}
PERSON_LABELS = {'in_path':'통로 안', 'beside':'통로 옆', 'away':'통로 밖'}
PERSON_STATUS_LABELS = {'no_person':'사람 없음 (amr 탐지 기준)', 'unavailable':'판단 안 함 (amr 결과 미수신)'}


def check_amr_queries(entry):
    """schema 3(query_set vlm_amr_v1/v2, vlm_path) 결과 항목. 값 정의는 Jetson src/vlm_amr_queries.py와 같다."""
    if isinstance(entry, dict) and entry.get('query_set') == 'vlm_path':
        if entry.get('path') not in ('clear', 'blocked_suspected', None):  # None: 2B 경로 질문 없음(11/16 지움). 값이 있으면 예전 Jetson
            raise ValueError('허용되지 않은 경로 값')
        if not isinstance(entry.get('named', []), list) or any(not isinstance(n, dict) or n.get('category') not in CATEGORY_LABELS for n in entry.get('named', [])):
            raise ValueError('허용되지 않은 물체 카테고리 값')
        return
    if isinstance(entry, dict) and entry.get('query_set') == 'vlm_amr_v2':
        if entry.get('path') not in ('clear', 'blocked_suspected'):
            raise ValueError('허용되지 않은 경로 값')
        p = entry.get('person_in_path')
        if not isinstance(p, dict) or p.get('status') not in ('ok', 'unavailable') \
                or (p['status'] == 'ok' and p.get('in_path') not in ('yes', 'no')):
            raise ValueError('허용되지 않은 경로 안 사람 값')
        return
    if not isinstance(entry, dict) or entry.get('query_set') != 'vlm_amr_v1':
        raise ValueError('알 수 없는 query_set')
    if entry.get('path') not in ('clear', 'blocked_suspected') or entry.get('floor_hazard') not in FLOOR_LABELS:
        raise ValueError('허용되지 않은 경로/바닥 값')
    person = entry.get('person')
    if not isinstance(person, dict) or person.get('status') not in ('ok', 'no_person', 'unavailable'):
        raise ValueError('허용되지 않은 사람 상태')
    if person['status'] == 'ok' and person.get('answer') not in PERSON_LABELS:
        raise ValueError('허용되지 않은 사람 위치')


def check_result(item, sent):
    """Jetson 출력 모드별로 응답 형식과 송신 이미지 일치를 확인한다."""
    mode = item.get('output_mode', 'states')
    if mode not in MODE_NAMES:
        raise ValueError('알 수 없는 출력 모드')
    if item.get('schema_version') not in (1, 2, 3) or item.get('path_mode') != 'path512_v2' or item.get('stamp_ns') != sent['stamp_ns']:
        raise ValueError('프레임 메타데이터 불일치')
    # schema 2는 Jetson object_context:=text 결과다. 물체 정보 항목이 있어야 한다.
    if item['schema_version'] == 2 and not (isinstance(item.get('object_context'), dict)
                                            and item['object_context'].get('status') in ('ok', 'unavailable')):
        raise ValueError('schema 2 결과에 object_context가 없습니다.')
    # schema 3은 Jetson query_set:=vlm_amr_v1 결과다(세 상태 대신 경로·바닥 위험·사람 위치).
    v1 = item['schema_version'] == 3
    if v1 and (mode != 'states' or item.get('query_set') not in ('vlm_amr_v1', 'vlm_amr_v2', 'vlm_path')):
        raise ValueError('schema 3 결과의 query_set이 다릅니다.')
    # summary 추가형은 summary가 실패해도 완료된 상태 판정을 보존한다.
    has_states = mode != 'sentence' and (item['success'] or item.get('state_success'))
    if (item['success'] or has_states) and item.get('input_sha256') != sent['input_sha256']:
        raise ValueError('송신 이미지와 추론 이미지 해시가 다릅니다.')
    if has_states and v1:
        check_amr_queries(item.get('amr_queries'))
    elif has_states and any(item['states'][k] not in LABELS for k in ('people','equipment','path')):
        raise ValueError('허용되지 않은 추론 상태')
    if mode == 'sentence' and item['success'] and not (isinstance(item.get('description'), str) and item['description'].strip()):
        raise ValueError('문장 응답이 없습니다.')
    return mode


def send_ratio(frame):
    """encode_image와 같은 축소 비율. 박스 좌표 변환에 쓴다."""
    h, w = frame.shape[:2]
    return min(1., 512/max(h, w))


def scale_box(center_x, center_y, size_x, size_y, ratio):
    """원본 픽셀 박스(중심·크기)를 전송 이미지 픽셀로 바꾼다."""
    return center_x*ratio, center_y*ratio, size_x*ratio, size_y*ratio


class FramePairer:
    """amr detections와 같은 촬영 시각(stamp)의 카메라 프레임을 골라 보낸다.

    detections는 촬영 후 약 0.2초 뒤 최대 10Hz로 오고 모든 프레임에 있지는 않다.
    짝이 있으면 그 프레임과 박스를 함께 보내고, timeout_s 동안 짝이 없으면 최신 프레임만 보낸다
    (amr이 멈춰도 상태 판단은 계속하고 결과에 물체 정보 없음으로 남는다).
    """
    def __init__(self, timeout_s=.6):
        self.timeout_s = timeout_s
        self.last_pair_at = None

    def choose(self, frames, detections, last_sent_stamp, now):
        """frames: [(seq, captured, stamp, frame)] 오래된→최신, detections: {stamp: msg}.
        반환 ('pair', frame, msg) / ('image', frame, None) / ('wait', None, None)."""
        by_stamp = {f[2]: f for f in frames}
        for stamp in sorted(detections, reverse=True):
            if stamp > last_sent_stamp and stamp in by_stamp:
                self.last_pair_at = now
                return 'pair', by_stamp[stamp], detections[stamp]
        if frames and (self.last_pair_at is None or now - self.last_pair_at > self.timeout_s) \
                and frames[-1][2] > last_sent_stamp:
            return 'image', frames[-1], None
        return 'wait', None, None


class LatestPairer:
    """amr_box_mode latest: amr을 기다리지 않고 최신 프레임에 가장 최근 amr 박스를 붙인다.

    움직이는 물체의 박스는 amr 처리 시간만큼 지난 위치다. 박스가 max_age_s보다 오래되면 사진만 보낸다.
    """
    def __init__(self, max_age_s=.6):
        self.max_age_s = max_age_s

    def choose(self, frames, detections, last_sent_stamp, now):
        if not frames or frames[-1][2] <= last_sent_stamp:
            return 'wait', None, None
        frame = frames[-1]
        stamp = max(detections, default=None)
        if stamp is not None and (frame[2]-stamp)/1e9 <= self.max_age_s:
            return 'pair', frame, detections[stamp]
        return 'image', frame, None


def encode_image(frame):
    """기존 path512_v2의 전체 장면 INTER_AREA 축소와 PNG 인코딩을 유지한다."""
    import cv2
    h,w = frame.shape[:2]
    ratio = min(1.,512/max(h,w))
    small = cv2.resize(frame,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv2.INTER_AREA) if ratio<1 else frame
    ok,png = cv2.imencode('.png',small,[cv2.IMWRITE_PNG_COMPRESSION,1])
    if not ok:
        raise RuntimeError('전송 PNG 인코딩 실패')
    return png.tobytes()


def encode_depth(depth, ratio):
    """정렬 깊이(16UC1)를 컬러와 같은 크기로 최근접 축소해 compressed_depth_image_transport 형식으로 만든다.

    형식: ConfigHeader(int32 압축 형식 PNG=1, float32 depthParam[2]; 16UC1은 쓰지 않아 0) 12바이트 + 16비트 PNG.
    format 문자열은 '16UC1; compressedDepth png'(표준 디코더가 읽는 형식).
    """
    import struct
    import cv2
    h, w = depth.shape[:2]
    small = cv2.resize(depth, (max(1, round(w*ratio)), max(1, round(h*ratio))), interpolation=cv2.INTER_NEAREST) \
        if ratio < 1 else depth
    ok, png = cv2.imencode('.png', small, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError('깊이 PNG 인코딩 실패')
    return struct.pack('<iff', 1, 0., 0.) + png.tobytes()


def detections_json(msg):
    """Detection2DArray → 기록용 목록(id, class_id, score, bbox[중심x, 중심y, 폭, 높이], position[x, y, z]).
    등록 이름이 붙은 YOLO 물체는 results[1]이 원래 YOLO 종류·점수라 yolo=[종류, 점수]를 더한다(화면 글씨용, 11/17)."""
    out = []
    for d in msg.detections:
        r = d.results[0] if d.results else None
        p = r.pose.pose.position if r else None
        item = dict(id=d.id, class_id=r.hypothesis.class_id if r else None, score=float(r.hypothesis.score) if r else None,
                    bbox=[float(d.bbox.center.position.x), float(d.bbox.center.position.y), float(d.bbox.size_x), float(d.bbox.size_y)],
                    position=[float(p.x), float(p.y), float(p.z)] if p else None)
        if len(d.results) > 1 and str(item['class_id']).startswith('registered:'):
            item['yolo'] = [d.results[1].hypothesis.class_id, float(d.results[1].hypothesis.score)]
        out.append(item)
    return out


def camera_topics(prefix):
    """카메라 토픽 앞머리(/camera, 주행 카메라 다리 노드는 /ai/camera) → 받는 토픽. 깊이는 컬러 시점에 맞춘 16UC1 mm, camera_info는 컬러 것."""
    return dict(topic=prefix + '/color/image_raw', depth_topic=prefix + '/depth/image_raw', info_topic=prefix + '/color/camera_info')


def scale_camera_info(info, ratio, frame_id):
    """컬러 camera_info를 전송 영상 크기 기준으로 바꾼 사본(K·P의 초점·중심, 크기)."""
    from sensor_msgs.msg import CameraInfo
    out = CameraInfo()
    out.header.stamp = info.header.stamp
    out.header.frame_id = frame_id
    out.width, out.height = round(info.width*ratio), round(info.height*ratio)
    out.distortion_model, out.d, out.r = info.distortion_model, info.d, info.r
    k, p = list(info.k), list(info.p)
    for i in (0, 2, 4, 5):
        k[i] *= ratio
    for i in (0, 2, 5, 6):
        p[i] *= ratio
    out.k, out.p = k, p
    return out


def registry_objects(root):
    """amr 갤러리 폴더(objects/<이름>/meta.json, images/)를 이름 순으로 읽는다. '.'로 시작하는 폴더(등록 중 임시)는 건너뜀."""
    base = Path(root).expanduser()/'objects'
    if not base.is_dir():
        raise FileNotFoundError(f'갤러리 폴더가 없습니다: {base}')
    objects = []
    for folder in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith('.')):
        raw = (folder/'meta.json').read_bytes()
        objects.append((folder, raw, json.loads(raw.decode('utf-8'))))
    return objects


def registry_version(root):
    """meta.json 내용(사진 sha256 포함)으로 정한 갤러리 버전. amr 등록 비교가 꺼져도 IPC가 스스로 바뀜을 안다."""
    digest = hashlib.sha256()
    for folder, raw, _ in registry_objects(root):
        digest.update(folder.name.encode()+b'\0'+raw+b'\0')
    return digest.hexdigest()[:16]


def registry_package(root, margin=.5, max_side=640, quality=90):
    """Jetson으로 보낼 갤러리 묶음(JSON). 사진마다 박스 둘레 margin(박스 크기 비율)만 남기고 긴 변 max_side로 줄인 JPEG.

    핸드폰 원본(수 MB)을 그대로 보내지 않기 위해서다. 박스는 자른 사진 좌표로 바꾼다. 박스가 없으면 사진 전체.
    """
    import base64
    import cv2
    out = []
    for folder, _, meta in registry_objects(root):
        images = []
        for entry in meta['images']:
            image = cv2.imread(str(folder/'images'/entry['file']), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"등록 사진을 읽지 못했습니다: {folder/'images'/entry['file']}")
            h, w = image.shape[:2]
            x1, y1, x2, y2 = entry.get('box') or [0, 0, w, h]
            mx, my = (x2-x1)*margin, (y2-y1)*margin
            cx1, cy1 = max(0, int(x1-mx)), max(0, int(y1-my))
            cx2, cy2 = min(w, int(round(x2+mx))), min(h, int(round(y2+my)))
            crop = image[cy1:cy2, cx1:cx2]
            s = min(1., max_side/max(crop.shape[:2]))
            if s < 1:
                crop = cv2.resize(crop, (max(1, round(crop.shape[1]*s)), max(1, round(crop.shape[0]*s))), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise RuntimeError('갤러리 JPEG 변환 실패')
            images.append(dict(file=entry['file'], box=[(x1-cx1)*s, (y1-cy1)*s, (x2-cx1)*s, (y2-cy1)*s],
                               jpeg_b64=base64.b64encode(jpg.tobytes()).decode()))
        out.append(dict(name=meta['name'], category=meta.get('category'), description=meta.get('description'), images=images))
    return dict(schema_version=1, gallery_version=registry_version(root), source=str(Path(root).expanduser()),
                crop_margin=margin, max_side=max_side, objects=out)


def find_camera(device):
    """번호가 바뀌어도 깊이/IR 대신 Gemini 335L의 RGB 캡처 노드만 선택한다."""
    if device != 'auto':
        if not Path(device).exists():
            raise FileNotFoundError(f'카메라 장치가 없습니다: {device}')
        return device
    matches = []
    for entry in Path('/sys/class/video4linux').glob('video*'):
        try:
            if (entry/'index').read_text().strip() != '0':
                continue
            parents = list(entry.resolve().parents)
            usb = next((p for p in parents if (p/'idVendor').exists()), None)
            interface = next(((p/'interface').read_text().strip() for p in parents if (p/'interface').exists()), '')
            if usb and (usb/'idVendor').read_text().strip() == '2bc5' and (usb/'idProduct').read_text().strip() == '0804' and 'RGB' in interface:
                matches.append('/dev/'+entry.name)
        except (OSError, StopIteration):
            continue
    if len(matches) != 1:
        raise RuntimeError(f'Gemini 335L RGB 장치 {len(matches)}개 발견. USB 연결 또는 --device를 확인하세요.')
    return matches[0]


class Camera:
    """캡처는 추론/GUI와 독립적으로 계속 읽고 가장 최근 프레임만 보관한다."""
    def __init__(self, config, stop):
        self.config, self.stop = config, stop
        self.lock = threading.Lock()
        self.latest = None
        self.error = '카메라 연결 중'
        self.count = self.reconnects = 0
        self.times = deque(maxlen=90)
        self.device = None
        self.actual = {}
        self.thread = threading.Thread(target=self.run, daemon=True)

    def snapshot(self):
        with self.lock:
            fps = (len(self.times)-1)/(self.times[-1]-self.times[0]) if len(self.times)>1 and self.times[-1]>self.times[0] else 0
            return self.latest, self.error, fps

    def run(self):
        import cv2
        last_stamp = 0
        while not self.stop.is_set():
            cap = None
            try:
                device = find_camera(self.config['device'])
                cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
                if not cap.isOpened():
                    raise RuntimeError(f'RGB 카메라 열기 실패: {device}')
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config['width'])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config['height'])
                cap.set(cv2.CAP_PROP_FPS, self.config['fps'])
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.device = device
                self.actual = dict(width=cap.get(3), height=cap.get(4), fps=cap.get(5))
                while not self.stop.is_set():
                    ok, frame = cap.read()
                    captured = time.monotonic()
                    if not ok or frame is None or frame.ndim != 3 or frame.shape[2] != 3:
                        raise RuntimeError('RGB 프레임 수신 실패. 카메라 재연결 중')
                    # OS 시계가 조정돼도 같은 실행 안에서는 키가 중복되지 않게 한다.
                    last_stamp = max(time.time_ns(), last_stamp+1)
                    with self.lock:
                        self.count += 1
                        self.latest = (self.count, captured, last_stamp, frame)
                        self.times.append(captured)
                        self.error = None
            except Exception as exc:
                with self.lock:
                    self.error = str(exc)
                    self.latest = None
                    self.times.clear()
                self.reconnects += 1
            finally:
                if cap is not None:
                    cap.release()
            self.stop.wait(2)


class RosCamera:
    """카메라 드라이버가 발행하는 RGB 토픽에서 가장 최근 프레임만 보관한다."""
    def __init__(self, config, stop):
        self.config, self.stop = config, stop
        self.lock = threading.Lock()
        self.latest = None
        self.error = '카메라 토픽 수신 대기'
        self.count = self.reconnects = 0
        self.times = deque(maxlen=90)
        self.device = config['topic']
        self.actual = {}
        self.last_stamp = 0
        # amr detections와 짝짓기(전송·화면 display_sync amr) 위해 원래 촬영 시각 그대로 최근 프레임을 보관한다(약 2초).
        # amr 결과는 촬영 후 0.5초 가까이 늦게 오므로 1초면 빠듯하다(11/17).
        self.frames = deque(maxlen=int(config.get('frame_buffer', 60)))
        # depth_enable: 컬러에 정렬된 깊이(드라이버 depth_registration)와 컬러 camera_info를 함께 받는다.
        self.depths = deque(maxlen=int(config.get('frame_buffer', 60)))
        self.info = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    snapshot = Camera.snapshot

    def recent_frames(self):
        with self.lock:
            return list(self.frames)

    def depth_for(self, stamp, slop_ns):
        """컬러 stamp와 가장 가까운 깊이(차이 slop 이내). 없으면 None. amr과 같은 근사 시각 짝짓기."""
        with self.lock:
            best = min(self.depths, key=lambda d: abs(d[0]-stamp), default=None)
            info = self.info
        if best is None or abs(best[0]-stamp) > slop_ns:
            return None, info
        return best[1], info

    def attach(self, node):
        """Link의 ROS 노드에서 함께 구독해 별도 노드나 스레드를 만들지 않는다."""
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
        node.create_subscription(Image, self.config['topic'], self.on_image, qos_profile_sensor_data)
        if self.config.get('depth_enable'):
            node.create_subscription(Image, self.config.get('depth_topic', '/camera/depth/image_raw'), self.on_depth,
                                     qos_profile_sensor_data)
            node.create_subscription(CameraInfo, self.config.get('info_topic', '/camera/color/camera_info'), self.on_info,
                                     qos_profile_sensor_data)

    def on_depth(self, msg):
        import numpy as np
        if msg.encoding not in ('16UC1', 'mono16') or msg.step < msg.width*2 or len(msg.data) < msg.step*msg.height:
            return
        dtype = np.dtype('>u2') if msg.is_bigendian else np.dtype('<u2')
        rows = np.frombuffer(msg.data, dtype=np.uint8, count=msg.step*msg.height).reshape(msg.height, msg.step)
        depth = rows[:, :msg.width*2].copy().view(dtype).reshape(msg.height, msg.width).astype(np.uint16)
        stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
        with self.lock:
            self.depths.append((stamp, depth))

    def on_info(self, msg):
        with self.lock:
            self.info = msg

    def on_image(self, msg):
        import numpy as np
        received = time.monotonic()
        try:
            if msg.encoding not in ('rgb8', 'bgr8') or msg.step < msg.width*3 or len(msg.data) < msg.step*msg.height:
                raise ValueError(f'지원하지 않는 카메라 영상 형식: {msg.encoding}')
            rows = np.frombuffer(msg.data, dtype=np.uint8, count=msg.step*msg.height).reshape(msg.height, msg.step)
            frame = rows[:, :msg.width*3].reshape(msg.height, msg.width, 3)
            # 이후 전처리·표시는 V4L2와 같은 BGR 배열을 사용한다.
            frame = frame[:, :, ::-1].copy() if msg.encoding == 'rgb8' else frame.copy()
            stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
            # 드라이버 촬영 시각부터 지연을 재되, 시계가 맞지 않으면 수신 시각을 쓴다.
            age = (time.time_ns()-stamp)/1e9
            captured = received-age if 0 <= age < 2 else received
            self.last_stamp = max(stamp, self.last_stamp+1)
            with self.lock:
                self.count += 1
                self.latest = (self.count, captured, self.last_stamp, frame)
                if stamp > 0:
                    self.frames.append((self.count, captured, stamp, frame))
                self.times.append(received)
                self.actual = dict(width=msg.width, height=msg.height, encoding=msg.encoding,
                                   frame_id=msg.header.frame_id, stamp_age_ms=age*1000)
                self.error = None
        except ValueError as exc:
            with self.lock:
                self.error = str(exc)

    def run(self):
        while not self.stop.wait(.5):
            with self.lock:
                if self.latest is not None and time.monotonic()-self.times[-1] > 2:
                    self.error = '카메라 토픽 수신 끊김'
                    self.latest = None
                    self.times.clear()
                    self.reconnects += 1


class Link:
    """송신 프레임과 응답을 식별자·해시로 연결하고 지연은 IPC 시계로 측정한다."""
    def __init__(self, config, camera, stop, output):
        self.config, self.camera, self.stop, self.output = config, camera, stop, output
        self.lock = threading.Lock()
        self.source = 'gemini335l_'+uuid.uuid4().hex+'_color_optical_frame'
        self.last_result = None
        self.status = {}
        self.status_at = 0
        self.error = None
        self.sent = self.received = self.failures = self.unmatched = self.invalid = 0
        self.floor_relayed = 0
        self.floor = (0., None)
        self.depth_sent = self.depth_missing = self.walls_relayed = self.labels_relayed = 0
        self.track_seen, self.named = OrderedDict(), set()  # objects_source ipc 이름 지연 재기
        self.registry = dict(version=None, sent=0, bytes=0, error=None)
        self.record = dict(frames=0, objects=0)
        from src.ipc_view import Rate
        self.rates = dict(display=Rate(), amr=Rate(), send=Rate(), objects=Rate(), vlm=Rate())  # 단계별 실제 초당 처리 수
        self.objects = dict(at=0., items=None, delay_ms=None)  # Jetson 물체 결과 최신값(화면용)
        # amr YOLO 박스 최신값(화면용, 카메라 화소 좌표). Jetson을 기다리지 않고 먼저 그린다.
        self.amr_boxes = dict(at=0., items=None, delay_ms=None, stamp=None)
        self.amr_history = OrderedDict()  # 화면 3D용 최근 amr 결과 stamp → (수신 시각, 박스 목록), 11/20
        # 이벤트 사진용 amr 결과 촬영 시각 사진(11/20): amr stamp → 전송 크기(512) BGR. 카메라 버퍼(약 2초)보다 오래(최근 60장, 약 15초).
        self.amr_frames = OrderedDict()
        self.box_delays = dict(yolo=deque(maxlen=5000), objects=deque(maxlen=5000), name=deque(maxlen=5000), display=deque(maxlen=5000), render=deque(maxlen=5000))  # 촬영 → IPC 도착(ms), name = 추적 첫 등장 → 등록 이름, display = 촬영 → 화면
        self.walls = (0., [])  # amr 벽 상자 최신값(화면용)
        # 화면 3D(11/18): amr 3D 상자(/amr/vision/objects3d)와 칸 번호 영상(object_labels)을 촬영 stamp별로 최근 것만 둔다.
        self.boxes3d = OrderedDict()      # stamp → {id: (중심, 회전 행렬(열 = 상자 축), 크기)}
        self.label_grids = OrderedDict()  # stamp → uint16 칸 번호(값 v = detections[v-1])
        self.amr_status = (0., {})        # amr /amr/vision/status 최신값(수신 시각, 필드)
        self.acs_status = (0., {})        # 이벤트 전달 노드 <prefix>/acs_status 최신값
        self.recent_events = deque(maxlen=6)  # 화면용 최근 이벤트(time, kind, key, 설명, 한국어 설명)
        self.event_ko = {}                    # 화면 기록보다 먼저 온 번역(key → 한국어), 11/20
        self.situation_ko = OrderedDict()     # 4B 결과 request_id → 한국어 문장 dict(번역 노드 <prefix>/situation_ko), 11/20
        self.jetson = {}  # Jetson 물체 노드 진단 최신값
        # 큰 VLM(4B) 상황 판단 최신값·노드 상태·보낸 이벤트(화면용)
        self.situation = dict(at=0., item=None, status={}, status_at=0., events=0, last_event=None)
        # amr 앞길 막힘 최신 상태·보낸 막힘 이벤트(화면용). 사진은 이벤트에 붙이려고 최근 보낸 것만 둔다.
        self.block = dict(at=0., item=None, events=0, last_event=None)
        self.sent_pngs = OrderedDict()  # stamp_ns → 보낸 PNG(최근 40장)
        self.callback_errors = {}  # (콜백 위치, 예외 이름) → 마지막 출력 시각
        self.last_sent_seq = 0
        self.last_result_seq = 0
        self.sent_frames = OrderedDict()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.latency_sum = self.latency_max = 0.

    def snapshot(self):
        with self.lock:
            return self.last_result, dict(self.status), self.status_at, self.error

    def objects_snapshot(self):
        """(수신 시각 monotonic, 물체 목록 또는 None, 카메라 수집→물체 도착 ms 또는 None, Jetson 진단 dict)."""
        with self.lock:
            return self.objects['at'], self.objects['items'], self.objects['delay_ms'], dict(self.jetson)

    def amr_snapshot(self):
        """(수신 시각 monotonic, amr YOLO 박스 목록 또는 None, 촬영 → 도착 ms 또는 None)."""
        with self.lock:
            return self.amr_boxes['at'], self.amr_boxes['items'], self.amr_boxes['delay_ms']

    def amr_frame(self, prefer_3d=False, wait_s=.3):
        """(수신 시각 monotonic, 원본 컬러 촬영 stamp ns 또는 None, amr 박스 목록 또는 None). 화면 display_sync amr용.
        prefer_3d(11/20): amr은 3D 상자(objects3d)·칸 번호를 detections보다 조금 늦게 낸다. 최신 결과만 그리면 다음 결과가 먼저 와서
        3D가 붙을 틈이 없으므로, 최신 결과에 3D가 아직 없으면 3D가 온 가장 최근 결과를 쓴다. 최신 결과가 wait_s 넘게 3D 없이
        남아 있으면(amr이 3D를 안 냄) 최신 결과를 그대로 쓴다(사각형)."""
        with self.lock:
            latest = (self.amr_boxes['at'], self.amr_boxes['stamp'], self.amr_boxes['items'])
            if not prefer_3d or latest[1] is None or latest[1] in self.boxes3d or time.monotonic()-latest[0] > wait_s:
                return latest
            for stamp in reversed(self.amr_history):
                if stamp in self.boxes3d:
                    at, items = self.amr_history[stamp]
                    return at, stamp, items
            return latest

    def view3d(self, stamp):
        """(3D 상자 dict 또는 None, 칸 번호 영상 또는 None): 같은 촬영 stamp의 것만."""
        with self.lock:
            return self.boxes3d.get(stamp), self.label_grids.get(stamp)

    def panel_snapshot(self):
        """(amr 상태, ACS 상태, 최근 이벤트 목록)."""
        with self.lock:
            return self.amr_status, self.acs_status, list(self.recent_events)

    def note_event(self, ev):
        """화면 '최근 이벤트'에 남긴다. key = ACS 전송 결과와 맞출 값(kind, event_id 또는 stamp_ns)."""
        key = f"{ev.get('kind')}:{ev.get('event_id') or ev.get('stamp_ns')}"
        text = (ev.get('situation') or (ev.get('detail') or {}).get('situation')
                or (f"앞 {ev['nearest_m']} m" if ev.get('nearest_m') is not None else ''))
        with self.lock:
            self.recent_events.appendleft((time.time(), ev.get('kind'), key, text or '', self.event_ko.pop(key, None)))

    def note_event_ko(self, ev):
        """번역 노드(<prefix>/event_ko)의 한국어 situation을 같은 이벤트 줄에 붙인다(11/20)."""
        key = f"{ev.get('kind')}:{ev.get('event_id') or ev.get('stamp_ns')}"
        ko = ev.get('situation_ko') or (ev.get('detail') or {}).get('situation_ko')
        if not ko:
            return
        with self.lock:
            for i, row in enumerate(self.recent_events):
                if row[2] == key:
                    self.recent_events[i] = row[:4] + (ko,)
                    return
            self.event_ko[key] = ko
            while len(self.event_ko) > 20:
                self.event_ko.pop(next(iter(self.event_ko)))

    def note_situation_ko(self, item):
        """번역 노드의 4B 칸 한국어(<prefix>/situation_ko)를 request_id로 둔다(11/20). 최근 20개만."""
        if item.get('source_id') not in (None, self.source) or not item.get('request_id'):
            return
        with self.lock:
            self.situation_ko[item['request_id']] = item
            while len(self.situation_ko) > 20:
                self.situation_ko.popitem(last=False)

    def situation_text(self, item, key):
        """4B 결과의 문장 하나: 같은 request_id 번역이 있으면 한국어, 없으면 영어 원문."""
        with self.lock:
            ko = (self.situation_ko.get(item.get('request_id')) or {}).get(key + '_ko')
        return ko or (item.get('answer') or {}).get(key)

    def sent_png_at(self, stamp, slop_ns=5e8):
        """(보낸 사진 촬영 stamp, PNG): stamp(ns)에 가장 가까운 보낸 PNG(slop_ns 안, 최근 40장). 없으면 (None, None)."""
        near = min(self.sent_pngs, key=lambda s: abs(s-stamp), default=None)
        return (near, self.sent_pngs.get(near)) if near is not None and abs(near-stamp) <= slop_ns else (None, None)

    def sent_png_near(self, stamp, slop_ns=5e8):
        """stamp(ns)에 가장 가까운 보낸 PNG(slop_ns 안). 없으면 None. 이벤트 원본 사진용(11/20)."""
        return self.sent_png_at(stamp, slop_ns)[1]

    def keep_amr_frame(self, stamp):
        """amr 결과가 온 촬영 시각의 카메라 프레임을 전송 크기(512)로 줄여 둔다(이벤트 사진용, 11/20). amr 결과마다 1~2 ms, 화면과 무관."""
        import cv2
        frame = next((f for f in reversed(getattr(self.camera, 'recent_frames', lambda: [])()) if f[2] == stamp), None)
        if frame is None:
            return
        h, w = frame[3].shape[:2]
        ratio = send_ratio(frame[3])
        small = cv2.resize(frame[3], (max(1, round(w*ratio)), max(1, round(h*ratio))), interpolation=cv2.INTER_AREA) if ratio < 1 else frame[3]
        with self.lock:
            self.amr_frames[stamp] = small
            while len(self.amr_frames) > 60:
                self.amr_frames.popitem(last=False)

    def amr_photo(self, stamp, window_ns=1e9, before=False):
        """(amr stamp, PNG): stamp에 가장 가까운(before면 stamp 이전 우선) amr 결과 시각 사진(window_ns 안). 없으면 (None, None).
        화면(display_sync amr)처럼 amr 결과를 먼저 고르고 그 결과의 사진을 쓴다. 그 결과로 그리면 상자가 사진과 맞는다."""
        import cv2
        with self.lock:
            keys = [s for s in self.amr_frames if abs(s-stamp) <= window_ns]
            if before and any(s <= stamp for s in keys):
                keys = [s for s in keys if s <= stamp]
            near = min(keys, key=lambda s: abs(s-stamp), default=None)
            small = self.amr_frames.get(near) if near is not None else None
        if small is None:
            return None, None
        ok, png = cv2.imencode('.png', small, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        return (near, png.tobytes()) if ok else (None, None)

    def amr_at(self, stamp):
        """(amr 결과 촬영 stamp, 박스 목록): 사진 stamp와 같은 시각(display_sync_slop_ms 안)의 amr 결과. 없으면 (None, None)."""
        slop = int(self.config['ipc'].get('display_sync_slop_ms', 50)*1e6)
        with self.lock:
            near = min(self.amr_history, key=lambda s: abs(s-stamp), default=None)
            if near is None or abs(near-stamp) > slop:
                return None, None
            return near, self.amr_history[near][1]

    def event_picture(self, raw, stamp, block_item=None, marked=None):
        """ACS 후처리 사진(11/20): 원본 PNG(전송 512 기준) 위에 사진과 같은 촬영 시각 amr 결과를 그리고,
        막힘 빨간 상자(block_item)·4B 대상 번호 상자(marked)를 얹는다.
        12/22(사용자): 12/21에 바꾼 객체탐지 화면처럼 이름 있는 물체(YOLO 종류·등록 이름)만 색칠·상자(3D 또는 사각형) + 한글 이름만
        (ipc_view.render_scene style names_ko). 이름 없는 깊이 장애물, 점수·거리·추적 번호·영어·2B 분류는 그리지 않는다.
        빨간 막힘 상자 글씨는 막은 물체의 한글 이름만(이름 없으면 "장애물"), 4B 대상 상자는 번호만(예전과 같음). IPC 화면은 예전 그대로(detail).
        이벤트가 날 때만 부른다(화면 그리기에 비용을 더하지 않음). 돌려줌: (PNG 또는 None, 'amr' 같은 시각 결과로 그림 / 'none' 결과 없음)."""
        import cv2
        import numpy as np
        from src import ipc_view, situation
        picture = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if picture is None:
            return None, 'none'
        width = picture.shape[1]
        near, items = self.amr_at(stamp)
        boxes3d, grid = self.view3d(near) if near is not None else (None, None)
        src_w = float((getattr(self.camera, 'actual', None) or {}).get('width') or 640)
        k_info = getattr(self.camera, 'info', None)
        if getattr(self, 'event_font', None) is None:
            self.event_font = ipc_view.load_font(16)  # 12/22: 한글 이름만 쓰므로 12 → 16(amr 화면 20 px을 512 폭에 맞춘 크기)
        font, korean = self.event_font
        # 이름만 보기(names_ko): 이름 있는 물체만 분할 색칠·3D 상자(없으면 사각형)·한글 이름. 2B 분류·거리·점수는 안 쓴다. 바닥·벽·통로·깊이는 뺌.
        image = ipc_view.render_scene(picture, objects=ipc_view.rescale(items, width/src_w) if items is not None else None, scale2d=1.,
                                      font=font, korean=korean, segment=True, box3d=True, seg_objects=items,
                                      grid=grid, boxes3d=boxes3d, k=list(k_info.k) if k_info is not None else None, scale3d=width/src_w,
                                      block_item=block_item, block_scale=width/512., style='names_ko')
        out = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        if marked:
            out = situation.draw_marks(out, [dict(o, bbox=[v*width/512. for v in o['bbox']]) for o in marked])
        ok, png = cv2.imencode('.png', out, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        return (png.tobytes() if ok else None), ('amr' if items is not None else 'none')

    def walls_snapshot(self):
        """(수신 시각 monotonic, 벽 상자 목록)."""
        with self.lock:
            return self.walls

    def situation_snapshot(self):
        """큰 VLM 상황 판단 dict 사본(at·item·status·status_at·events·last_event)."""
        with self.lock:
            return dict(self.situation)

    def guarded(self, where, callback):
        """콜백 예외를 삼키고 invalid로 센다(노드는 계속). 같은 곳·같은 예외 출력은 10초에 한 번."""
        def run(*args):
            try:
                return callback(*args)
            except Exception as exc:
                with self.lock:
                    self.invalid += 1
                key, now = (where, type(exc).__name__), time.monotonic()
                if now - self.callback_errors.get(key, -1e9) >= 10:
                    self.callback_errors[key] = now
                    print(f'콜백 오류({where}): {type(exc).__name__}: {exc}', flush=True)
        return run

    def block_snapshot(self):
        """깊이 막힘 dict 사본(at·item·events·last_event)."""
        with self.lock:
            return dict(self.block)

    def floor_snapshot(self):
        """(수신 시각 monotonic, 최신 바닥 평면 dict 또는 None)."""
        with self.lock:
            return self.floor

    def run(self):
        import cv2
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, CompressedImage
        from std_msgs.msg import String
        node = None
        try:
            from rclpy.signals import SignalHandlerOptions
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
            node = Node('ipc_gemini_vlm')
            # 구독 콜백·타이머 하나가 예외를 내도 노드 전체(Jetson 중계·화면·이벤트)가 멈추지 않게 감싼다.
            # 예외는 invalid로 세고, 같은 곳의 같은 예외는 10초에 한 번만 출력한다.
            add_sub, add_timer = node.create_subscription, node.create_timer
            node.create_subscription = lambda kind, topic, callback, *rest, **kw: add_sub(kind, topic, self.guarded(topic, callback), *rest, **kw)
            node.create_timer = lambda period, callback, *rest, **kw: add_timer(period, self.guarded(getattr(callback, '__name__', 'timer'), callback), *rest, **kw)
            if isinstance(self.camera, RosCamera):
                self.camera.attach(node)
            prefix = self.config['network']['topic_prefix'].rstrip('/')
            pub = node.create_publisher(CompressedImage, prefix+'/image/compressed',
                                       QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
            with (self.output/'responses.jsonl').open('w', buffering=1) as log:
                def on_result(msg):
                    try:
                        item = json.loads(msg.data)
                        if not isinstance(item, dict):
                            raise ValueError('객체 형태의 응답이 필요합니다.')
                        if item.get('source_id') != self.source:
                            return
                        key = item['request_id']
                        sent = self.sent_frames.pop(key, None)
                        if sent is None:
                            self.unmatched += 1
                            return
                        mode = check_result(item, sent)
                        now = time.monotonic()
                        item.update(frame_index=sent['frame_index'], captured_monotonic=sent['captured_monotonic'],
                                    received_monotonic=now, frame_to_output_ms=(now-sent['captured_monotonic'])*1000,
                                    publish_to_result_ms=(now-sent['published_monotonic'])*1000)
                        self.received += 1
                        self.rates['vlm'].tick()
                        self.failures += not item['success']
                        self.latency_sum += item['frame_to_output_ms']
                        self.latency_max = max(self.latency_max, item['frame_to_output_ms'])
                        log.write(json.dumps(item, ensure_ascii=False)+'\n')
                        if sent['frame_index'] > self.last_result_seq:
                            self.last_result_seq = sent['frame_index']
                            with self.lock:
                                self.last_result = item
                        text = item.get('response', item.get('error'))
                        if mode == 'append_summary':
                            text = f"{text} | summary: {item.get('summary_response', item.get('summary_error', item.get('error')))}"
                        if item.get('object_context'):
                            context = item['object_context']
                            text = f"{text} | objects: {len(context['objects'])} ({context['status']})"
                        print(f"RESULT frame={item['frame_index']} success={item['success']} {text} elapsed={item['frame_to_output_ms']:.0f}ms", flush=True)
                    except (ValueError, KeyError, TypeError):
                        self.invalid += 1
                def on_status(msg):
                    try:
                        item = json.loads(msg.data)
                        if not isinstance(item, dict) or item.get('path_mode') != 'path512_v2' or item.get('output_mode', 'states') not in MODE_NAMES:
                            return
                        with self.lock:
                            self.status, self.status_at = item, time.monotonic()
                    except (ValueError, TypeError):
                        self.invalid += 1
                node.create_subscription(String, prefix+'/result', on_result, 10)
                node.create_subscription(String, prefix+'/status', on_status, 1)
                # 큰 VLM(4B, jetson_situation.py) 상황 판단: 모두 기록하고, 이상이면 이벤트를 한 번만 낸다(src/situation.EventGate).
                from src.situation import EventGate
                gate = EventGate(clear_n=self.config['ipc'].get('event_clear_n', 3), repeat_s=self.config['ipc'].get('event_repeat_s', 60.))
                event_pub = node.create_publisher(String, prefix+'/event', 10)
                situation_log = (self.output/'situation.jsonl').open('w', buffering=1)
                def on_situation(msg):
                    try:
                        item = json.loads(msg.data)
                        if not isinstance(item, dict) or item.get('source_id') != self.source:
                            return
                        image = item.pop('image_png', None)
                        now = time.monotonic()
                        item['received_monotonic'] = now
                        situation_log.write(json.dumps({k: v for k, v in item.items() if k != 'prompt'}, ensure_ascii=False)+'\n')
                        event = None
                        if gate.update(item.get('status'), now, item.get('answer')):
                            stamp = item['stamps_ns'][-1]
                            folder = self.output/'events'/f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{stamp}"
                            folder.mkdir(parents=True)
                            # 사진 두 장(11/20, ACS 요청): 원본 = IPC가 Jetson에 보낸 같은 촬영 시각 사진(대상이 없으면 Jetson 사진이 곧 원본),
                            # 후처리본 = 원본에 이름 있는 물체만(색칠·상자 + 한글 이름, 12/22) + 4B 대상 번호 상자. 원본을 못 찾으면 Jetson 사진(번호 상자)을 두 장 다.
                            # 11/20 종합 시험: Jetson에 보낸 사진은 붙인 amr 결과보다 늘 0.2~0.6초 새것이라(amr_box_mode latest) 같은 시각 결과가 없다.
                            # 그래서 4B가 본 사진 직전의 amr 결과 시각 사진을 두 장(원본·후처리)으로 쓴다. 대상 번호 상자는 그 결과 기준 좌표라 맞는다.
                            photo_stamp, original = self.amr_photo(stamp, before=True)
                            source = 'amr'
                            if original is None:
                                photo_stamp, source = stamp, 'sent'
                                original = self.sent_png_near(stamp) if item.get('marked') else (base64.b64decode(image) if image else None)
                            overlay = 'none'
                            if original is not None:
                                (folder/'raw_frame.png').write_bytes(original)
                                post, overlay = self.event_picture(original, photo_stamp, marked=item.get('marked'))
                                (folder/'last_frame.png').write_bytes(post or original)
                            elif image:
                                (folder/'last_frame.png').write_bytes(base64.b64decode(image))
                                (folder/'raw_frame.png').write_bytes(base64.b64decode(image))
                                overlay = 'jetson'
                            answer = item.get('answer') or {}
                            event = dict(schema_version=1, kind='abnormal', time=datetime.now().astimezone().isoformat(timespec='milliseconds'), stamp_ns=stamp,
                                         source_id=self.source, see=answer.get('see'), implication=answer.get('implication'),
                                         situation=answer.get('situation'), expected=answer.get('expected'),
                                         target=item.get('target'),
                                         image=str(folder/'last_frame.png') if (folder/'last_frame.png').exists() else None,
                                         image_raw=str(folder/'raw_frame.png') if (folder/'raw_frame.png').exists() else None,
                                         image_overlay=overlay, image_source=source if original is not None else ('jetson' if image else 'none'),
                                         block_event_id=blocks.active_block())
                            (folder/'event.json').write_text(json.dumps(dict(event, raw=item), ensure_ascii=False, indent=1))
                            event_pub.publish(String(data=json.dumps(event, ensure_ascii=False)))
                            self.note_event(event)
                            print(f"EVENT abnormal | {event['situation']} | {folder}", flush=True)
                        for ev in blocks.on_situation(item):
                            emit_block(ev)
                        with self.lock:
                            self.situation.update(at=now, item=item)
                            if event:
                                self.situation.update(events=self.situation['events']+1, last_event=dict(event, at=now))
                    except (ValueError, KeyError, TypeError, OSError):
                        self.invalid += 1
                def on_situation_status(msg):
                    try:
                        item = json.loads(msg.data)
                        if isinstance(item, dict):
                            with self.lock:
                                self.situation.update(status=item, status_at=time.monotonic())
                    except ValueError:
                        self.invalid += 1
                # 막힘 이벤트(같은 <prefix>/event, 11/13 A안): amr 점구름 판정 /amr/vision/path_block
                # (src/blocking.PathBlockEvents, BLOCKED event_s초면 blocked).
                # 11/25: 시작 신호를 고른다(ipc.block_trigger). stop(기본) = 제어 정지 완료 신호(StopBlockEvents), path_block = 위 방식 그대로.
                from src.blocking import PATH_STATES, PathBlockEvents, StopBlockEvents, path_block_item
                stop_trigger = self.config['ipc'].get('block_trigger', 'stop') == 'stop'
                if stop_trigger:
                    blocks = StopBlockEvents(self.config['ipc'].get('block_repeat_s', 30.), self.config['ipc'].get('stop_clear_s', 1.),
                                             self.config['ipc'].get('stop_stale_s', 1.))
                else:
                    blocks = PathBlockEvents(self.config['ipc'].get('block_event_s', 5.), self.config['ipc'].get('block_repeat_s', 30.))
                block_folders = OrderedDict()  # event_id → 이벤트 폴더
                def describe(ids):
                    """amr detections id → 화면·이벤트용 설명(Jetson 물체 결과의 이름·상자(전송 사진 좌표)·거리, 2B 분류)."""
                    with self.lock:
                        items = list(self.objects['items'] or [])
                        result = self.last_result
                    named = {n['id']: n['category'] for n in ((result or {}).get('amr_queries') or {}).get('named') or []}
                    by_id = {o['id']: o for o in items}
                    out = []
                    for oid in ids:
                        o = by_id.get(oid) or by_id.get(str(oid).split('-')[0])
                        if o is None:
                            out.append(dict(id=oid))
                            continue
                        out.append(dict(id=oid, class_id=o.get('class_id'), bbox=o.get('bbox'), category=named.get(o['id']),
                                        distance_m=round(o['position'][2], 2) if o.get('position') and o['position'][2] is not None else None))
                    return out
                def emit_block(ev):
                    ev['time'] = datetime.now().astimezone().isoformat(timespec='milliseconds')  # ACS 회신(11/20): 시간대 포함
                    eid = ev['event_id']
                    if ev['kind'] == 'blocked':
                        folder = self.output/'events'/f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{eid}"
                        folder.mkdir(parents=True, exist_ok=True)
                        block_folders[eid] = folder
                        while len(block_folders) > 50:
                            block_folders.popitem(last=False)
                        import numpy as np
                        # 막힘 판정 시각에 가장 가까운 보낸 사진(0.5초 안). amr 판정 시각은 카메라 촬영 시각이라 보낸 사진과 같은 시계다.
                        # 사진 고르기(11/20): 1) Jetson에 보낸 사진(4B가 본 것과 같음) 0.5초 안 → 2) 없으면(Jetson 꺼짐·전송 드묾)
                        # IPC 카메라 버퍼(최근 frame_buffer장, Jetson과 무관)에서 가장 가까운 프레임을 전송과 같은 512 크기로 인코딩.
                        stamp = ev.get('stamp_ns') or 0
                        candidates = []  # (출처, 사진 촬영 stamp, PNG 만들기)
                        # 11/20 종합 시험: amr 막힘 판정(점구름 작업, 프레임마다)과 물체 결과(장면 작업, 초당 3~4장)는 촬영 시각이 거의 안 겹친다.
                        # 화면처럼 막힘 시각에 가장 가까운 amr 결과를 먼저 고르고, 그 결과 시각 사진을 쓴다(1초 안).
                        amr_stamp, amr_png = self.amr_photo(stamp)
                        if amr_png is not None:
                            candidates.append(('amr', amr_stamp, lambda: amr_png))
                        sent_stamp, sent = self.sent_png_at(stamp)
                        if sent is not None:
                            candidates.append(('sent', sent_stamp, lambda: sent))
                        frames = getattr(self.camera, 'recent_frames', lambda: [])()
                        near = min(frames, key=lambda f: abs(f[2]-stamp), default=None)
                        # 2초: IPC가 카메라 토픽을 잠깐 못 받으면(부하) 0.5초 안 프레임이 없다. 막힘은 5초 넘게 버틴 장애물이라 2초 전 사진에도 보인다.
                        if near is not None and abs(near[2]-stamp) <= 2e9:
                            candidates.append(('camera', near[2], lambda: encode_image(near[3])))
                        # 후처리 그림은 사진과 같은 촬영 시각 amr 결과로 그린다(11/20): 같은 시각 결과가 있는 사진을 먼저 고른다.
                        pick = next((c for c in candidates if self.amr_at(c[1])[0] is not None), candidates[0] if candidates else None)
                        ev['image_source'] = pick[0] if pick else 'none'
                        if pick:
                            raw = pick[2]()
                            block_item = dict(state='blocked', held_s=ev.get('blocked_s') or 0, objects=ev.get('objects') or [])
                            post, ev['image_overlay'] = self.event_picture(raw, pick[1], block_item=block_item)
                            if post:
                                # 사진 두 장(11/20, ACS 요청): 후처리본 = 이름 있는 물체만(색칠·상자 + 한글 이름, 12/22) + 막은 물체 빨간 상자(글씨는 물체 이름), 원본 = 그리기 전
                                (folder/'last_frame.png').write_bytes(post)
                                ev['image'] = str(folder/'last_frame.png')
                                (folder/'raw_frame.png').write_bytes(raw)
                                ev['image_raw'] = str(folder/'raw_frame.png')
                    folder = block_folders.get(eid)
                    if folder is not None:
                        with (folder/'events.jsonl').open('a') as f:
                            f.write(json.dumps(ev, ensure_ascii=False)+'\n')
                    ev.pop('stop_type', None)  # 감속/긴급 구분은 IPC 기록에만(11/25). ACS에는 같은 막힘으로 간다
                    event_pub.publish(String(data=json.dumps(ev, ensure_ascii=False)))
                    self.note_event(ev)
                    o = (ev.get('objects') or [{}])[0]
                    print(f"EVENT {ev['kind']} {eid} | {o.get('class_id', '')} {ev.get('nearest_m', o.get('distance_m', ''))} | {ev.get('blocked_s')}s", flush=True)
                    with self.lock:
                        self.block.update(events=self.block['events']+(ev['kind'] == 'blocked'), last_event=dict(ev, at=time.monotonic()))
                block_log = (self.output/'block.jsonl').open('w', buffering=1)
                if self.config['ipc'].get('detections_enable', False):
                    # amr 막힘 판정을 받아 이벤트를 만들고, Jetson 4B 노드가 막힘에서 질문을 당기도록 <prefix>/path_block으로 그대로 중계한다.
                    try:
                        from amr_vision_msgs.msg import PathBlock
                    except ImportError:
                        PathBlock = None
                        print('PathBlock 메시지가 없습니다(amr_vision_msgs 새 버전 필요). 막힘 이벤트 없이 동작합니다.', flush=True)
                    if PathBlock is not None:
                        path_pub = node.create_publisher(PathBlock, prefix+'/path_block', QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
                        def on_path_block(msg):
                            if not stop_trigger:
                                path_pub.publish(msg)
                            item = dict(path_block_item(msg), source_id=self.source)
                            if item['state'] != 'clear':
                                item['objects'] = describe(item['object_ids'])
                                block_log.write(json.dumps(item, ensure_ascii=False)+'\n')
                            if stop_trigger:
                                blocks.on_amr(item, time.monotonic())  # 거리·막은 물체만 쓴다(이벤트는 정지 신호로)
                            else:
                                for ev in blocks.on_block(item):
                                    emit_block(ev)
                            with self.lock:
                                self.block.update(at=time.monotonic(), item=item)
                        node.create_subscription(PathBlock, self.config['network'].get('path_block_topic', '/amr/vision/path_block'),
                                                 on_path_block, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
                if stop_trigger:
                    # 제어 정지 완료 신호(11/25): Bool 10Hz 반복, RELIABLE·TRANSIENT_LOCAL. 헤더가 없어 시각은 IPC 수신 시각(카메라 stamp와 같은 시계).
                    # Jetson에는 amr 메시지 대신 정지 상태로 만든 PathBlock을 5Hz로 보낸다(막힘이 시작되면 바로 한 번 더).
                    from rclpy.qos import DurabilityPolicy
                    from std_msgs.msg import Bool
                    try:
                        from amr_vision_msgs.msg import PathBlock as StopBlock
                    except ImportError:
                        StopBlock = None
                        print('PathBlock 메시지가 없습니다(amr_vision_msgs). 정지 막힘 이벤트는 내지만 Jetson 4B에 막힘을 알리지 못합니다.', flush=True)
                    stop_pub = None if StopBlock is None else node.create_publisher(
                        StopBlock, prefix+'/path_block', QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
                    stop_log = (self.output/'stop.jsonl').open('w', buffering=1)
                    stop_states = {name: number for number, name in PATH_STATES.items()}
                    stop_seen = [None]
                    # 막힘 정지 사실(12/23): 앞·뒤 라이다 거리(제어 Float64)와 정지 종류로 막힘 시작 때 한 번 만들어(src/blocking.block_context)
                    # 막힘인 동안 <prefix>/block_context(JSON)로 path_block보다 먼저 보낸다. Jetson 4B 새 막힘 질문(situation_block_prompt stop_fact)이 쓴다.
                    from std_msgs.msg import Float64
                    from src.blocking import block_context
                    lidar = {}  # 'front'/'rear' → (단조 시각, 거리 m)
                    def lidar_callback(side):
                        def on_lidar(msg):
                            lidar[side] = (time.monotonic(), float(msg.data))
                        return on_lidar
                    for side in ('front', 'rear'):
                        node.create_subscription(Float64, self.config['network'].get(f'lidar_{side}_topic', f'/amr/lidar_{side}_distance'),
                                                 lidar_callback(side), QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
                    def lidar_m(side, now):
                        v = lidar.get(side)
                        return round(v[1], 2) if v and now - v[0] <= blocks.stale_s and v[1] == v[1] and abs(v[1]) != float('inf') else None
                    # 조작 키(12/28): 정지 방향을 누르고 있던 쪽으로(src/blocking.stop_direction drive). 마지막으로 누른 키(idle 아님)를 3초까지 쓴다
                    drive_key = [None, 0.]
                    def on_drive(msg):
                        if msg.data and msg.data != 'idle':
                            drive_key[:] = [msg.data, time.monotonic()]
                    node.create_subscription(String, self.config['network'].get('drive_command_topic', '/amr/acs_drive_command'), on_drive,
                                             QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT))
                    def drive_now(now):
                        return drive_key[0] if drive_key[0] and now - drive_key[1] <= 3. else None
                    context_pub = node.create_publisher(String, prefix+'/block_context', QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
                    context = [None]
                    def stop_relay(now, stamp):
                        if stop_pub is None:
                            return
                        item = blocks.relay(now, stamp)
                        if item['state'] == 'blocked' and context[0] is not None and context[0]['block_id'] == item['block_id']:
                            context_pub.publish(String(data=json.dumps(context[0], ensure_ascii=False)))
                        msg = StopBlock(state=stop_states[item['state']], block_id=item['block_id'], held_s=float(item['held_s']), nearest_m=float('nan'))
                        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
                        stop_pub.publish(msg)
                    def stop_handle(events, now, stamp, relay):
                        seen = blocks.status(now)
                        if seen != stop_seen[0]:
                            stop_log.write(json.dumps(dict(stamp_ns=stamp, time=datetime.now().astimezone().isoformat(timespec='milliseconds'),
                                                           block_id=seen[0], ignored=blocks.ignored, **seen[1]), ensure_ascii=False)+'\n')
                            if stop_seen[0] is not None and (None in seen[1].values()) != (None in stop_seen[0][1].values()):
                                print('정지 신호 ' + ('끊김(모름): ' + str(seen[1]) if None in seen[1].values() else '받음'), flush=True)
                            relay = relay or seen[0] != (stop_seen[0] or (None,))[0]
                            stop_seen[0] = seen
                        if blocks.cur is not None and (context[0] is None or context[0]['block_id'] != blocks.cur['block_id']):
                            camera_m, cause_ids, cause_bbox = blocks.amr_cause(now)  # amr 막힘 판정: 가까운 거리·막은 물체(12/23 2차)
                            context[0] = block_context(blocks.cur['block_id'], blocks.stop_type, blocks.cur['segment']['start'],
                                                       lidar_m('front', now), lidar_m('rear', now), camera_m, cause_ids, cause_bbox, drive_now(now))
                            stop_log.write(json.dumps(dict(kind='context', **context[0]), ensure_ascii=False)+'\n')
                            relay = True
                        if relay:  # 사진을 만드는 이벤트보다 먼저 보내 Jetson이 멈춘 순간 사진을 잡게
                            stop_relay(now, stamp)
                        for ev in events:
                            emit_block(ev)
                    def stop_callback(kind):
                        def on_stop(msg):
                            now, stamp = time.monotonic(), time.time_ns()
                            stop_handle(blocks.on_stop(kind, msg.data, now, stamp, self.source), now, stamp, False)
                        return on_stop
                    stop_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
                    for kind in StopBlockEvents.KINDS:
                        node.create_subscription(Bool, self.config['network'].get(kind+'_stopped_topic', f'/amr/safety/{kind}_stopped'),
                                                 stop_callback(kind), stop_qos)
                    stop_warn = [time.monotonic()+10]
                    def stop_tick():
                        now, stamp = time.monotonic(), time.time_ns()
                        if stop_warn[0] is not None and now >= stop_warn[0]:
                            stop_warn[0] = None
                            missing = [k for k, s in blocks.signals.items() if s['at'] is None]
                            if missing:
                                print(f'경고: 제어 정지 신호를 10초 동안 못 받았습니다({", ".join(missing)}). 막힘 이벤트가 나가지 않거나 풀림이 안 나갈 수 있습니다. '
                                      '정지 신호가 없는 기체·재생 시험은 block_trigger:=path_block', flush=True)
                        stop_handle(blocks.step(now, stamp, self.source), now, stamp, True)
                    node.create_timer(.2, stop_tick)
                    print('막힘 시작 신호: 제어 정지 완료(stop). 예전 방식은 block_trigger:=path_block', flush=True)
                node.create_subscription(String, prefix+'/situation', on_situation, 10)
                node.create_subscription(String, prefix+'/situation_status', on_situation_status, 1)
                # 이벤트 전달 노드 상태(11/18, acs_url 켰을 때만 옴): 연결·쌓인 수·최근 보낸 이벤트.
                def on_acs_status(msg):
                    item = json.loads(msg.data)
                    if isinstance(item, dict):
                        with self.lock:
                            self.acs_status = (time.monotonic(), item)
                node.create_subscription(String, prefix+'/acs_status', self.guarded('acs_status', on_acs_status), 1)
                # 번역 노드 결과(11/20, translate_ko 켰을 때만 옴): 화면 이벤트 줄을 한국어로.
                def on_event_ko(msg):
                    item = json.loads(msg.data)
                    if isinstance(item, dict):
                        self.note_event_ko(item)
                node.create_subscription(String, prefix+'/event_ko', self.guarded('event_ko', on_event_ko),
                                         QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
                # 4B 칸 한국어(11/20): 번역 노드가 4B 결과마다 내는 see·situation 번역.
                def on_situation_ko(msg):
                    item = json.loads(msg.data)
                    if isinstance(item, dict):
                        self.note_situation_ko(item)
                node.create_subscription(String, prefix+'/situation_ko', self.guarded('situation_ko', on_situation_ko),
                                         QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE))
                detections_on = self.config['ipc'].get('detections_enable', False)
                if detections_on:
                    from vision_msgs.msg import Detection2D, Detection2DArray
                    pending = OrderedDict()
                    latest_boxes = self.config['ipc'].get('amr_box_mode', 'paired') == 'latest'
                    # objects_source ipc(깊이 물체 IPC 일원화, 11/11): amr 깊이 장애물·등록 이름 박스까지 화면에 바로 그린다.
                    ipc_objects = self.config['ipc'].get('objects_source', 'depth') == 'ipc'
                    pairer = (LatestPairer if latest_boxes else FramePairer)(self.config['ipc'].get('detections_timeout_s', .6))
                    det_pub = node.create_publisher(Detection2DArray, prefix+'/detections',
                                                    QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
                    def on_detections(msg):
                        self.rates['amr'].tick()
                        stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
                        pending[stamp] = msg
                        from src.ipc_view import is_yolo
                        delay = (time.time_ns()-stamp)/1e6
                        delay = delay if 0 <= delay < 5000 else None
                        items = detections_json(msg)
                        now = time.monotonic()
                        if ipc_objects:
                            # 이름 지연: 장애물 추적 번호를 처음 본 때부터 등록 이름(registered:)이 붙을 때까지
                            for o in items:
                                first = self.track_seen.setdefault(o['id'], now)
                                if str(o.get('class_id') or '').startswith('registered:') and o['id'] not in self.named:
                                    self.named.add(o['id'])
                                    self.box_delays['name'].append((now-first)*1000)
                            while len(self.track_seen) > 500:
                                self.track_seen.pop(next(iter(self.track_seen)))
                        with self.lock:
                            self.amr_boxes = dict(at=now, items=items if ipc_objects else [o for o in items if is_yolo(o['class_id'], o['id'])], delay_ms=delay,
                                                  stamp=stamp)
                            self.amr_history[stamp] = (now, self.amr_boxes['items'])
                            while len(self.amr_history) > 60:  # 이벤트 후처리 사진(4B는 3~6초 늦음)용, 11/20 10 → 60
                                self.amr_history.popitem(last=False)
                        self.keep_amr_frame(stamp)
                        if delay is not None:
                            self.box_delays['yolo'].append(delay)
                        while len(pending) > 20:
                            pending.popitem(last=False)
                    node.create_subscription(Detection2DArray, self.config['network'].get('detections_topic', '/amr/vision/detections'),
                                             on_detections, QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE))
                    # 화면 3D 상자(11/18): amr objects3d(Detection3DArray, 원본 광학 좌표 m, detections와 같은 stamp·id). 화면에만 쓴다.
                    from vision_msgs.msg import Detection3DArray as _Boxes3D
                    from src.ipc_view import quat_matrix
                    import numpy as np
                    def on_objects3d(msg):
                        stamp3 = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
                        boxes = {}
                        for d in msg.detections:
                            b, q = d.bbox, d.bbox.center.orientation
                            size = np.array([b.size.x, b.size.y, b.size.z], np.float32)
                            if (size > 0).all():
                                boxes[d.id] = (np.array([b.center.position.x, b.center.position.y, b.center.position.z], np.float32),
                                               quat_matrix(q.x, q.y, q.z, q.w), size)
                        with self.lock:
                            self.boxes3d[stamp3] = boxes
                            while len(self.boxes3d) > 60:
                                self.boxes3d.popitem(last=False)
                    node.create_subscription(_Boxes3D, self.config['network'].get('objects3d_topic', '/amr/vision/objects3d'),
                                             self.guarded('objects3d', on_objects3d), QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE))
                    # amr 상태(1초마다, 처리 시간·경고): 화면 아래 한 줄.
                    from diagnostic_msgs.msg import DiagnosticArray
                    def on_amr_status(msg):
                        for s in msg.status:
                            if s.name == 'amr_vision':
                                fields = {kv.key: kv.value for kv in s.values}
                                fields.update(level=int.from_bytes(s.level, 'little') if isinstance(s.level, bytes) else int(s.level), message=s.message)
                                with self.lock:
                                    self.amr_status = (time.monotonic(), fields)
                                # amr을 다시 켜면 block_id가 1부터 다시 시작한다(11/23): 실행 번호가 바뀌면 막힘 event_id 앞머리도 새로.
                                before = blocks.run_id
                                ended = blocks.on_session(s.hardware_id)
                                if blocks.run_id != before:
                                    print(f'amr 재시작: 막힘 번호 path-{before}-* → path-{blocks.run_id}-*', flush=True)
                                for ev in ended:
                                    emit_block(ev)
                    node.create_subscription(DiagnosticArray, self.config['network'].get('amr_status_topic', '/amr/vision/status'),
                                             self.guarded('amr_status', on_amr_status), 5)
                    # amr 벽(Detection3DArray, 광학 좌표 3D 상자, detections 바로 다음 같은 stamp)을 박스와 함께 중계한다.
                    # 3D 미터 단위라 좌표는 바꾸지 않고 header만 영상과 같게 한다. amr가 벽을 안 내면 아무것도 안 보낸다.
                    from vision_msgs.msg import Detection3DArray
                    pending_walls = OrderedDict()
                    walls_pub = node.create_publisher(Detection3DArray, prefix+'/walls',
                                                      QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE))
                    def on_walls(msg):
                        from src.ipc_view import wall_boxes
                        with self.lock:
                            self.walls = (time.monotonic(), wall_boxes(msg))
                        pending_walls[msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec] = msg
                        while len(pending_walls) > 20:
                            pending_walls.popitem(last=False)
                    node.create_subscription(Detection3DArray, self.config['network'].get('walls_topic', '/amr/vision/walls'),
                                             on_walls, QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE))
                    # objects_source ipc: amr 칸 번호 영상(sensor_msgs/Image 16UC1 160×120, 값 v = detections[v-1])을
                    # 같은 detections stamp로 받아 영상 header로 바꿔 중계한다(벽과 같은 방식).
                    pending_labels = OrderedDict()
                    labels_pub = None
                    if ipc_objects:
                        from sensor_msgs.msg import Image as _Labels
                        labels_pub = node.create_publisher(_Labels, prefix+'/object_labels',
                                                           QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE))
                        def on_labels(msg):
                            stamp_l = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
                            pending_labels[stamp_l] = msg
                            if msg.encoding == '16UC1' and msg.step >= msg.width*2 and len(msg.data) >= msg.step*msg.height:
                                # 화면 분할 색칠용(11/18): 같은 stamp의 칸 번호를 따로 보관(중계 메시지는 header가 바뀌므로 먼저 복사).
                                import numpy as np
                                rows = np.frombuffer(bytes(msg.data), dtype='>u2' if msg.is_bigendian else '<u2',
                                                     count=msg.step//2*msg.height).reshape(msg.height, msg.step//2)
                                with self.lock:
                                    self.label_grids[stamp_l] = rows[:, :msg.width].astype(np.uint16)
                                    while len(self.label_grids) > 60:
                                        self.label_grids.popitem(last=False)
                            while len(pending_labels) > 20:
                                pending_labels.popitem(last=False)
                        node.create_subscription(_Labels, self.config['network'].get('object_labels_topic', '/amr/vision/object_labels'),
                                                 on_labels, QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE))
                    self.last_sent_stamp = 0
                    # amr 바닥 평면(JSON)을 그대로 Jetson으로 중계한다(query_set vlm_amr_v2의 통로 그림용).
                    # 마지막 값이 늦게 켜진 Jetson에도 가도록 TRANSIENT_LOCAL로 다시 낸다.
                    from rclpy.qos import DurabilityPolicy
                    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
                    floor_pub = node.create_publisher(String, prefix+'/floor_plane', latched)
                    def on_floor(msg):
                        self.floor_relayed += 1
                        floor_pub.publish(msg)
                        try:
                            info = json.loads(msg.data)
                        except ValueError:
                            return
                        if isinstance(info, dict):
                            with self.lock:
                                self.floor = (time.monotonic(), info)
                    self.floor_relayed = 0
                    node.create_subscription(String, self.config['network'].get('floor_plane_topic', '/amr/vision/floor_plane'),
                                             on_floor, latched)
                depth_on = self.config['ipc'].get('depth_enable', False)
                if depth_on:
                    from rclpy.qos import DurabilityPolicy as _Durability
                    # 깊이는 영상보다 먼저, 같은 header로 보낸다. Jetson 물체 노드가 같은 source:stamp로 짝짓는다.
                    depth_pub = node.create_publisher(CompressedImage, prefix+'/depth/compressed',
                                                      QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE))
                    info_pub = node.create_publisher(CameraInfo, prefix+'/camera_info',
                                                     QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                                                durability=_Durability.TRANSIENT_LOCAL))
                    depth_slop_ns = int(self.config['ipc'].get('depth_slop_ms', 15)*1e6)
                    info_sent = {'k': None}
                registry_path = self.config['ipc'].get('registry_path')
                if registry_path:
                    from rclpy.qos import DurabilityPolicy as _Durability2
                    # amr 갤러리 폴더를 직접 보고 바뀌면 묶음을 다시 보낸다(늦게 켜진 Jetson도 받게 latched).
                    registry_pub = node.create_publisher(String, prefix+'/registry',
                                                         QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                                                    durability=_Durability2.TRANSIENT_LOCAL))
                    def check_registry():
                        try:
                            version = registry_version(registry_path)
                            if version == self.registry['version']:
                                return
                            data = json.dumps(registry_package(registry_path), ensure_ascii=False)
                            registry_pub.publish(String(data=data))
                            self.registry.update(version=version, sent=self.registry['sent']+1, bytes=len(data), error=None)
                            print(f'REGISTRY gallery_version={version} bytes={len(data)}', flush=True)
                        except Exception as exc:  # 등록 도중 등으로 읽기 실패 시 이전 묶음을 유지하고 다음에 다시 본다
                            error = f'{type(exc).__name__}: {exc}'
                            if error != self.registry['error']:
                                # 기본 경로(amr과 같은 갤러리)가 없는 장비도 있다. 이름 없이 계속 동작한다.
                                print(f'REGISTRY 읽기 실패(등록 이름 없이 동작): {error}', flush=True)
                            self.registry['error'] = error
                    check_registry()
                    node.create_timer(float(self.config['ipc'].get('registry_check_s', 2.0)), check_registry)
                def send_depth(stamp, frame, header):
                    depth, info = self.camera.depth_for(stamp, depth_slop_ns)
                    ratio = send_ratio(frame)
                    if info is not None:
                        scaled = scale_camera_info(info, ratio, self.source)
                        if list(scaled.k) != info_sent['k']:
                            info_pub.publish(scaled)
                            info_sent['k'] = list(scaled.k)
                    if depth is None:
                        self.depth_missing += 1
                        return False
                    dmsg = CompressedImage()
                    dmsg.header = header
                    dmsg.format = '16UC1; compressedDepth png'
                    dmsg.data = encode_depth(depth, ratio)
                    record_state['depth'] = dmsg.data
                    depth_pub.publish(dmsg)
                    self.depth_sent += 1
                    return True
                # record_enable: 보낸 영상·깊이·amr 박스·바닥은 record_hz로, Jetson 물체 결과는 전부 결과 폴더 record/에 저장한다.
                record_dir = None
                record_state = {'depth': None, 'next': 0.0}
                if self.config['ipc'].get('record_enable'):
                    record_dir = self.output/'record'
                    record_dir.mkdir(parents=True, exist_ok=True)
                    record_period = 1/float(self.config['ipc'].get('record_hz', 1.0))
                    objects_log = (record_dir/'objects.jsonl').open('a', buffering=1)
                # Jetson 물체 결과: 화면 표시용 최신값 보관, record_enable이면 전부 기록.
                from diagnostic_msgs.msg import DiagnosticArray
                from vision_msgs.msg import Detection2DArray as _Objects
                def on_objects(msg):
                    self.rates['objects'].tick()
                    stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
                    items = detections_json(msg)
                    now = time.monotonic()
                    sent = self.sent_frames.get(f'{self.source}:{stamp}')
                    with self.lock:
                        self.objects = dict(at=now, items=items, delay_ms=(now-sent['captured_monotonic'])*1000 if sent else None)
                    if sent:
                        self.box_delays['objects'].append((now-sent['captured_monotonic'])*1000)
                    if record_dir is not None:
                        objects_log.write(json.dumps(dict(stamp_ns=stamp, received_monotonic=now, objects=items), ensure_ascii=False)+'\n')
                        self.record['objects'] += 1
                def on_diagnostics(msg):
                    for st in msg.status:
                        if st.name == 'jetson_objects':
                            with self.lock:
                                self.jetson = {kv.key: kv.value for kv in st.values}
                node.create_subscription(_Objects, prefix+'/objects', on_objects, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
                node.create_subscription(DiagnosticArray, '/diagnostics', on_diagnostics, 10)
                def send_frame(seq, captured, stamp, frame, det_msg=None):
                    raw = encode_image(frame)
                    record_state['depth'] = None
                    msg = CompressedImage()
                    msg.header.frame_id = self.source
                    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
                    msg.format = 'bgr8; png compressed bgr8'
                    msg.data = raw
                    has_depth = send_depth(stamp, frame, msg.header) if depth_on else None
                    key = f'{self.source}:{stamp}'
                    self.sent_pngs[stamp] = bytes(raw)
                    while len(self.sent_pngs) > 40:
                        self.sent_pngs.popitem(last=False)
                    self.sent_frames[key] = dict(frame_index=seq, stamp_ns=stamp,
                        captured_monotonic=captured, published_monotonic=time.monotonic(), input_sha256=hashlib.sha256(raw).hexdigest(),
                        detections=len(det_msg.detections) if det_msg is not None else None, depth=has_depth)
                    # 사용하지 않은 프레임의 작은 메타데이터만 최대 60초/300개 보존한다.
                    while self.sent_frames and (len(self.sent_frames)>300 or time.monotonic()-next(iter(self.sent_frames.values()))['published_monotonic']>60):
                        self.sent_frames.popitem(last=False)
                    if det_msg is not None:
                        # 박스를 먼저 보낸다. Jetson은 같은 source:stamp의 영상과 짝짓는다.
                        ratio = send_ratio(frame)
                        out = Detection2DArray()
                        out.header = msg.header
                        for d in det_msg.detections:
                            item = Detection2D()
                            item.header = msg.header
                            item.id = d.id
                            item.results = d.results
                            (item.bbox.center.position.x, item.bbox.center.position.y,
                             item.bbox.size_x, item.bbox.size_y) = scale_box(d.bbox.center.position.x, d.bbox.center.position.y,
                                                                             d.bbox.size_x, d.bbox.size_y, ratio)
                            out.detections.append(item)
                        det_pub.publish(out)
                        det_stamp = det_msg.header.stamp.sec*1_000_000_000 + det_msg.header.stamp.nanosec
                        walls = pending_walls.get(det_stamp) if latest_boxes else pending_walls.pop(stamp, None)
                        if walls is not None:
                            walls.header = msg.header
                            for w in walls.detections:
                                w.header = msg.header
                            walls_pub.publish(walls)
                            self.walls_relayed += 1
                        if labels_pub is not None:
                            labels = pending_labels.get(det_stamp) if latest_boxes else pending_labels.pop(stamp, None)
                            if labels is not None:
                                labels.header = msg.header
                                labels_pub.publish(labels)
                                self.labels_relayed += 1
                    pub.publish(msg)
                    self.last_sent_seq = seq
                    self.sent += 1
                    self.rates['send'].tick()
                    if record_dir is not None and time.monotonic() >= record_state['next']:
                        # 전송 주기에 밀려 간격이 늘어나지 않게 예정 시각 기준으로 다음 시각을 잡는다.
                        record_state['next'] = max(record_state['next']+record_period, time.monotonic()+record_period/2)
                        (record_dir/f'{stamp}_image.png').write_bytes(bytes(raw))
                        if record_state['depth'] is not None:
                            # compressedDepth 머리말 12바이트를 뺀 16비트 PNG(mm)
                            (record_dir/f'{stamp}_depth.png').write_bytes(bytes(record_state['depth'])[12:])
                        (record_dir/f'{stamp}_meta.json').write_text(json.dumps(dict(stamp_ns=stamp, frame_index=seq,
                            box_stamp_ns=det_stamp if det_msg is not None else None,
                            camera_k=info_sent['k'] if depth_on else None, floor=self.floor_snapshot()[1],
                            detections=detections_json(out) if det_msg is not None else None), ensure_ascii=False))
                        self.record['frames'] += 1
                def publish_latest():
                    if pub.get_subscription_count() == 0:
                        return
                    if detections_on:
                        now = time.monotonic()
                        frames = [f for f in self.camera.recent_frames() if now-f[1] <= 1]
                        if latest_boxes and depth_on:  # 최신 컬러의 깊이가 아직 안 왔으면 깊이가 있는 프레임까지 내려간다
                            frames = [f for f in frames if self.camera.depth_for(f[2], depth_slop_ns)[0] is not None]
                        action, frame, det_msg = pairer.choose(frames, pending, self.last_sent_stamp, now)
                        if action == 'wait':
                            return
                        if det_msg is not None and not latest_boxes:
                            for stamp in [s for s in pending if s <= frame[2]]:
                                pending.pop(stamp)
                        self.last_sent_stamp = frame[2]
                        send_frame(*frame, det_msg)
                        return
                    packet, error, _ = self.camera.snapshot()
                    if error or packet is None or packet[0] == self.last_sent_seq or time.monotonic()-packet[1] > 1:
                        return
                    send_frame(*packet)
                node.create_timer(1/self.config['ipc']['send_fps'], publish_latest)
                while not self.stop.is_set():
                    rclpy.spin_once(node, timeout_sec=.05)
        except Exception as exc:
            with self.lock:
                self.error = f'{type(exc).__name__}: {exc}'
            print(self.error, flush=True)
            self.stop.set()
        finally:
            if node:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


def show_window(args, camera, link, stop, settings):
    """원본 영상 옆에 결과를 표시하고 과거 결과는 경과 시간과 함께 구분한다."""
    import tkinter as tk
    from tkinter import ttk
    import cv2
    from PIL import Image, ImageDraw, ImageTk
    root = tk.Tk()
    root.title('Gemini 335L | 영상 및 VLM 결과')
    root.configure(bg='white')
    root.protocol('WM_DELETE_WINDOW', stop.set)
    root.bind('<Escape>', lambda e: stop.set())
    root.option_add('*Font', ('Noto Sans CJK KR', 11))
    body = tk.Frame(root, bg='white', padx=10, pady=10)
    body.pack(fill='both', expand=True)
    left = tk.Frame(body, bg='white')
    left.pack(side='left', fill='both', expand=True)
    display_width = min(settings['ipc']['display_width'], max(480,root.winfo_screenwidth()-370))
    video_box=tk.Frame(left,bg='#eeeeee',width=display_width,height=round(display_width*settings['camera']['height']/settings['camera']['width']))
    video_box.pack()
    video_box.pack_propagate(False)
    view = tk.Label(video_box,bg='#eeeeee',fg='black',text='카메라 연결 대기',bd=0)
    view.pack(fill='both',expand=True)
    # 화면 보기 선택(그리기만 바뀌고 전송·처리는 그대로)
    toggles = tk.Frame(left,bg='white')
    toggles.pack(fill='x',pady=(6,0))
    # 3m 밖(F)은 11/10부터 기본으로 켬: 물체 노드가 5m까지 계산하고 A2로 박스가 줄어 다 보여도 복잡하지 않다. 3m 밖 박스는 가는 선.
    # 11/18 화면 정리: 기본은 상자(3D)·이름·분할 색칠·바닥·벽(사용자 요청). 통로·깊이·지나온 선은 키로 켠다. S = 지금 화면·결과 저장.
    show_boxes, show_names, show_region, show_path, show_depth, show_far, show_3d, show_seg, show_trails, show_cats = (
        tk.BooleanVar(value=v) for v in (True,True,True,False,False,True,True,True,False,True))
    view_vars = dict(boxes=show_boxes, names=show_names, region=show_region, path=show_path, depth=show_depth, far=show_far,
                     box3d=show_3d, segment=show_seg, trails=show_trails, cats=show_cats)
    for text,var in (('박스(B)',show_boxes),('3D(O)',show_3d),('분할(L)',show_seg),('이름(N)',show_names),('2B(C)',show_cats),('3m 밖(F)',show_far),
                     ('바닥·벽(W)',show_region),('통로(P)',show_path),('깊이(D)',show_depth),('지나온 선(T)',show_trails)):
        tk.Checkbutton(toggles,text=text,variable=var,bg='white',fg='black',selectcolor='white',activebackground='white',bd=0).pack(side='left',padx=(0,8))
    save_request = []
    def on_key(event):
        from src import ipc_view as view
        name = view.view_key(event.char)
        if name == 'save':
            save_request.append(time.time())
        elif name:
            view_vars[name].set(not view_vars[name].get())
    root.bind('<Key>', on_key)
    camera_text = tk.Label(left,bg='white',fg='black',anchor='w')
    camera_text.pack(fill='x',pady=(6,0))
    right=tk.Frame(body,bg='white')
    right.pack(side='right',fill='both',padx=(16,0))
    information=tk.Text(right,width=30,height=26,bg='white',fg='black',bd=0,
                        highlightthickness=0,wrap='word',state='disabled',cursor='arrow')
    information.pack(fill='both',expand=True,pady=(0,12))
    for tag, opts in dict(red=dict(foreground='#c00000'), orange=dict(foreground='#c07000'), green=dict(foreground='#007a3d'),
                          dim=dict(foreground='#666666', font=('Noto Sans CJK KR', 9)),
                          title=dict(font=('Noto Sans CJK KR', 11, 'bold'))).items():
        information.tag_configure(tag, **opts)
    for tag, color in (('big_red', '#c00000'), ('big_orange', '#c07000'), ('big_green', '#007a3d'), ('big_dim', '#666666')):
        information.tag_configure(tag, foreground=color, font=('Noto Sans CJK KR', 14, 'bold'))
    ttk.Button(right, text='종료', command=stop.set).pack(side='bottom',fill='x')
    started = time.monotonic()
    shown = -1
    captured_snapshot = False
    show_corridor = settings['ipc'].get('show_corridor', True)
    floor_stale_s = settings['ipc'].get('floor_plane_stale_s', 5.0)
    if show_corridor:
        from src.corridor import corridor_polygon, draw_corridor, valid_plane
    from src import ipc_view
    label_font, korean = ipc_view.load_font(14)
    objects_stale_s = settings['ipc'].get('objects_stale_s', 1.0)
    ipc_objects = settings['ipc'].get('objects_source', 'depth') == 'ipc'  # amr 박스(깊이 물체·등록 이름 포함)만 그림
    send_width = 512.0  # 물체 좌표 기준(전송 영상 너비)
    trails = ipc_view.Trails()
    cat_cache = {}  # 번호 → (2B 분류 글자, 받은 시각). 화면 글씨용
    cat_seen_s = settings['ipc'].get('category_show_s', 5.0)
    # display_sync amr(11/17, amr 창과 같은 방식): amr 결과가 올 때마다 그 결과의 촬영 시각(header.stamp) 사진에 그 결과를 그린다.
    # amr 결과가 sync_stale_s 넘게 없으면 최신 사진만 보이고 'amr 결과 없음'을 표시한다.
    display_sync = (settings['ipc'].get('display_sync', 'amr') == 'amr' and isinstance(camera, RosCamera)
                    and bool(settings['ipc'].get('detections_enable')))
    sync_stale_s = settings['ipc'].get('display_sync_stale_s', 1.0)
    sync_slop_ns = int(settings['ipc'].get('display_sync_slop_ms', 50)*1e6)
    sync_note = None  # 화면에 쓸 상태 글자(amr 결과 없음 등)
    region_cache = {'at': 0., 'masks': None}
    region_period_s = settings['ipc'].get('region_period_s', 0.2)  # 바닥·벽 영역은 초당 5번만 다시 계산
    walls_stale_s = settings['ipc'].get('walls_stale_s', 1.5)
    panel_at = 0.
    tick_errors = {}
    KIND_KO = {'blocked': '막힘', 'still_blocked': '계속 막힘', 'cleared': '막힘 해제', 'blocked_detail': '막힘 설명', 'abnormal': '이상(4B)'}
    def panel_vlm_path(now, result, has_states, connection):
        """vlm_path 오른쪽 패널(11/18 정리): 앞길 → 최근 이벤트(ACS) → 4B → 물체 → 시스템. [(글자, 태그)]."""
        out = []
        stale = settings['ipc']['stale_seconds']
        blk = link.block_snapshot()
        item = blk['item'] if blk['item'] is not None and now-blk['at'] <= stale else None
        state = (item or {}).get('state')
        if item is None:
            out.append(('앞길: 판정 없음 (amr 막힘 판정 안 옴)', 'big_dim'))
        elif state in ('blocked', 'caution'):
            out.append(('앞길 ' + ipc_view.block_text(item), 'big_red' if state == 'blocked' else 'big_orange'))
        else:
            out.append(('앞길: 비어 있음', 'big_green'))
        amr_st, acs_st, events = link.panel_snapshot()
        acs_on = now-acs_st[0] <= 3
        sent_keys = set(acs_st[1].get('recent') or []) if acs_on else set()
        out += [('', None), ('최근 이벤트', 'title')]
        for at, kind_, key, text, ko in events[:4]:
            mark = ('  ACS ✓' if key in sent_keys else '  ACS 대기') if acs_on else ''
            # 번역이 오면 한국어(글자 폭이 커서 20자), 아니면 영어 28자
            shown = ko[:20] if ko else text[:28]
            out.append((f"  {time.strftime('%H:%M:%S', time.localtime(at))} {KIND_KO.get(kind_, kind_)} {shown}{mark}",
                        'red' if kind_ in ('blocked', 'abnormal') else None))
        if not events:
            out.append(('  없음', 'dim'))
        sit = link.situation_snapshot()
        out += [('', None), ('상황 판단 (4B)', 'title')]
        sit_item = sit['item']
        if sit_item is None:
            out.append(('  ' + {'loading': '모델 준비 중', 'ready': '첫 판단 대기', 'busy': '판단 중'}.get(sit['status'].get('state'), '연결 대기'), 'dim'))
        else:
            answer = sit_item.get('answer') or {}
            abnormal = sit_item.get('status') == 'abnormal'
            shot = (sit_item.get('stamps_ns') or [0])[-1]
            age = time.time_ns()/1e9-shot/1e9 if shot else None
            when = f'촬영 {age:.1f}초 전' if age is not None and 0 <= age < 600 else f"{now-sit_item['received_monotonic']:.0f}초 전"
            verdict = '이상' if abnormal else '정상' if sit_item.get('status') == 'normal' else '판단 실패'
            out.append((f'  {verdict} ({when})', 'red' if abnormal else 'green'))
            for key in ('see', 'situation'):
                text = link.situation_text(sit_item, key) if answer.get(key) else None
                if text:
                    out.append((f'  {text}', None))
        amr_at, _, amr_items = link.amr_frame()
        objects_at, objects_now, _, jetson = link.objects_snapshot()
        named = {n['id']: CATEGORY_LABELS[n['category']] for n in ((result or {}).get('amr_queries') or {}).get('named') or []
                 if has_states and n.get('category') in CATEGORY_LABELS}
        if amr_items is not None and now-amr_at <= objects_stale_s:
            src_w = float((getattr(camera, 'actual', None) or {}).get('width') or 640)
            items = ipc_view.rescale(amr_items, send_width/src_w)
        else:
            items = objects_now if objects_now is not None and now-objects_at <= objects_stale_s else None
        if items is not None:
            rows, total = ipc_view.object_rows(items, send_width, limit=4, categories=named)
            out += [('', None), (f'물체 (가까운 순, 전체 {total}개)', 'title')] + [(f'  {r}', None) for r in rows]
        out.append(('', None))
        # 시스템 세 줄: Jetson / 지연 / ACS (작은 회색 글씨)
        jet = [f'Jetson {connection}', '기록 중' if settings['ipc'].get('record_enable') else None]
        if jetson:
            jet += [f"GPU {jetson['gpu_pct']}%" if 'gpu_pct' in jetson else None, f"{jetson['temp_c']}°C" if 'temp_c' in jetson else None]
        out.append((' · '.join(x for x in jet if x), 'dim'))
        fields = amr_st[1] if now-amr_st[0] <= 3 else {}
        shown_ms = list(link.box_delays['display'])[-30:]
        _, _, yolo_delay = link.amr_snapshot()
        delays = [f"amr {float(fields.get('processing_ms') or 0):.0f}" if fields else None,
                  f'촬영→YOLO {yolo_delay:.0f}' if yolo_delay is not None else None,
                  f'→화면 {sorted(shown_ms)[len(shown_ms)//2]:.0f}' if shown_ms else None,
                  f"→2B {result['frame_to_output_ms']:.0f}" if result and result.get('frame_to_output_ms') else None]
        out.append((' · '.join(d for d in delays if d) + ' ms', 'dim'))
        if fields.get('level', 0) and fields.get('message'):
            out.append((f"amr 경고: {fields['message']}", 'orange'))
        st = acs_st[1]
        if not acs_on:
            out.append(('ACS 전달 꺼짐', 'dim'))
        elif st.get('connected'):
            out.append((f"ACS 연결됨 · 보냄 {st.get('sent', 0)}", 'dim'))
        else:
            out.append((f"ACS 끊김 {st.get('failing_s', 0):.0f}초 · 쌓인 {st.get('pending', 0)}건", 'red'))
        return out
    def tick():
        # 화면 한 번 그리기에서 예외가 나도 다음 그리기를 다시 예약한다(같은 예외 출력은 10초에 한 번).
        try:
            if draw():
                return
        except Exception as exc:
            key, now = type(exc).__name__, time.monotonic()
            if now - tick_errors.get(key, -1e9) >= 10:
                tick_errors[key] = now
                print(f'화면 갱신 오류: {type(exc).__name__}: {exc}', flush=True)
        root.after(5, tick)  # 새 amr 결과를 늦어도 5 ms 안에 그림(11/18 지연 측정: 15 ms면 화면이 amr 창보다 늦음)
    def draw():
        """화면 한 번 그리기. 종료했으면 True."""
        nonlocal shown, captured_snapshot, panel_at, sync_note
        now = time.monotonic()
        if stop.is_set() or (args.duration and now-started >= args.duration):
            stop.set()
            root.destroy()
            return True
        packet, camera_error, fps = camera.snapshot()
        camera_ok = packet is not None and camera_error is None and now-packet[1] < 1
        synced = None  # display_sync: 그릴 amr 박스(같은 촬영 시각 사진을 찾았을 때)
        sync_stamp = None
        if display_sync and packet is not None:
            amr_at, amr_stamp, amr_items = link.amr_frame(prefer_3d=show_boxes.get() and show_3d.get())
            if amr_items is not None and amr_stamp and now-amr_at <= sync_stale_s:
                frame = min(camera.recent_frames(), key=lambda f: abs(f[2]-amr_stamp), default=None)
                if frame is not None and abs(frame[2]-amr_stamp) <= sync_slop_ns:
                    packet, synced, sync_note, sync_stamp = frame, amr_items, None, amr_stamp
                else:
                    sync_note = 'amr 결과와 같은 시각 영상 없음'
                    if isinstance(shown, tuple) and shown[0] == packet[0]:
                        packet = None  # 이미 그린 최신 사진은 다시 그리지 않음
            else:
                sync_note = 'amr 결과 없음'
        # amr은 칸 번호 영상·3D 상자를 detections보다 조금 늦게 낼 수 있다. 같은 사진이라도 이것들이 새로 오면 다시 그린다.
        boxes3d, grid = link.view3d(sync_stamp) if synced is not None else (None, None)
        frame_key = (packet[0], boxes3d is not None, grid is not None) if packet is not None else None
        if packet is not None and shown != frame_key:
            render_started = time.perf_counter()
            first_draw = not (isinstance(shown, tuple) and shown[0] == frame_key[0])  # 같은 사진을 다시 그리는 게 아님
            shown = frame_key
            h,w = packet[3].shape[:2]
            width = display_width
            video_box.configure(height=round(h*width/w))
            picture = cv2.resize(packet[3],(width,round(h*width/w)),interpolation=cv2.INTER_LINEAR)
            depth_now = None
            if (show_depth.get() or show_region.get()) and isinstance(camera, RosCamera):
                depth_now, _ = camera.depth_for(packet[2], 50_000_000)
            if show_region.get():
                floor_at, floor = link.floor_snapshot()
                if now-region_cache['at'] >= region_period_s and depth_now is not None and floor is not None and now-floor_at <= floor_stale_s:
                    walls_at, walls = link.walls_snapshot()
                    region_cache.update(at=now, masks=ipc_view.region_masks(depth_now, floor, walls if now-walls_at <= walls_stale_s else []))
                if region_cache['masks'] is not None and now-region_cache['at'] <= 1.0:
                    picture = ipc_view.region_blend(picture, *region_cache['masks'])
            if show_depth.get() and depth_now is not None:
                picture = ipc_view.depth_blend(picture, depth_now)
            if show_corridor and show_path.get():
                floor_at, floor = link.floor_snapshot()
                if floor is not None and now-floor_at <= floor_stale_s and valid_plane(floor):
                    # Jetson이 VLM에 보내는 것과 같은 통로(src/corridor.py)를 같은 바닥 평면으로 화면에 겹친다.
                    picture = draw_corridor(picture, corridor_polygon(floor['camera_k'], floor), width/float(floor['image_width']))
            objects_at, objects_now, _, _ = link.objects_snapshot()
            # amr YOLO 박스(사람·차량 등)는 amr 결과가 오는 대로 바로 그리고, Jetson 결과에서는 깊이 물체·등록 이름만 그린다.
            # amr 박스가 없으면(detections 꺼짐·끊김) 예전처럼 Jetson 결과 전부를 그린다. 좌표는 전송 영상(512) 기준으로 맞춘다.
            amr_at, amr_now, _ = link.amr_snapshot()
            yolo_fresh = amr_now is not None and now-amr_at <= objects_stale_s
            if display_sync:
                # 같은 시각 사진이면 그 amr 결과만, 아니면(결과 없음) 상자를 그리지 않는다. Jetson 결과는 amr 결과에 이미 반영돼 있다.
                amr_now, yolo_fresh = synced, synced is not None
                objects_now = None
            yolo = ipc_view.rescale(amr_now, send_width/w) if yolo_fresh else None
            # 2B 분류(11/20): 최근 2B 결과의 named(확정)·uncertain(보류, ?)을 번호별로 cat_seen초 동안 상자 글씨에 붙인다.
            result_now = link.snapshot()[0]
            entry_now = (result_now or {}).get('amr_queries') or {}
            if result_now and result_now.get('frame_index') != cat_cache.get('_frame'):
                cat_cache['_frame'] = result_now.get('frame_index')
                for n in entry_now.get('named') or []:
                    cat_cache[n['id']] = (n['category'], now)
                for u in entry_now.get('uncertain') or []:
                    cat_cache[u['id']] = (f"{u.get('top')}?", now)
            cats = {k_: v[0] for k_, v in cat_cache.items() if k_ != '_frame' and now-v[1] <= cat_seen_s} if show_cats.get() else None
            trails.update(yolo if yolo_fresh else objects_now, amr_at if yolo_fresh else objects_at)
            depth_only = None
            if show_boxes.get() and objects_now and now-objects_at <= objects_stale_s and not (ipc_objects and yolo_fresh):
                depth_only = [o for o in objects_now if not ipc_view.is_yolo(o['class_id'], o.get('id'))] if yolo_fresh else objects_now
            k_info = getattr(camera, 'info', None)
            blk = link.block_snapshot()
            # 깊이 막힘 대상: 의심은 노랑, 막힘은 빨강 굵은 상자
            block_now = (blk['item'] if show_boxes.get() and blk['item'] and now-blk['at'] <= objects_stale_s
                         and blk['item'].get('state') in ('caution', 'suspect', 'blocked') else None)
            # 분할 색칠(amr 칸 번호로 물체 영역을 종류 색) → 지나온 선 → 깊이 물체 → amr 상자(3D 또는 사각형) → 막힘 상자.
            # ACS 후처리 사진(Link.event_picture)도 같은 ipc_view.render_scene으로 그린다(11/20, 바닥·벽만 뺌).
            shown_image = ipc_view.render_scene(
                picture, objects=yolo if show_boxes.get() and yolo_fresh else None, scale2d=width/send_width, font=label_font,
                korean=korean, names=show_names.get(), far=show_far.get(), segment=show_boxes.get() and show_seg.get(),
                box3d=show_3d.get(), seg_objects=synced, grid=grid, boxes3d=boxes3d,
                k=list(k_info.k) if k_info is not None else None, scale3d=width/w, cats=cats, depth_objects=depth_only,
                trails=trails if show_boxes.get() and show_trails.get() else None, block_item=block_now)
            if display_sync and sync_note:
                ImageDraw.Draw(shown_image).text((8, 6), sync_note, fill=(255, 220, 0), font=label_font, stroke_width=2, stroke_fill=(0, 0, 0))
            view.image = ImageTk.PhotoImage(shown_image)
            view.configure(image=view.image, width=0, height=0, text='')
            link.rates['display'].tick()
            if synced is not None:
                # 촬영 → 화면(ms, 그 사진이 처음 뜬 때만). amr 창(장면 처리 끝에 그림)과 비교하는 값. render = 한 장 그리는 데 든 시간.
                if first_draw:
                    link.box_delays['display'].append((time.time_ns()-packet[2])/1e6)
                link.box_delays['render'].append((time.perf_counter()-render_started)*1000)
            if save_request:
                save_request.clear()
                folder = args.output_dir/'snapshots'
                folder.mkdir(exist_ok=True)
                name = f"{datetime.now().strftime('%H%M%S_%f')}_{packet[2]}"
                shown_image.save(folder/f'{name}.png')
                cv2.imwrite(str(folder/f'{name}_raw.png'), packet[3])
                (folder/f'{name}.json').write_text(json.dumps(dict(stamp_ns=packet[2], synced=synced is not None, objects=synced or yolo or [],
                    block=link.block_snapshot().get('item')), ensure_ascii=False, default=str), encoding='utf-8')
                print(f'화면 저장: {folder/name}.png', flush=True)
        elif packet is None and shown == -1:
            view.configure(text='카메라 연결 대기')
        # 글자 패널은 초당 4번만 다시 쓴다(매번 쓰면 영상 갱신이 초당 9번까지 떨어짐).
        if now-panel_at < 0.25:
            return False
        panel_at = now
        rates = link.rates
        camera_text.configure(text=(f"초당 처리: 카메라 {fps:.0f}  화면 {rates['display'].value():.0f}  amr {rates['amr'].value():.1f}  전송 {rates['send'].value():.1f}  "
                                    f"물체 {rates['objects'].value():.1f}  VLM {rates['vlm'].value():.1f}" if camera_ok else (camera_error or '카메라 프레임 수신 지연')))
        result,status,status_at,error = link.snapshot()
        online = now-status_at < settings['ipc']['stale_seconds']
        state = status.get('state','waiting')
        state_text = {'waiting':'연결 대기','loading':'모델 준비 중','busy':'추론 중','ready':'추론 준비 완료','error':'오류','stopped':'종료'}
        connection=error or (state_text.get(state,state) if online else '연결 대기 / 끊김')
        mode = (result or status).get('output_mode','states')
        has_states = bool(result and mode != 'sentence' and (result['success'] or result.get('state_success')))
        done = bool(result and (result['success'] or has_states))
        valid = bool(done and camera_ok and online and state in ('ready','busy') and now-result['captured_monotonic'] <= settings['ipc']['stale_seconds'])
        lines=[f'Jetson: {connection}']
        if settings['ipc'].get('record_enable'):
            lines.append('기록 중')
        shot_age = f" (촬영 {now-result['captured_monotonic']:.1f}초 전 사진)" if result and result.get('captured_monotonic') else ''
        lines.extend(['', ('분석 결과' if valid else '분석 결과 (현재 판단 아님)')+shot_age])
        query_set = (result or status).get('query_set')
        v1 = query_set == 'vlm_amr_v1'
        if query_set == 'vlm_path':
            entry = result.get('amr_queries') if has_states else None
            if not entry or entry['path'] is not None:
                lines.append(f"경로: {LABELS[entry['path']] if entry else '—'}")
            for n in (entry or {}).get('named', []):
                lines.append(f"물체: {CATEGORY_LABELS[n['category']]}로 보임 {n['distance_m']:.1f}m")
        elif query_set == 'vlm_amr_v2':
            entry = result.get('amr_queries') if has_states else None
            p = (entry or {}).get('person_in_path', {})
            lines.extend([f"경로: {LABELS[entry['path']] if entry else '—'}",
                          '경로 안 사람: ' + ('—' if not entry else
                                         {'yes': '있음', 'no': '없음'}[p['in_path']] if p.get('status') == 'ok'
                                         else '판단 안 함 (amr 바닥 정보 미수신)')])
            floor_at, floor = link.floor_snapshot()
            lines.append('통로 표시: ' + (f"바닥 {floor.get('source', '?')} ({now-floor_at:.1f}초 전)"
                                       if floor is not None and now-floor_at <= floor_stale_s else '바닥 정보 없음'))
        elif v1:
            entry = result.get('amr_queries') if has_states else None
            person = (entry or {}).get('person', {})
            if not entry:
                person_text = '—'
            elif person.get('status') == 'ok':
                person_text = f"{PERSON_LABELS[person['answer']]} ({person['position_phrase']})"
            else:
                person_text = PERSON_STATUS_LABELS[person['status']]
            lines.extend([f"경로: {LABELS[entry['path']] if entry else '—'}",
                          f"바닥 위험물: {FLOOR_LABELS[entry['floor_hazard']] if entry else '—'}",
                          f'가까운 사람: {person_text}'])
            if entry and entry['detections_status'] == 'ok':
                lines.append(f"amr 탐지 사람: {entry['persons_detected']}명")
        elif mode != 'sentence':
            for field,name in [('people','사람'),('equipment','운반장비'),('path','경로')]:
                value=LABELS.get(result['states'][field],'—') if has_states else '—'
                lines.append(f'{name}: {value}')
        if mode != 'states':
            if result and result['success']:
                text = result['description'] if mode == 'sentence' else result['summary']
            else:
                text = '생성 실패' if has_states else '—'
            lines.extend(['',f'설명: {text}'])
        sit = link.situation_snapshot()
        if now-sit['status_at'] < settings['ipc']['stale_seconds'] or sit['item']:
            item = sit['item']
            lines.extend(['', '상황 판단 (4B, {:.0f}초 간격)'.format(sit['status'].get('interval_s', 3))])
            if item is None:
                lines.append('  ' + {'loading': '모델 준비 중', 'ready': '첫 판단 대기', 'busy': '판단 중'}.get(sit['status'].get('state'), '연결 대기'))
            else:
                answer = item.get('answer') or {}
                verdict = {'abnormal': '이상', 'normal': '정상'}.get(item.get('status'), '판단 실패')
                shot = (item.get('stamps_ns') or [0])[-1]
                age = time.time_ns()/1e9-shot/1e9 if shot else None
                lines.append(f"  {verdict} (촬영 {age:.1f}초 전 사진, 추론 {item.get('inference_ms', 0)/1000:.1f}초)" if age is not None and 0 <= age < 600
                             else f"  {verdict} ({now-item['received_monotonic']:.0f}초 전, {item.get('inference_ms', 0)/1000:.1f}초)")
                if answer.get('situation'):
                    lines.append(f"  {link.situation_text(item, 'situation')}")
            if sit['events']:
                lines.append(f"  이벤트 {sit['events']}건, 마지막 {now-sit['last_event']['at']:.0f}초 전")
        blk = link.block_snapshot()
        if blk['item'] is not None and now-blk['at'] <= settings['ipc']['stale_seconds']:
            lines.extend(['', '앞길 막힘: ' + ipc_view.block_text(blk['item'])])
            if blk['events']:
                lines.append(f"  막힘 이벤트 {blk['events']}건, 마지막 {now-blk['last_event']['at']:.0f}초 전 ({blk['last_event']['kind']})")
        objects_at, objects_now, objects_delay, jetson = link.objects_snapshot()
        if objects_now is not None and now-objects_at <= objects_stale_s:
            rows, total = ipc_view.object_rows(objects_now, send_width, limit=6)
            lines.extend(['', f'물체 (가까운 순, 전체 {total}개)']+[f'  {row}' for row in rows])
            if total > len(rows):
                lines.append(f'  외 {total-len(rows)}개')
        elif result and result.get('object_context'):
            context = result['object_context']
            registered = sum(o['class_id'].startswith('registered:') for o in context['objects'])
            lines.extend(['', f"물체 정보: {len(context['objects'])}개 (등록 {registered})" if context['status'] == 'ok'
                          else '물체 정보: 없음 (amr 결과 미수신)'])
        lines.append('')
        _, _, yolo_delay = link.amr_snapshot()
        if yolo_delay is not None:
            lines.append(f'수집 → YOLO: {yolo_delay:.0f} ms')
        if objects_delay is not None:
            lines.append(f'수집 → 물체: {objects_delay:.0f} ms')
        if jetson:
            load = ' / '.join(t for t in (f"GPU {jetson['gpu_pct']}%" if 'gpu_pct' in jetson else None,
                                          f"온도 {jetson['temp_c']}°C" if 'temp_c' in jetson else None) if t)
            if load:
                lines.append(f'Jetson {load}')
            if jetson.get('gallery_objects') not in (None, '0'):
                lines.append(f"갤러리: {jetson['gallery_objects']}종 {jetson.get('gallery_photos', '?')}장")
        if result:
            age = now-result['captured_monotonic']
            if done:
                lines.append(f"추론 시간: {result['inference_ms']:.0f} ms")
                if mode == 'append_summary':
                    lines.append(f"  상태 {result['state_inference_ms']:.0f} / summary {result['summary_inference_ms']:.0f} ms")
                lines.extend([f"수집 → 결과: {result['frame_to_output_ms']:.0f} ms",
                              f"결과 경과: {age:.1f}초",f"분석 프레임: {result['frame_index']}"])
                if not valid:
                    lines.extend(['','이전 결과입니다. 현재 판단에 사용하지 마세요.'])
            else:
                lines.extend(['추론 실패',result.get('error','오류')])
        else:
            lines.append('첫 추론 결과 대기 중')
        lines.extend(['',f'송신: {link.sent} / 수신: {link.received}',
                      f"설정: {PATH_NAME if query_set == 'vlm_path' else V2_NAME if query_set == 'vlm_amr_v2' else V1_NAME if v1 else MODE_NAMES[mode]}"])
        information.configure(state='normal')
        information.delete('1.0','end')
        if query_set == 'vlm_path':
            for text, tag in panel_vlm_path(now, result, has_states, connection):
                information.insert('end', text+'\n', (tag,) if tag else ())
        else:
            information.insert('1.0','\n'.join(lines))
        information.configure(state='disabled')
        if args.snapshot and not captured_snapshot and valid:
            try:
                root.update_idletasks()
                # WSLg는 루트 화면 캡처를 지원하지 않으므로 앱 X11 창만 읽는다.
                from Xlib import X, display
                connection_x = display.Display()
                try:
                    window_x = connection_x.create_resource_object('window',root.winfo_id())
                    width,height = root.winfo_width(),root.winfo_height()
                    pixels = window_x.get_image(0,0,width,height,X.ZPixmap,0xffffffff)
                    Image.frombytes('RGB',(width,height),pixels.data,'raw','BGRX').save(args.output_dir/'window.png')
                finally:
                    connection_x.close()
                cv2.imwrite(str(args.output_dir/'camera.png'),packet[3])
                captured_snapshot = True
            except Exception as exc:
                print(f'화면 캡처 실패: {exc}',flush=True)
                captured_snapshot = True
        return False
    root.after(0,tick)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'config/ipc_vlm.json')
    parser.add_argument('--peer',help='실행 쉘에서 사용하는 상대 IP')
    parser.add_argument('--topic-prefix',help='ROS 토픽 접두사 덮어쓰기')
    parser.add_argument('--device',help='auto 또는 /dev/v4l/by-id/... RGB 장치')
    parser.add_argument('--camera-prefix',help='camera_source ros 카메라 토픽 앞머리(기본 설정 camera.prefix = /camera, 주행 카메라 다리 노드 /ai/camera)')
    parser.add_argument('--camera-source',choices=('v4l2','ros'),
                        help='v4l2: 카메라 직접 열기, ros: 카메라 드라이버 토픽 구독')
    parser.add_argument('--detections',action='store_true',
                        help='amr /amr/vision/detections를 같은 촬영 시각 영상과 묶어 Jetson으로 보냄(camera_source ros 필요)')
    parser.add_argument('--depth',action='store_true',
                        help='컬러에 정렬된 깊이와 camera_info를 같은 stamp로 Jetson에 보냄(camera_source ros 필요, Jetson 물체 노드용)')
    parser.add_argument('--objects-source',choices=('depth','ipc'),help='depth: 깊이 물체는 Jetson 결과로 그림, ipc: amr 박스(깊이 물체·등록 이름)를 바로 그리고 칸 번호 영상을 Jetson으로 중계')
    parser.add_argument('--amr-box-mode',choices=('paired','latest'),help='paired: 같은 시각 amr 박스를 기다림, latest: 최신 사진에 가장 최근 박스를 붙여 바로 보냄')
    parser.add_argument('--display-sync',choices=('amr','latest'),
                        help='화면: amr(amr 결과와 같은 촬영 시각 사진에 그 결과를 그림, 상자가 영상과 맞고 약 0.5초 늦음) / latest(최신 사진에 가장 최근 결과)')
    parser.add_argument('--block-trigger',choices=('stop','path_block'),help='막힘 시작 신호: stop(제어 정지 완료, 기본) / path_block(amr 막힘 판정, 예전 방식)')
    parser.add_argument('--record',action='store_true',help='보낸 영상·깊이·amr 박스·바닥(ipc.record_hz, 기본 1Hz)과 Jetson 물체 결과 전부를 결과 폴더 record/에 저장')
    parser.add_argument('--registry',type=Path,
                        help='amr 등록 갤러리 폴더. 바뀌면 사진 묶음을 <prefix>/registry로 Jetson 물체 노드에 보냄')
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--duration',type=float,default=0)
    parser.add_argument('--snapshot',action='store_true',help='첫 성공 결과의 화면/원본을 로그 폴더에 한 번 저장')
    parser.add_argument('--output-dir',type=Path)
    from rclpy.utilities import remove_ros_args
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    settings = json.loads(args.config.read_text())
    if args.device:
        settings['camera']['device'] = args.device
    if args.camera_source:
        settings['camera']['source'] = args.camera_source
    settings['camera'].setdefault('source','v4l2')
    # 카메라 토픽(12/29): 앞머리 하나(launch camera_prefix > 설정 camera.prefix)로 컬러·깊이·camera_info를 정한다(camera_topics).
    # 앞머리가 없는 예전 설정은 camera.topic·depth_topic·info_topic 그대로(없으면 /camera/...).
    prefix = args.camera_prefix or settings['camera'].get('prefix')
    if prefix:
        if not prefix.startswith('/') or prefix.endswith('/') or ' ' in prefix:
            parser.error('camera_prefix는 /로 시작하고 /로 끝나지 않아야 합니다(예: /camera, /ai/camera).')
        settings['camera'].update(prefix=prefix, **camera_topics(prefix))
    settings['camera'].setdefault('topic','/camera/color/image_raw')
    if settings['camera']['source'] not in ('v4l2','ros'):
        parser.error('camera.source는 v4l2 또는 ros여야 합니다.')
    if args.detections:
        settings['ipc']['detections_enable'] = True
    if settings['ipc'].get('detections_enable') and settings['camera']['source'] != 'ros':
        parser.error('detections는 camera_source ros에서만 씁니다(amr과 같은 카메라 토픽·촬영 시각 필요).')
    if args.record:
        settings['ipc']['record_enable'] = True
    if args.registry:
        settings['ipc']['registry_path'] = str(args.registry.expanduser())
    if args.amr_box_mode:
        settings['ipc']['amr_box_mode'] = args.amr_box_mode
    if args.display_sync:
        settings['ipc']['display_sync'] = args.display_sync
    if args.block_trigger:
        settings['ipc']['block_trigger'] = args.block_trigger
    if settings['ipc'].setdefault('block_trigger','stop') not in ('stop','path_block'):
        parser.error('ipc.block_trigger는 stop 또는 path_block이어야 합니다.')
    if args.objects_source:
        settings['ipc']['objects_source'] = args.objects_source
    if args.depth:
        settings['ipc']['depth_enable'] = True
    if settings['ipc'].get('depth_enable'):
        if settings['camera']['source'] != 'ros':
            parser.error('depth는 camera_source ros에서만 씁니다(드라이버의 정렬 깊이 토픽 필요).')
        settings['camera']['depth_enable'] = True
        settings['camera'].setdefault('depth_topic', '/camera/depth/image_raw')
        settings['camera'].setdefault('info_topic', '/camera/color/camera_info')
    if args.topic_prefix:
        settings['network']['topic_prefix'] = args.topic_prefix
    if args.duration<0 or not 0<settings['ipc']['send_fps']<=30 or settings['ipc']['stale_seconds']<=0:
        parser.error('시간/전송 FPS 범위를 확인하세요.')
    # launch와 직접 실행 모두 같은 잠금을 사용해 카메라 중복 점유를 막는다.
    import fcntl
    lock_dir=ROOT/'.cache/ipc_vlm'
    lock_dir.mkdir(parents=True,exist_ok=True)
    instance_lock=(lock_dir/'ipc.lock').open('a')
    try:
        fcntl.flock(instance_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('IPC 프로그램이 이미 실행 중입니다.',flush=True)
        return 73
    args.output_dir = (args.output_dir or ROOT/'results/ipc_vlm'/('ipc_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    stop = threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *_:stop.set())
    camera = (RosCamera if settings['camera']['source']=='ros' else Camera)(settings['camera'],stop)
    link = Link(settings,camera,stop,args.output_dir)
    session = dict(role='ipc',settings=settings,source_id=link.source,started=datetime.now().isoformat())
    started = time.monotonic()
    error = None
    try:
        camera.thread.start()
        link.thread.start()
        print(f'IPC RGB / ROS / GUI 시작 | 로그 {args.output_dir}',flush=True)
        if args.headless:
            while not stop.wait(.1):
                if args.duration and time.monotonic()-started>=args.duration:
                    break
        else:
            show_window(args,camera,link,stop,settings)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        print(error,flush=True)
    finally:
        stop.set()
        link.thread.join(timeout=3)
        camera.thread.join(timeout=2)
        session.update(ended=datetime.now().isoformat(),elapsed_seconds=time.monotonic()-started,
            camera_device=camera.device,camera_actual=camera.actual,captured=camera.count,
            camera_reconnects=camera.reconnects,camera_error=camera.error,sent=link.sent,received=link.received,failures=link.failures,
            unmatched=link.unmatched,invalid=link.invalid,floor_plane_relayed=link.floor_relayed,
            depth_sent=link.depth_sent,depth_missing=link.depth_missing,walls_relayed=link.walls_relayed,labels_relayed=link.labels_relayed,
            registry=link.registry,record=link.record,box_delay_ms={k:(dict(n=len(v),median=sorted(v)[len(v)//2],p95=sorted(v)[int(len(v)*.95)]) if v else None) for k,v in link.box_delays.items()},rates_last3s={k:round(v.value(),2) for k,v in link.rates.items()},
            error=error or link.error,
            mean_frame_to_output_ms=link.latency_sum/link.received if link.received else None,
            max_frame_to_output_ms=link.latency_max if link.received else None)
        (args.output_dir/'session.json').write_text(json.dumps(session,ensure_ascii=False,indent=2))
    return 1 if error or link.error else 0


if __name__=='__main__':
    raise SystemExit(main())
