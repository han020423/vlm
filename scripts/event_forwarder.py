#!/usr/bin/python3
"""IPC 이벤트를 ACS로 넘기는 노드(11/17, ACS 형식 정해지기 전 시험판).

<prefix>/event(std_msgs/String JSON: 막힘 blocked·still_blocked·cleared·blocked_detail, 4B abnormal)를 받아
--acs-url로 HTTP POST(JSON)한다. 내부 이벤트 모양은 그대로 두고 보내기 직전에 ACS 형식으로 바꾼다.
2(v2 통합 형식, to_acs)에서는 이벤트의 image(IPC 결과 폴더의 사진 경로)·image_raw(상자 그리기 전 원본)는 image.post_png_b64·raw_png_b64로 붙인다.
--schema(launch acs_schema) 1이면 그 전 v1 형식(to_acs_v1, 사진은 image_png_b64·image_raw_png_b64), flat이면 모든 kind가 같은 15개 키인
한 겹 형식(to_acs_flat)으로 보낸다. 기본 flat(11/23 실제 ACS에서 저장 확인).

끊김 대비(11/18): 받은 이벤트는 먼저 --outbox 폴더에 파일 하나로 저장하고, 보내기에 성공하면 지운다.
실패하면 순서를 지킨 채(앞 이벤트가 갈 때까지 뒤 이벤트는 기다림) 1·2·4…초, 최대 --max-wait-s 간격으로 계속 다시 보낸다.
노드를 다시 켜도 폴더에 남은 이벤트부터 보낸다. 쌓인 이벤트가 --max-pending을 넘으면 가장 오래된 것부터 버리고 기록한다.
번역(11/20): launch translate_ko가 켜지면 event_translator가 한국어(*_ko)를 붙인 <prefix>/event_ko를 받는다(--in-topic).
보낸 결과는 결과 폴더 forward.jsonl에 남기고, 1초마다 <prefix>/acs_status(JSON: 연결·쌓인 수·최근 보낸 이벤트)를 IPC 화면용으로 낸다. ACS 형식이 정해지면 to_acs()만 바꾼다.
ACS 회신(11/20, 정수ENC): 모든 이벤트에 기체 구분 manufacturer·serial_number(--manufacturer, --serial-number, launch acs_manufacturer·
acs_serial_number), time은 시간대 포함 ISO 8601(예 2026-11-17T13:45:37.847+09:00), Content-Type application/json, 2xx 응답이면 받은 것으로 본다.
"""
import argparse
import base64
from collections import deque
from datetime import datetime
import json
import os
import re
from pathlib import Path
import signal
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(os.environ.get('VLM_PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()


def with_timezone(text):
    """시간대 없는 ISO 시각(예전 이벤트·쌓인 이벤트)에 IPC 시스템 시간대를 붙인다. 이미 있거나 못 읽으면 그대로."""
    try:
        moment = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return text
    if moment.tzinfo is None:
        moment = moment.astimezone()
    return moment.isoformat(timespec='milliseconds')


def to_acs_v1(event, identity=None):
    """v1 형식(11/23 통합 전, 345109c의 to_acs 그대로): IPC 이벤트 dict에 기체 구분(identity)을 붙이고 time에 시간대를 넣고,
    사진은 base64로 붙인다(IPC 안 사진 경로 image는 뺌)."""
    out = dict(event, **(identity or {}))
    if 'time' in out:
        out['time'] = with_timezone(out['time'])
    # 사진(11/20 ACS 요청 "항상 두 장"): image = 후처리본(상자 그린 것), image_raw = 상자 그리기 전 원본. 상자가 없으면 같은 사진 두 장
    for key, field in (('image', 'image_png_b64'), ('image_raw', 'image_raw_png_b64')):
        path = out.pop(key, None)
        if path and Path(path).is_file():
            out[field] = base64.b64encode(Path(path).read_bytes()).decode()
    return out


# ACS 이벤트 v2(11/23 통합 형식): 모든 kind가 같은 모양. 없는 묶음은 null, 물체는 빈 목록. 계약서 reports/ACS_이벤트_필드_2026-11-18.md v2.0
SCHEMA_VERSION = 2
LEVELS = dict(blocked='warning', still_blocked='warning', blocked_detail='warning', cleared='info', abnormal='critical')
DESCRIPTION_KEYS = ('see', 'implication', 'situation', 'see_ko', 'implication_ko', 'situation_ko', 'expected', 'status')
OBJECT_KEYS = ('id', 'role', 'class_id', 'kind', 'category', 'distance_m', 'bbox')
BLOCK_KEYS = ('block_id', 'blocked_s', 'nearest_m', 'widest_gap_m', 'visible_half_m', 'blind_m', 'blind_hold', 'wall', 'points',
              'stop_reason')
PHOTO_KINDS = ('blocked', 'abnormal')  # 사진이 붙는 종류: 사진이 없어도 image 묶음(source none)을 둔다


def b64_file(path):
    return base64.b64encode(Path(path).read_bytes()).decode() if path and Path(path).is_file() else None


def abnormal_event_id(event):
    """abnormal 고유 번호: abn-<IPC 실행 번호>-<판단 사진 stamp_ns>. 실행 번호는 source_id(gemini335l_<실행마다 바뀌는 hex>_...)의 앞 8자.
    같은 이벤트를 다시 보내도 같은 값(막힘 path-<실행 번호>-<block_id>와 같은 방식)."""
    m = re.search(r'_([0-9a-f]{8})[0-9a-f]*_', str(event.get('source_id') or ''))
    return f"abn-{m.group(1) if m else 'x'}-{event.get('stamp_ns')}"


def to_acs(event, identity=None):
    """IPC 이벤트 dict(내부 v1 모양) → ACS로 보낼 v2 dict. 기체 구분(identity: manufacturer·serial_number)을 붙이고 time에 시간대를 넣고,
    사진은 base64로 image 묶음에 넣는다(IPC 안 사진 경로 image·image_raw는 뺌). 막힘 detail과 abnormal 문장은 description으로,
    막힘 objects·object_ids와 abnormal target은 objects(role blocking / target)로, 막힘 값은 block으로 모은다."""
    ev = dict(event, **(identity or {}))
    kind = ev.get('kind')
    abnormal = kind == 'abnormal'
    words = ev if abnormal else ev.get('detail')
    description = None
    if isinstance(words, dict) and any(words.get(k) for k in ('see', 'implication', 'situation')):
        description = {k: words.get(k) for k in DESCRIPTION_KEYS}
        if abnormal and description['status'] is None:
            description['status'] = 'abnormal'  # 내부 abnormal에는 status가 없다(4B가 abnormal이라 이벤트가 됨)
        description['translation'] = ev.get('translation')
    objects = [dict({k: o.get(k) for k in OBJECT_KEYS}, role='blocking') for o in ev.get('objects') or [] if isinstance(o, dict)]
    known = {o['id'] for o in objects}
    objects += [dict({k: None for k in OBJECT_KEYS}, id=i, role='blocking') for i in ev.get('object_ids') or [] if i not in known]
    if isinstance(ev.get('target'), dict):
        objects.append(dict({k: ev['target'].get(k) for k in OBJECT_KEYS}, role='target'))
    image = None
    if kind in PHOTO_KINDS or ev.get('image') or ev.get('image_raw'):
        image = dict(post_png_b64=b64_file(ev.get('image')), raw_png_b64=b64_file(ev.get('image_raw')),
                     source=ev.get('image_source') or ('none' if not ev.get('image') else None), overlay=ev.get('image_overlay'))
    return dict(schema_version=SCHEMA_VERSION, kind=kind, event_id=ev.get('event_id') or (abnormal_event_id(ev) if abnormal else None),
                source='jetson_4b' if abnormal else ev.get('source'), level=LEVELS.get(kind, 'info'),
                manufacturer=ev.get('manufacturer'), serial_number=ev.get('serial_number'),
                time=with_timezone(ev['time']) if 'time' in ev else None, stamp_ns=ev.get('stamp_ns'),
                delivery_id=ev.get('delivery_id'), source_id=ev.get('source_id'),
                description=description, objects=objects,
                block=None if abnormal or ev.get('block_id') is None else {k: ev.get(k) for k in BLOCK_KEYS},
                related_event_id=ev.get('block_event_id') if abnormal else None, image=image)


def to_acs_flat(event, identity=None):
    """flat 형식(11/23, 기본): 실제 ACS가 받은 v1 최소판에 event_id·원본 사진을 더한 한 겹 모양. 모든 kind가 같은 15개 키, 없으면 null.
    문장은 한국어(번역이 없으면 같은 이름의 영어). target은 이상이면 4B 대상, 막힘이면 거리 있는 막은 물체 중 가장 가까운 것. 사진은 blocked·abnormal만."""
    v2 = to_acs(event, identity)
    words = v2['description'] or {}
    if v2['kind'] == 'abnormal':
        target = next((o for o in v2['objects'] if o['role'] == 'target'), None)
    else:
        target = min((o for o in v2['objects'] if o['distance_m'] is not None), key=lambda o: o['distance_m'], default=None)
    photo = (v2['image'] or {}) if v2['kind'] in PHOTO_KINDS else {}
    return dict(schema_version=1, **{k: v2[k] for k in ('manufacturer', 'serial_number', 'kind', 'event_id', 'time', 'stamp_ns', 'delivery_id')},
                **{k + '_ko': words.get(k + '_ko') or words.get(k) or None for k in ('see', 'implication', 'situation')},
                expected=words.get('expected'), target=target and {k: target[k] for k in ('class_id', 'distance_m')},
                image_png_b64=photo.get('post_png_b64'), image_raw_png_b64=photo.get('raw_png_b64'))


DEFAULT_SCHEMA = 'flat'
SCHEMAS = {'1': to_acs_v1, '2': to_acs, 'flat': to_acs_flat}  # --schema. outbox에는 내부 이벤트를 쌓고 보낼 때 바꾸므로 형식을 바꿔 다시 켜도 delivery_id는 같다


# ACS 인증(11/23): Authorization: Bearer <키>. 키는 파일(--acs-token-file, 저장소 밖) 또는 환경변수 ACS_TOKEN에서만 읽는다.
# 명령행 인자로 값을 받지 않고(프로세스 목록에 보임), 로그·status 토픽·예외 문구·outbox 파일에 쓰지 않는다.
def read_token(path='', environ=None):
    """(키 또는 None, 출처 설명, 경고 목록). 파일을 주면 파일만, 안 주면 환경변수 ACS_TOKEN. 앞뒤 공백·줄바꿈은 뺀다.
    없거나 못 쓰는 키면 None(헤더 없이 보냄). 설명·경고에는 키 내용을 넣지 않는다."""
    warnings = []
    if path:
        file = Path(path).expanduser()
        source = f'파일 {file}'
        try:
            raw = file.read_text(encoding='utf-8')
            if os.name == 'posix' and file.stat().st_mode & 0o077:
                warnings.append(f'ACS 키 파일이 다른 사용자에게 열려 있습니다: {file} (chmod 600 {file})')
        except (OSError, UnicodeDecodeError) as exc:
            # 예외 문구에는 파일 내용이 들어갈 수 있어(디코딩 오류) 종류만 적는다
            return None, '없음', [f'ACS 키 파일을 읽지 못했습니다: {file} ({type(exc).__name__}). 인증 헤더 없이 보냅니다.']
    else:
        raw, source = (os.environ if environ is None else environ).get('ACS_TOKEN', ''), '환경변수 ACS_TOKEN'
    token = raw.strip()
    if not token:
        if path:
            warnings.append(f'ACS 키가 비어 있습니다({source}). 인증 헤더 없이 보냅니다.')
        return None, '없음', warnings
    if not re.fullmatch(r'[\x21-\x7e]+', token):
        # 헤더에 못 쓰는 글자를 그대로 넘기면 http.client 예외 문구에 헤더 값(키)이 그대로 들어간다
        warnings.append(f'ACS 키에 헤더에 쓸 수 없는 글자(공백·줄바꿈·한글 등)가 있습니다({source}). 인증 헤더 없이 보냅니다.')
        return None, '없음', warnings
    return token, source, warnings


def redact(text, token):
    """문구에 키가 들어 있으면 가린다(서버가 되돌려 준 응답, 예상 못 한 예외 문구)."""
    return str(text).replace(token, '***') if token else str(text)


def make_request(url, data, token=None):
    """POST 요청. 인증 헤더는 처음 주소에만 붙는다(리다이렉트된 다른 주소로 따라가지 않게 add_unredirected_header)."""
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'}, method='POST')  # ACS 회신(11/20). JSON은 UTF-8
    if token:
        req.add_unredirected_header('Authorization', f'Bearer {token}')
    return req


def post(url, body, timeout=3., token=None):
    """JSON POST. 반환: HTTP 상태 코드(연결 실패·HTTP 오류는 예외)."""
    req = make_request(url, json.dumps(body, ensure_ascii=False).encode('utf-8'), token)
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return res.status


class Outbox:
    """보낼 이벤트를 폴더에 파일로 쌓고 순서대로 보낸다. 파일 이름 = 받은 시각 ns(정렬 순서 = 받은 순서)."""

    def __init__(self, folder, url, log=None, max_wait_s=30., max_pending=5000, send=post, min_wait_s=1., identity=None,
                 token=None, schema=DEFAULT_SCHEMA):
        self.folder, self.url, self.log, self.identity = Path(folder), url, log, identity or {}
        self.convert = SCHEMAS[schema]
        self._token = token  # 오류 문구에서 가릴 때만 쓴다(파일·토픽에 쓰지 않음)
        self.min_wait_s, self.max_wait_s, self.max_pending, self.send = min_wait_s, max_wait_s, max_pending, send
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.last = 0
        self.counts = dict(sent=0, failed_tries=0, dropped=0)
        self.recent = deque(maxlen=20)  # 보낸 이벤트 key(kind:event_id 또는 stamp_ns), IPC 화면 표시용
        self.failing_since = None       # 지금 끊겨 있으면 그 시작 시각(monotonic)

    def put(self, event):
        with self.lock:
            self.last = max(time.time_ns(), self.last + 1)
            # 응답만 끊기면 ACS가 받은 이벤트를 다시 보낼 수 있다. ACS는 (serial_number, delivery_id)로 거른다.
            event = dict(event, delivery_id=str(self.last))
            tmp = self.folder / f'{self.last}.tmp'
            tmp.write_text(json.dumps(event, ensure_ascii=False), encoding='utf-8')
            tmp.replace(self.folder / f'{self.last}.json')  # 쓰다 꺼져도 반쪽 파일을 보내지 않게
            pending = self.pending()
            for old in pending[:max(0, len(pending) - self.max_pending)]:
                old.unlink(missing_ok=True)
                self.counts['dropped'] += 1
                self._write(dict(delivery_id=old.stem, file=old.name, result='dropped'))

    def status(self):
        """화면용 상태 dict(<prefix>/acs_status로 냄)."""
        return dict(connected=self.failing_since is None, failing_s=round(time.monotonic() - self.failing_since, 1) if self.failing_since else 0.,
                    pending=len(self.pending()), sent=self.counts['sent'], dropped=self.counts['dropped'], recent=list(self.recent))

    def pending(self):
        return sorted(self.folder.glob('*.json'), key=lambda p: int(p.stem))

    def _write(self, row):
        if self.log:
            self.log.write(json.dumps(dict(row, time=datetime.now().isoformat(timespec='milliseconds')), ensure_ascii=False) + '\n')

    def run(self, stopped, idle_s=.2):
        """stopped(threading.Event)가 켜질 때까지 보낸다. 실패 중에는 대기 간격을 두 배씩(최대 max_wait_s) 늘린다."""
        wait, fail_since, auth_shown = self.min_wait_s, None, False
        while not stopped.is_set():
            with self.lock:
                head = next(iter(self.pending()), None)
            if head is None:
                stopped.wait(idle_s)
                continue
            try:
                event = json.loads(head.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                head.unlink(missing_ok=True)
                continue
            status, body = None, {}
            try:
                body = self.convert(event, self.identity)
                status = self.send(self.url, body)
                error = None if 200 <= status < 300 else f'HTTP {status}'  # 2xx면 받은 것(200·201·202·204)
            except Exception as exc:  # 연결 실패·시간 초과·HTTP 오류 모두 같은 처리
                status = exc.code if isinstance(exc, urllib.error.HTTPError) else None
                error = redact(f'{type(exc).__name__}: {exc}', self._token)
            # 기록은 보낸 본문의 값(abnormal event_id는 보낼 때 만든다). 같은 이벤트를 다시 보내면 delivery_id가 같다
            sent = dict(event_id=body.get('event_id') or event.get('event_id'), kind=event.get('kind'), delivery_id=event.get('delivery_id'), status=status)
            auth_failed = status in (401, 403)
            if auth_failed:  # 다시 보내는 방식은 다른 오류와 같고, 기록에서만 구분한다(11/23)
                error = f'인증 실패: HTTP {status}'
            if error is None:
                head.unlink(missing_ok=True)
                self.counts['sent'] += 1
                self.recent.append(f"{event.get('kind')}:{event.get('event_id') or event.get('stamp_ns')}")
                late = round((time.time_ns() - int(head.stem)) / 1e9, 3)
                self._write(dict(sent, result='sent', late_s=late))
                print(f"ACS OK {sent['kind']} {sent['event_id'] or ''} | HTTP {status} | delivery_id {sent['delivery_id']} | {late}s", flush=True)
                if fail_since is not None:
                    print(f'ACS 다시 연결됨 ({time.monotonic() - fail_since:.0f}초 끊김, 남은 이벤트 {len(self.pending())}건)', flush=True)
                wait, fail_since, auth_shown = self.min_wait_s, None, False
                self.failing_since = None
                continue
            self.counts['failed_tries'] += 1
            if fail_since is None:
                fail_since = self.failing_since = time.monotonic()
                print(f"ACS 보내기 실패, 쌓아 두고 다시 보냄: {error} | {sent['kind']} {sent['event_id'] or ''} | delivery_id {sent['delivery_id']}", flush=True)
                auth_shown = auth_failed
            elif auth_failed and not auth_shown:  # 연결 실패로 시작했다가 인증 실패로 바뀐 경우도 한 번 알림
                print(f'ACS {error}. 키(--acs-token-file 또는 ACS_TOKEN)를 확인하세요. 쌓아 두고 다시 보냄', flush=True)
                auth_shown = True
            self._write(dict(sent, result='retry', error=error, wait_s=wait))
            stopped.wait(wait)
            wait = min(wait * 2, self.max_wait_s)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acs-url', required=True, help='예: http://127.0.0.1:8080/events')
    parser.add_argument('--config', type=Path, default=ROOT / 'config/ipc_vlm.json')
    parser.add_argument('--topic-prefix')
    parser.add_argument('--in-topic', default='event', help='받는 토픽(<prefix>/ 뒤). 번역을 켜면 event_ko')
    parser.add_argument('--manufacturer', default='', help='기체 구분: 제조사(예 HANA_AI). 모든 이벤트에 붙임')
    parser.add_argument('--serial-number', default='', help='기체 구분: 기체 번호(리프트형 HA-AMR-001, 컨베이어형 HA-AMR-002)')
    parser.add_argument('--acs-token-file', default='', help='ACS 인증 키 파일(저장소 밖, 예 ~/.config/vlm/acs_token). 비우면 환경변수 ACS_TOKEN')
    parser.add_argument('--schema', choices=list(SCHEMAS), default=DEFAULT_SCHEMA, help='ACS로 보내는 형식: flat 한 겹 15개 키(기본) / 2 통합 형식 / 1 그 전 형식')
    parser.add_argument('--outbox', type=Path, default=ROOT / 'results/acs_outbox', help='못 보낸 이벤트를 쌓는 폴더(다시 켜도 이어서 보냄)')
    parser.add_argument('--max-wait-s', type=float, default=30.)
    parser.add_argument('--max-pending', type=int, default=5000)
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
    log = (out / 'forward.jsonl').open('w', buffering=1)
    identity = {k: v for k, v in (('manufacturer', args.manufacturer), ('serial_number', args.serial_number)) if v}
    if len(identity) < 2:
        print('경고: 기체 구분(manufacturer·serial_number)이 비어 있습니다. launch acs_manufacturer·acs_serial_number를 주세요.', flush=True)
    token, token_source, warnings = read_token(args.acs_token_file)
    for text in warnings:
        print('경고: ' + text, flush=True)
    box = Outbox(args.outbox, args.acs_url, log, args.max_wait_s, args.max_pending, identity=identity, token=token, schema=args.schema,
                 send=lambda url, body: post(url, body, token=token))

    def on_event(msg):
        try:
            event = json.loads(msg.data)
        except ValueError:
            return
        if isinstance(event, dict):
            box.put(event)
    node.create_subscription(String, f'{prefix}/{args.in_topic}', on_event, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
    status_pub = node.create_publisher(String, prefix + '/acs_status', 1)
    node.create_timer(1.0, lambda: status_pub.publish(String(data=json.dumps(box.status(), ensure_ascii=False))))
    thread = threading.Thread(target=box.run, args=(stopped,), daemon=True)
    thread.start()
    left = len(box.pending())
    print(f'이벤트 전달 | {prefix}/{args.in_topic} → {args.acs_url} | 형식 {args.schema if args.schema == "flat" else "v" + args.schema} | 기체 {identity or "없음"} | 인증 {token_source} | 쌓인 이벤트 {left}건부터 | {out}', flush=True)
    started = time.monotonic()
    try:
        while not stopped.is_set() and not (args.duration and time.monotonic() - started >= args.duration):
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        stopped.set()
        thread.join(timeout=5)
        print(f"이벤트 전달 끝 | 보냄 {box.counts['sent']} / 못 보내고 남음 {len(box.pending())} / 버림 {box.counts['dropped']}", flush=True)
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
