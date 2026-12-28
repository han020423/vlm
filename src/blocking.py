"""앞길 막힘 이벤트(IPC). 시작 신호는 둘 중 하나(ipc.block_trigger, 11/25).
stop(기본): 제어의 정지 완료 신호(/amr/safety/*_stopped) → StopBlockEvents.
path_block: amr 점구름 막힘 판정(/amr/vision/path_block, 11/13 VLM·amr 합의 A안) → PathBlockEvents.

예전 Jetson 물체 상자 방식 막힘(D, BlockTracker·jetson_block.py)은 11/16 지웠다(git 053b72b까지 있음).
"""
from collections import deque
import math
import uuid

# 예전 Jetson(답에 block_since_ns가 없음): 4B가 본 마지막 사진이 그 막힘이 BLOCKED가 된 때보다 이만큼 앞설 수 있다(전송 간격·판정 지연 여유)
ANSWER_SLOP_NS = 1_000_000_000
AMR_KEYS = ('nearest_m', 'widest_gap_m', 'visible_half_m', 'blind_m', 'blind_hold', 'wall', 'points', 'object_ids', 'objects')  # blocked에 싣는 amr 값
HELD_SLOP_NS = 20_000_000  # item held_s는 0.01초로 반올림돼 있다(path_block_item)


class PathBlockEvents:
    """IPC: amr 막힘 판정(/amr/vision/path_block, amr_vision_msgs/PathBlock, 11/13 VLM·amr 합의 A안)을 이벤트로 바꾼다.
    amr은 점구름으로 CAUTION(통로에 장애물) / BLOCKED(보이는 빈 틈 0.9 m 미만이 1초, 사각 유지 포함)를 판정하고
    막힘 구간마다 block_id를 낸다. VLM은 그 상태로 이벤트만 만든다(파일·토픽 쓰기는 부르는 쪽).
    blocked: BLOCKED가 event_s 이어지면 구간마다 1번(ACS용, 지나가는 사람 1초 막힘은 거름). still_blocked: 그 뒤 BLOCKED 중 repeat_s마다.
    cleared: 이벤트를 보낸 구간이 끝나면(CLEAR 또는 번호가 바뀜). blocked_detail: 그 구간 4B 답(설명용).
    11/23: blocked를 설명 없이 보낸 구간은 끝난 뒤에 4B 답이 와도 blocked_detail로 보낸다(blocked → cleared → blocked_detail 가능).
    Jetson은 BLOCKED가 된 순간의 사진을 잡아 두고 묻지만(11/23, jetson_situation.BlockQuestions) 차례를 기다리고 답이 3~7초 걸려,
    짧은 막힘은 답보다 cleared가 먼저 났다(11/23 종합 시험 8건 중 3건).
    amr 재시작(11/23): amr을 다시 켜면 block_id가 1부터 다시 시작해 event_id가 겹치므로, on_session이 amr 실행 번호(session)가 바뀐 것을 알면
    번호 앞머리(run_id)를 새로 한다. 보낸 막힘이 있으면 예전 번호로 cleared를 내고, 예전 실행의 4B 답은 예전 번호로 보낸다.
    4B 답이 어느 막힘의 것인지는 답의 block_stamp_ns(Jetson이 질문을 예약한 막힘 판정 메시지의 stamp)가 든 구간(segments)으로 찾는다.
    item: dict(state 'clear'|'caution'|'blocked', block_id, held_s, stamp_ns, 그 밖 amr 값·설명)."""

    SOURCE = 'amr_path_block'

    def __init__(self, event_s=5., repeat_s=30., run_id=None):
        self.event_s, self.repeat_s = float(event_s), float(repeat_s)
        # amr을 다시 켜면 block_id가 1부터 다시 시작하므로 IPC 실행마다, amr 실행마다(on_session) 다른 앞머리를 붙인다.
        self.runs = [self._new_run(run_id)]  # 최근 3개, 마지막이 지금 실행
        self.sessions = deque(maxlen=20)     # 본 amr 실행 번호
        self.segments = deque(maxlen=50)     # BLOCKED가 된 최근 구간: block_id, run, start·end(그 구간 판정 stamp 범위 ns)
        self.cur = None       # 지금 구간: block_id, 처음 시각, BLOCKED 시작 시각, 보냄 여부·시각, 마지막 시각
        self.answers = {}     # event_id → 4B 답(막힘 이벤트 전에 온 것)
        self.waiting = {}     # event_id → 설명 없이 blocked를 보내고 끝난 구간(4B 답을 기다림), 최근 max_waiting개
        self.max_waiting = 20
        self.latest = None    # 최신 상태(화면용)

    @staticmethod
    def _new_run(run_id=None):
        # first: block_id → 처음 BLOCKED가 된 시각 ns(amr 시계), answered: 4B 답이 온 block_id
        return dict(run_id=run_id or uuid.uuid4().hex[:8], first={}, answered=set())

    @property
    def run_id(self):
        return self.runs[-1]['run_id']

    def event_id(self, block_id, run=None):
        return f"path-{(run or self.runs[-1])['run_id']}-{block_id}"

    def on_session(self, session):
        """amr 실행 번호(/amr/vision/status hardware_id, amr을 켤 때마다 새 값). 처음 보는 값으로 바뀌면 amr 재시작.
        반환: 보낼 이벤트(재시작 전에 보낸 막힘이 안 끝났으면 예전 번호의 cleared). 못 받으면 예전과 같이 동작한다."""
        if not session or session in self.sessions:  # 이미 본 값이면 무시(amr 두 개가 번갈아 와도 번호가 계속 바뀌지 않게)
            return []
        first = not self.sessions
        self.sessions.append(session)
        if first:
            return []
        out = self._end(self.latest)
        self.latest = None
        self.runs = self.runs[-2:] + [self._new_run()]
        return out

    def _end(self, item):
        """지금 구간을 끝낸다. 반환: 이벤트를 보낸 구간이면 [cleared]."""
        cur, self.cur = self.cur, None
        if cur is None or not cur['sent']:
            return []
        if not cur['described']:
            self.waiting[self.event_id(cur['block_id'])] = True
            while len(self.waiting) > self.max_waiting:
                self.waiting.pop(next(iter(self.waiting)))
        return [self._event('cleared', cur['block_id'], item, blocked_s=round(cur['last'] - cur['blocked_since0'], 1))]

    def _answer_run(self, bid, item):
        """4B 답이 어느 amr 실행의 막힘 것인지(답에는 block_id만 있다). 재시작이 없었으면 지금 실행. 구별할 수 없으면 None.
        답에 block_stamp_ns(11/23, Jetson이 질문을 예약한 판정 메시지의 stamp)가 있으면 같은 번호이고 그 stamp가 든 구간을 찾는다(없으면 None).
        IPC는 판정을 header까지 그대로 중계하므로 Jetson이 본 메시지는 모두 IPC도 본 것이고, 처음 본 BLOCKED 메시지가 서로 달라도 구간 안에 든다.
        block_stamp_ns가 없는 예전 Jetson은 BLOCKED 뒤 가장 새 사진으로 물으므로 마지막 사진 시각으로 가린다."""
        tag = item.get('block_stamp_ns')
        if tag is not None:
            return next((s['run'] for s in reversed(self.segments) if s['block_id'] == bid and s['start'] <= tag <= s['end']), None)
        if len(self.runs) == 1:
            return self.runs[0]
        last = (item.get('stamps_ns') or [None])[-1]
        if last is None:
            return None
        found = [r for r in reversed(self.runs) if bid in r['first'] and r['first'][bid] - ANSWER_SLOP_NS <= last]
        if not found:
            return None
        start = found[0]['first'][bid]
        if last < start and any(bid not in r['answered'] and r['first'][bid] < start - ANSWER_SLOP_NS for r in found[1:]):
            return None  # 막힘 직전 사진인데 예전 실행의 같은 번호도 답을 아직 못 받음: 어느 쪽인지 모름
        return found[0]

    def on_block(self, item):
        """반환: 보낼 이벤트 dict 목록."""
        self.latest = item
        out, t, bid = [], item['stamp_ns'] / 1e9, item['block_id']
        if self.cur is not None and (item['state'] == 'clear' or bid != self.cur['block_id']):
            out += self._end(item)
        if item['state'] == 'clear' or not bid:
            return out
        if self.cur is None:
            self.cur = dict(block_id=bid, blocked_since=None, blocked_since0=None, sent=False, sent_at=None, last=t, described=False,
                            segment=None)
        cur = self.cur
        cur['last'] = t
        if cur['segment'] is None and item['state'] == 'blocked':
            # 시작은 BLOCKED가 된 시각까지 늘린다: amr 재시작을 실행 번호로 알기 전에 온 새 막힘의 판정도 새 구간에 들게
            start = item['stamp_ns'] - int(float(item.get('held_s') or 0.) * 1e9) - HELD_SLOP_NS
            cur['segment'] = dict(block_id=bid, run=self.runs[-1], start=start, end=item['stamp_ns'])
            self.segments.append(cur['segment'])
        elif cur['segment'] is not None:
            cur['segment']['end'] = item['stamp_ns']
        if item['state'] != 'blocked':
            cur['blocked_since'] = None  # 주의로 내려가면 막힘 시간을 다시 센다
            return out
        if cur['blocked_since'] is None:
            cur['blocked_since'] = t - float(item.get('held_s') or 0.)  # amr이 센 BLOCKED 시간(앞 메시지를 놓쳐도 맞게)
            if cur['blocked_since0'] is None:
                cur['blocked_since0'] = cur['blocked_since']
                first = self.runs[-1]['first']
                first.setdefault(bid, int(item['stamp_ns'] - float(item.get('held_s') or 0.) * 1e9))
                while len(first) > 50:
                    first.pop(next(iter(first)))
        held = t - cur['blocked_since']
        if not cur['sent'] and held >= self.event_s:
            cur['sent'], cur['sent_at'] = True, t
            answer = self.answers.pop(self.event_id(bid), None)
            cur['described'] = answer is not None
            out.append(self._event('blocked', bid, item, blocked_s=round(held, 1), detail=_detail(answer) if answer else None,
                                   **{k: item.get(k) for k in AMR_KEYS}))
        elif cur['sent'] and t - cur['sent_at'] >= self.repeat_s:
            cur['sent_at'] = t
            out.append(self._event('still_blocked', bid, item, blocked_s=round(t - cur['blocked_since0'], 1), nearest_m=item.get('nearest_m')))
        return out

    def _event(self, kind, bid, item, **extra):
        return dict(schema_version=1, kind=kind, source=self.SOURCE, event_id=self.event_id(bid), block_id=bid,
                    stamp_ns=item.get('stamp_ns'), source_id=item.get('source_id'), **extra)

    def on_situation(self, item):
        """4B 답 dict(block_id = amr block_id). 반환: 보낼 blocked_detail 목록(막힘을 이미 보냈을 때)."""
        bid = item.get('block_id')
        if bid is None:
            return []
        run = self._answer_run(bid, item)
        if run is None:
            return []
        run['answered'].add(bid)
        eid = self.event_id(bid, run)
        answer = dict(item.get('answer') or {}, status=item.get('status'))
        current = run is self.runs[-1] and self.cur is not None and self.cur['block_id'] == bid  # 진행 중인 구간의 답
        if (current and self.cur['sent']) or eid in self.waiting:
            # 진행 중인 구간이거나, 설명 없이 blocked를 보내고 끝난 구간(cleared 뒤에 설명이 감, amr 재시작 전 구간이면 예전 번호로 감)
            if current:
                self.cur['described'] = True
            self.waiting.pop(eid, None)
            return [dict(schema_version=1, kind='blocked_detail', source=self.SOURCE, event_id=eid, block_id=bid,
                         stamp_ns=(item.get('stamps_ns') or [None])[-1], source_id=item.get('source_id'), detail=_detail(answer))]
        if run is not self.runs[-1]:
            return []  # 재시작 전 구간인데 blocked를 안 보냈거나 설명이 이미 감
        self.answers[eid] = answer
        while len(self.answers) > 20:
            self.answers.pop(next(iter(self.answers)))
        return []

    def active_block(self):
        """지금 주의·막힘이면 그 event_id(4B 이상 이벤트에 붙임), 아니면 None."""
        if self.latest and self.latest.get('state') in ('caution', 'blocked') and self.latest.get('block_id'):
            return self.event_id(self.latest['block_id'])
        return None


class StopBlockEvents(PathBlockEvents):
    """IPC: 제어의 정지 완료 신호(Bool 둘, 10Hz 반복, 헤더 없음)를 막힘 이벤트로 바꾼다(11/25, block_trigger stop).
    deceleration: 장애물 감속으로 멈춤, emergency: 긴급정지 후 멈춤. True = 실제로 멈춤, False로 돌아가는 것은 다시 운전 준비(arm)가 됐을 때뿐.
    blocked: False → True면 바로. still_blocked: True가 이어지면 repeat_s마다. cleared: 둘 다 False가 clear_s 이어지면(다시 운전 준비됨).
    감속 → 긴급 전환은 감속이 먼저 False가 되고 긴급이 나중에 True가 된다. clear_s 안이면 같은 막힘(같은 event_id).
    모름: 마지막 수신이 stale_s를 넘은 신호. True인 신호가 살아 있으면 막힘이고, 나머지가 모름이면 cleared를 내지 않는다.
    아는 True가 없고 하나라도 모름이면 새 이벤트를 내지 않고 지금 상태를 붙잡는다. 다시 와서 True면 같은 막힘, 둘 다 False면 clear_s 뒤 cleared.
    막힘이 아니던 중 끊겼다가 True로 돌아오면 끊긴 사이에 멈춘 것으로 보고 새 막힘을 낸다.
    시작 때 이미 True(그 신호의 처음 값이 True): 이벤트 없이 지나간다(ignored). 둘 다 False가 clear_s 이어진 뒤의 True부터 낸다.
    번호는 IPC 실행마다 1부터. amr을 다시 켜도 막힘은 이어진다(on_session은 아무것도 하지 않음).
    amr path_block(on_amr)은 거리·막은 물체에만 쓴다(stale_s 안, CLEAR가 아닐 때).
    시각: t는 단조 시계(초), stamp_ns는 IPC 수신 시각(time.time_ns, 카메라 header.stamp와 같은 시계)."""

    SOURCE = 'amr_control'
    KINDS = ('deceleration', 'emergency')

    def __init__(self, repeat_s=30., clear_s=1., stale_s=1., run_id=None):
        super().__init__(0., repeat_s, run_id)
        self.clear_s, self.stale_s = float(clear_s), float(stale_s)
        self.signals = {k: dict(value=None, at=None) for k in self.KINDS}
        self.number = 0           # 마지막 정지 번호
        self.ignored = False      # 시작 때 이미 멈춰 있던 구간
        self.stop_type = None     # 마지막으로 True였던 신호(내부 기록용)
        self.false_since = None   # 둘 다 False가 된 때 (t, stamp_ns)
        self.amr = None           # 최신 amr path_block (t, item)

    def on_session(self, session):
        return []

    def on_amr(self, item, t):
        self.amr = (t, item)

    def known(self, kind, t):
        """신호 값. 아직 못 받았거나 stale_s 넘게 안 오면 None(모름)."""
        s = self.signals[kind]
        return s['value'] if s['at'] is not None and t - s['at'] <= self.stale_s else None

    def on_stop(self, kind, value, t, stamp_ns, source_id=None):
        """정지 완료 신호 하나. 반환: 보낼 이벤트 목록."""
        s = self.signals[kind]
        before = s['value']
        s.update(value=bool(value), at=t)
        if value and self.cur is None and not self.ignored:
            if before is None:
                self.ignored = True
            elif not before:
                return self._start(kind, t, stamp_ns, source_id)
        return self.step(t, stamp_ns, source_id)

    def _start(self, kind, t, stamp_ns, source_id):
        self.number += 1
        self.stop_type, self.false_since = kind, None
        segment = dict(block_id=self.number, run=self.runs[-1], start=stamp_ns, end=stamp_ns)
        self.segments.append(segment)
        self.cur = dict(block_id=self.number, blocked_since0=t, last=t, sent=True, sent_at=t, described=False, segment=segment)
        amr = self._amr(t)
        return [self._event('blocked', self.number, dict(stamp_ns=stamp_ns, source_id=source_id), blocked_s=0., detail=None, stop_type=kind,
                            **{k: amr.get(k) for k in AMR_KEYS})]

    def _amr(self, t):
        """막힘 설명에 쓸 amr 값. 오래됐거나 CLEAR면 빈 dict."""
        if self.amr is None or t - self.amr[0] > self.stale_s or self.amr[1].get('state') == 'clear':
            return {}
        return self.amr[1]

    def amr_cause(self, t):
        """막힘 정지 사실(block_context)용 amr 막힘 판정 값: (가장 가까운 거리, 막은 물체 번호, 첫 막은 물체 상자). 오래됐거나 CLEAR면 (None, [], None)."""
        amr = self._amr(t)
        box = next((o.get('bbox') for o in amr.get('objects') or [] if o.get('bbox')), None)
        return amr.get('nearest_m'), list(amr.get('object_ids') or []), box

    def step(self, t, stamp_ns, source_id=None):
        """시간이 지난 것을 반영한다(신호가 올 때와 타이머에서). 반환: 보낼 이벤트 목록."""
        values = {k: self.known(k, t) for k in self.KINDS}
        stopped = [k for k in self.KINDS if values[k]]
        if stopped:
            self.false_since, self.stop_type = None, stopped[-1]
            if self.cur is not None and t - self.cur['sent_at'] >= self.repeat_s:
                self.cur['sent_at'] = t
                return [self._event('still_blocked', self.cur['block_id'], dict(stamp_ns=stamp_ns, source_id=source_id), stop_type=self.stop_type,
                                    blocked_s=round(t - self.cur['blocked_since0'], 1), nearest_m=self._amr(t).get('nearest_m'))]
        elif None in values.values():
            self.false_since = None
        else:
            if self.false_since is None:
                self.false_since = (t, stamp_ns)
            if t - self.false_since[0] >= self.clear_s:
                self.ignored = False
                if self.cur is not None:
                    self.cur['last'] = self.false_since[0]  # 막힌 시간은 False가 된 때까지
                    return [dict(e, stop_type=self.stop_type) for e in self._end(dict(stamp_ns=self.false_since[1], source_id=source_id))]
        return []

    def status(self, t):
        """(막힘 번호 또는 None, 신호 값 dict). 기록·출력용."""
        return (self.cur['block_id'] if self.cur else None), {k: self.known(k, t) for k in self.KINDS}

    def relay(self, t, stamp_ns):
        """Jetson으로 보낼 막힘 판정 값(PathBlock 모양): 막힘이면 blocked, 아니면 clear(번호는 마지막 정지 번호).
        모름일 때는 마지막으로 아는 상태를 그대로 보낸다(같은 번호라 새 질문이 생기지 않고, 끊김으로도 보이지 않는다)."""
        if self.cur is None:
            return dict(state='clear', block_id=self.number, held_s=0., stamp_ns=stamp_ns)
        self.cur['segment']['end'] = stamp_ns
        return dict(state='blocked', block_id=self.cur['block_id'], held_s=max(0., t - self.cur['blocked_since0']), stamp_ns=stamp_ns)

    def active_block(self):
        """지금 정지 막힘이면 그 event_id(4B 이상 이벤트에 붙임), 아니면 None."""
        return self.event_id(self.cur['block_id']) if self.cur else None


# 막힘 질문 정지 사실(12/23, IPC <prefix>/block_context → Jetson 4B 새 막힘 질문 stop_fact). 제어 정지 규칙(AMR-02 12/16):
# 감속 정지 = 앞·뒤 라이다 1.5 m, 즉시 정지 = 앞·뒤 라이다 0.5 m·전진 중 카메라 막힘·제자리 회전 1.0 m. 그 거리 + STOP_SLACK_M 안의 가장 가까운 값을 원인으로 본다.
STOP_LIMIT_M = {'deceleration': 1.5, 'emergency': 1.0}
STOP_SLACK_M = .3


# 조작 키(/amr/acs_drive_command, String) → 움직이던 쪽(12/28). 제자리 회전(left·right)·idle은 방향 없음
DRIVE_SIDE = {'forward': 'front', 'forward_left': 'front', 'forward_right': 'front', 'reverse': 'rear', 'reverse_left': 'rear', 'reverse_right': 'rear'}


def stop_direction(stop, front_m=None, rear_m=None, camera_m=None, drive=None):
    """(방향 'front'|'rear'|None, 거리 m 또는 None). front_m·rear_m: 앞·뒤 라이다 거리, camera_m: amr 막힘 판정 가장 가까운 거리(카메라는 앞만 봄).
    drive: 정지 때 누르고 있던 조작 키(DRIVE_SIDE). 그 쪽에 정지 거리 안의 값이 있으면 그 쪽을 고른다(12/28: 전진 키로 앞 1.49 m에 감속 정지했는데
    뒤 1.03 m가 더 가까워 '뒤'로 보냄). 없으면 예전처럼 정지 거리 안의 가장 가까운 값.
    정지 거리 안의 값이 없으면 (None, None): 사진 쪽 원인을 지어내지 않게 4B에는 '멈췄다'만 간다."""
    limit = STOP_LIMIT_M.get(stop, max(STOP_LIMIT_M.values())) + STOP_SLACK_M
    found = [(d, side) for d, side in ((front_m, 'front'), (rear_m, 'rear'), (camera_m, 'front'))
             if isinstance(d, (int, float)) and math.isfinite(d) and 0 < d <= limit]
    if not found:
        return None, None
    moving = [f for f in found if f[1] == DRIVE_SIDE.get(drive)]
    d, side = min(moving or found)
    return side, round(d, 1)


def block_context(block_id, stop, stop_ns, front_m=None, rear_m=None, camera_m=None, cause_ids=None, cause_bbox=None, drive=None):
    """Jetson에 보내는 막힘 정지 사실(JSON 한 줄). stop_ns: 멈춘 시각(IPC 수신, 카메라 stamp와 같은 시계).
    cause_ids·cause_bbox(12/23 2차): 그때 amr 막힘 판정이 막았다고 한 물체 번호와 첫 물체 상자(전송 사진 좌표). 앞쪽 정지일 때만 싣는다
    (카메라는 앞만 봄). 지금 Jetson은 쓰지 않는다(12/23 3차: 2차의 원인 고르기가 v3보다 나빠 되돌림, 기록·다음 시험용으로 싣기만)."""
    side, d = stop_direction(stop, front_m, rear_m, camera_m, drive)
    front = side == 'front'
    return dict(schema_version=1, block_id=block_id, stop=stop, stop_ns=stop_ns, direction=side, distance_m=d,
                lidar_front_m=front_m, lidar_rear_m=rear_m, camera_m=camera_m, drive=drive,
                cause_ids=list(cause_ids or []) if front else [], cause_bbox=cause_bbox if front else None)


PATH_STATES = {0: 'clear', 1: 'caution', 2: 'blocked'}


def path_block_item(msg):
    """amr_vision_msgs/PathBlock → PathBlockEvents·화면용 dict(NaN 거리는 None)."""
    nearest = float(msg.nearest_m)
    return dict(state=PATH_STATES.get(int(msg.state), 'clear'), block_id=int(msg.block_id), held_s=round(float(msg.held_s), 2),
                stamp_ns=msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec,
                nearest_m=round(nearest, 2) if math.isfinite(nearest) else None, widest_gap_m=round(float(msg.widest_gap_m), 2),
                visible_half_m=round(float(msg.visible_half_m), 2), blind_m=round(float(msg.blind_m), 2), points=int(msg.points),
                blind_hold=bool(msg.blind_hold), wall=bool(msg.wall), object_ids=list(msg.object_ids))


def _detail(answer):
    """4B 답에서 설명 줄만(막힘 여부는 amr이 정한다. status는 참고)."""
    return {k: answer.get(k) for k in ('see', 'implication', 'situation', 'expected', 'status')}
