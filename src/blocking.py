"""깊이 막힘 규칙(D). 물체 결과만으로 '앞길을 오래 막는 물체'를 찾고 상태를 넘긴다(VLM 없음).

대상: 앞길(|x| <= 0.45 m, 0.3~2.5 m) 안 가장 가까운 물체(src/situation.pick과 같음).
조건: 대상이 max_z_m 안 + 화면 폭을 채움(fill_gap < fill_gap_m) + 로봇이 서 있음(속도를 모르면 따지지 않음).
  fill_gap: 대상 거리 근처(-0.3~+0.6 m) 물체 박스가 가린 좌우 범위를 빼고 남은 가장 넓은 틈(±1.5 m 안).
  카메라는 0.5 m 앞에서 좌우 약 ±0.4 m만 보므로 화면 밖은 비었다고 친다. 그래서 이 값은 실제 옆 공간이 아니라
  '대상 옆으로 화면에 바닥이 보이느냐'를 잰다(11/12 349장면 확인, results/depth_hint_20261112).
같은 막힘: 같은 번호(나눈 조각은 원래 번호)이거나 번호가 바뀌어도 reuse_m 안 같은 자리.
상태: 조건이 이어진 시간(끊김 link_s까지 허용)으로 none → suspect(suspect_s) → blocked(event_s, 사람은 person_s)
  → still_blocked(repeat_s마다) → cleared(조건 밖 clear_s). 해제 뒤 reuse_s 안에 reuse_m 안에서 다시 막히면
  같은 block_id를 쓰고 reopened를 붙인다.
"""
import math
from src import situation as S

RANGE_M = 1.5           # 틈을 재는 좌우 범위
BAND = (-.3, .6)        # 대상 거리 기준 앞뒤 범위


def base_id(obj):
    """나눈 조각(o12-1)은 원래 번호(o12)로 센다."""
    return str(obj.get('id') or '').split('-')[0]


def fill_gap(target, objects, k):
    """대상 거리 근처 물체 박스가 가린 좌우 범위를 빼고 남은 가장 넓은 틈(m, ±1.5 m 안).
    k: 박스 좌표(전송 사진) 기준 카메라 K [fx,0,cx,0,fy,cy,...]."""
    zt = S._xz(target)[1]
    spans = []
    for o in objects:
        q = S._xz(o)
        if q is None or not (zt + BAND[0] <= q[1] <= zt + BAND[1]):
            continue
        cx, _, w, _ = o['bbox']
        spans.append(((cx - w / 2 - k[2]) * q[1] / k[0], (cx + w / 2 - k[2]) * q[1] / k[0]))
    x, best = -RANGE_M, 0.
    for a, b in sorted(spans):
        if a > x:
            best = max(best, min(a, RANGE_M) - x)
        x = max(x, b)
        if x >= RANGE_M:
            break
    return round(max(best, RANGE_M - x if x < RANGE_M else 0.), 2)


class BlockTracker:
    """update()에 물체 결과를 시각 순으로 넣으면 상태 dict를 돌려준다. 시각은 ns(촬영 시각)."""

    def __init__(self, max_z_m=.8, fill_gap_m=1.2, suspect_s=2., event_s=5., person_s=5., repeat_s=30., clear_s=3.,
                 link_s=1.5, reuse_s=30., reuse_m=.3, still_mps=.05):
        self.max_z_m, self.fill_gap_m = max_z_m, fill_gap_m
        self.suspect_s, self.event_s, self.person_s, self.repeat_s, self.clear_s = suspect_s, event_s, person_s, repeat_s, clear_s
        self.link_s, self.reuse_s, self.reuse_m, self.still_mps = link_s, reuse_s, reuse_m, still_mps
        self.next_id = 1
        self.cur = None          # 지금 막힘 후보(번호·시작·마지막 충족 시각·단계)
        self.last_clear = None   # (해제 시각, block_id, 위치 x, z) — 같은 자리 다시 막힘 묶기

    @classmethod
    def from_config(cls, cfg):
        keys = ('max_z_m', 'fill_gap_m', 'suspect_s', 'event_s', 'person_s', 'repeat_s', 'clear_s', 'link_s', 'reuse_s', 'reuse_m', 'still_mps')
        return cls(**{k: float(cfg[k]) for k in keys if k in cfg})

    def check(self, objects, k, speed_mps=None):
        """(대상 또는 None, 조건 충족 여부, fill_gap 또는 None)."""
        target, _ = S.pick(objects or [])
        if target is None or k is None:
            return target, False, None
        gap = fill_gap(target, objects, k)
        moving = speed_mps is not None and abs(speed_mps) >= self.still_mps
        ok = S._xz(target)[1] <= self.max_z_m and gap < self.fill_gap_m and not moving
        return target, ok, gap

    def update(self, stamp_ns, objects, k, speed_mps=None):
        """반환: dict(state none/suspect/blocked, transition None/suspect/blocked/still_blocked/cleared, block_id, held_s,
        reopened, object(대상 요약) 또는 None)."""
        target, ok, gap = self.check(objects, k, speed_mps)
        cur = self.cur
        # 같은 막힘: 같은 번호(조각은 원래 번호)이거나, 번호가 바뀌었어도 같은 자리(reuse_m 안). 추적 번호가 바뀌는 일이 잦다.
        ok_same = ok and cur is not None and (base_id(target) == cur['base'] or self._near(target, cur['object']))
        if cur is not None and ok_same:
            cur['last_ok'], cur['base'] = stamp_ns, base_id(target)
            cur['object'] = self._summary(target, gap)
        elif cur is not None and (stamp_ns - cur['last_ok']) / 1e9 > (self.clear_s if cur['stage'] != 'none' else self.link_s):
            # 조건이 오래 끊김: 단계가 있었으면 해제를 알린다.
            out = None
            if cur['stage'] != 'none':
                out = self._out(cur, 'none', 'cleared', stamp_ns)
                self.last_clear = (stamp_ns, cur['block_id'], cur['object']['x_m'], cur['object']['distance_m'])
            self.cur = cur = None
            if out is not None and not ok:
                return out
            if out is not None and ok:
                self._start(stamp_ns, target, gap)
                return out
        if cur is None:
            if not ok:
                return dict(state='none', transition=None, block_id=None, held_s=0., reopened=False, object=None)
            cur = self._start(stamp_ns, target, gap)
        held = (cur['last_ok'] - cur['start']) / 1e9
        need = self.person_s if cur['object']['class_id'] == 'person' else self.event_s
        transition = None
        if cur['stage'] == 'none' and held >= self.suspect_s:
            cur['stage'], transition = 'suspect', 'suspect'
        if cur['stage'] == 'suspect' and held >= need:
            cur['stage'], transition, cur['sent'] = 'blocked', 'blocked', stamp_ns
        elif cur['stage'] == 'blocked' and transition is None and (stamp_ns - cur['sent']) / 1e9 >= self.repeat_s and ok_same:
            cur['sent'], transition = stamp_ns, 'still_blocked'
        return self._out(cur, cur['stage'], transition, stamp_ns)

    def _start(self, stamp_ns, target, gap):
        obj = self._summary(target, gap)
        reopened, block_id = False, None
        if self.last_clear is not None:
            at, bid, x, z = self.last_clear
            if (stamp_ns - at) / 1e9 <= self.reuse_s and math.hypot(obj['x_m'] - x, obj['distance_m'] - z) <= self.reuse_m:
                reopened, block_id = True, bid
        if block_id is None:
            block_id, self.next_id = self.next_id, self.next_id + 1
        self.cur = dict(base=base_id(target), start=stamp_ns, last_ok=stamp_ns, stage='none', sent=None,
                        block_id=block_id, reopened=reopened, object=obj)
        return self.cur

    def _near(self, target, obj):
        x, z = S._xz(target)
        return math.hypot(x - obj['x_m'], z - obj['distance_m']) <= self.reuse_m

    @staticmethod
    def _summary(target, gap):
        x, z = S._xz(target)
        return dict(id=target.get('id'), class_id=target.get('class_id'), category=target.get('category'),
                    distance_m=round(z, 2), x_m=round(x, 2), fill_gap_m=gap, bbox=target.get('bbox'))

    @staticmethod
    def _out(cur, state, transition, stamp_ns):
        return dict(state=state, transition=transition, block_id=cur['block_id'], reopened=cur['reopened'],
                    held_s=round((cur['last_ok'] - cur['start']) / 1e9, 1), started_ns=cur['start'], stamp_ns=stamp_ns,
                    object=dict(cur['object']))


class BlockEvents:
    """IPC: <prefix>/block 상태와 4B 답(<prefix>/situation의 block_id)을 이벤트로 바꾼다(파일·토픽 쓰기는 부르는 쪽).
    blocked(막힘 5초, 1번) → blocked_detail(4B 설명, 막힘 뒤에 오면) / still_blocked(30초마다) → cleared(보낸 막힘만).
    4B 답이 막힘보다 먼저 오면 blocked 이벤트에 바로 넣는다."""

    def __init__(self):
        self.run_id = None
        self.sent = set()       # blocked를 보낸 event_id
        self.answers = {}       # event_id → 4B 답(막힘 전에 온 것)
        self.latest = None      # 최신 막힘 상태(화면용)

    def event_id(self, block_id):
        return f'block-{self.run_id}-{block_id}'

    def on_block(self, item):
        """반환: 보낼 이벤트 dict 목록."""
        self.run_id = item.get('run_id', self.run_id)
        self.latest = item
        t = item.get('transition')
        if t not in ('blocked', 'still_blocked', 'cleared'):
            return []
        eid = self.event_id(item['block_id'])
        base = dict(schema_version=1, kind=t, event_id=eid, block_id=item['block_id'], stamp_ns=item.get('stamp_ns'),
                    source_id=item.get('source_id'), blocked_s=item.get('held_s'))
        if t == 'blocked':
            self.sent.add(eid)
            answer = self.answers.pop(eid, None)
            return [dict(base, reopened=item.get('reopened', False), object=item.get('object'),
                         detail=_detail(answer) if answer else None)]
        if eid not in self.sent:
            return []
        if t == 'cleared':
            self.sent.discard(eid)
        return [base]

    def on_situation(self, item):
        """4B 답 dict(block_id 있을 때만 의미). 반환: 보낼 blocked_detail 목록(막힘을 이미 보냈을 때)."""
        bid = item.get('block_id')
        if bid is None or self.run_id is None:
            return []
        eid = self.event_id(bid)
        answer = dict(item.get('answer') or {}, status=item.get('status'))
        if eid in self.sent:
            return [dict(schema_version=1, kind='blocked_detail', event_id=eid, block_id=bid,
                         stamp_ns=(item.get('stamps_ns') or [None])[-1], source_id=item.get('source_id'), detail=_detail(answer))]
        self.answers[eid] = answer
        while len(self.answers) > 20:
            self.answers.pop(next(iter(self.answers)))
        return []

    def active_block(self):
        """지금 의심·막힘이면 그 event_id(4B 이상 이벤트에 붙임), 아니면 None."""
        if self.latest and self.latest.get('state') in ('suspect', 'blocked'):
            return self.event_id(self.latest['block_id'])
        return None


class PathBlockEvents:
    """IPC: amr 막힘 판정(/amr/vision/path_block, amr_vision_msgs/PathBlock, 11/13 VLM·amr 합의 A안)을 이벤트로 바꾼다.
    amr은 점구름으로 CAUTION(통로에 장애물) / BLOCKED(보이는 빈 틈 0.9 m 미만이 1초, 사각 유지 포함)를 판정하고
    막힘 구간마다 block_id를 낸다. VLM은 그 상태로 이벤트만 만든다(파일·토픽 쓰기는 부르는 쪽).
    blocked: BLOCKED가 event_s 이어지면 구간마다 1번(ACS용, 지나가는 사람 1초 막힘은 거름). still_blocked: 그 뒤 BLOCKED 중 repeat_s마다.
    cleared: 이벤트를 보낸 구간이 끝나면(CLEAR 또는 번호가 바뀜). blocked_detail: 그 구간 4B 답(설명용, BlockEvents와 같음).
    item: dict(state 'clear'|'caution'|'blocked', block_id, held_s, stamp_ns, 그 밖 amr 값·설명)."""

    def __init__(self, event_s=5., repeat_s=30., run_id=None):
        import uuid
        self.event_s, self.repeat_s = float(event_s), float(repeat_s)
        # amr을 다시 켜면 block_id가 1부터 다시 시작하므로 IPC 실행마다 다른 앞머리를 붙인다.
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.cur = None       # 지금 구간: block_id, 처음 시각, BLOCKED 시작 시각, 보냄 여부·시각, 마지막 시각
        self.answers = {}     # event_id → 4B 답(막힘 이벤트 전에 온 것)
        self.latest = None    # 최신 상태(화면용)

    def event_id(self, block_id):
        return f'path-{self.run_id}-{block_id}'

    def on_block(self, item):
        """반환: 보낼 이벤트 dict 목록."""
        self.latest = item
        out, t, bid = [], item['stamp_ns'] / 1e9, item['block_id']
        if self.cur is not None and (item['state'] == 'clear' or bid != self.cur['block_id']):
            if self.cur['sent']:
                out.append(self._event('cleared', self.cur['block_id'], item, blocked_s=round(self.cur['last'] - self.cur['blocked_since0'], 1)))
            self.cur = None
        if item['state'] == 'clear' or not bid:
            return out
        if self.cur is None:
            self.cur = dict(block_id=bid, blocked_since=None, blocked_since0=None, sent=False, sent_at=None, last=t)
        cur = self.cur
        cur['last'] = t
        if item['state'] != 'blocked':
            cur['blocked_since'] = None  # 주의로 내려가면 막힘 시간을 다시 센다
            return out
        if cur['blocked_since'] is None:
            cur['blocked_since'] = t - float(item.get('held_s') or 0.)  # amr이 센 BLOCKED 시간(앞 메시지를 놓쳐도 맞게)
            if cur['blocked_since0'] is None:
                cur['blocked_since0'] = cur['blocked_since']
        held = t - cur['blocked_since']
        if not cur['sent'] and held >= self.event_s:
            cur['sent'], cur['sent_at'] = True, t
            answer = self.answers.pop(self.event_id(bid), None)
            out.append(self._event('blocked', bid, item, blocked_s=round(held, 1), detail=_detail(answer) if answer else None,
                                   **{k: item.get(k) for k in ('nearest_m', 'widest_gap_m', 'visible_half_m', 'blind_m', 'blind_hold',
                                                                'wall', 'points', 'object_ids', 'objects')}))
        elif cur['sent'] and t - cur['sent_at'] >= self.repeat_s:
            cur['sent_at'] = t
            out.append(self._event('still_blocked', bid, item, blocked_s=round(t - cur['blocked_since0'], 1), nearest_m=item.get('nearest_m')))
        return out

    def _event(self, kind, bid, item, **extra):
        return dict(schema_version=1, kind=kind, source='amr_path_block', event_id=self.event_id(bid), block_id=bid,
                    stamp_ns=item.get('stamp_ns'), source_id=item.get('source_id'), **extra)

    def on_situation(self, item):
        """4B 답 dict(block_id = amr block_id). 반환: 보낼 blocked_detail 목록(막힘을 이미 보냈을 때)."""
        bid = item.get('block_id')
        if bid is None:
            return []
        eid = self.event_id(bid)
        answer = dict(item.get('answer') or {}, status=item.get('status'))
        if self.cur is not None and self.cur['block_id'] == bid and self.cur['sent']:
            return [dict(schema_version=1, kind='blocked_detail', source='amr_path_block', event_id=eid, block_id=bid,
                         stamp_ns=(item.get('stamps_ns') or [None])[-1], source_id=item.get('source_id'), detail=_detail(answer))]
        self.answers[eid] = answer
        while len(self.answers) > 20:
            self.answers.pop(next(iter(self.answers)))
        return []

    def active_block(self):
        """지금 주의·막힘이면 그 event_id(4B 이상 이벤트에 붙임), 아니면 None."""
        if self.latest and self.latest.get('state') in ('caution', 'blocked') and self.latest.get('block_id'):
            return self.event_id(self.latest['block_id'])
        return None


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
    """4B 답에서 설명 줄만(막힘 여부는 D가 정한다. status는 참고)."""
    return {k: answer.get(k) for k in ('see', 'implication', 'situation', 'expected', 'status')}
