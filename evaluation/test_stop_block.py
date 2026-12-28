"""정지 완료 신호로 시작하는 막힘(src/blocking.StopBlockEvents, block_trigger stop, 11/25)의 ROS·모델 없는 단위 검사.

제어 신호(Bool 둘, 10Hz)를 0.1초 간격으로 흉내 내 이벤트 순서·번호를 본다. Jetson BlockQuestions가 중계 값으로 멈춘 순간 사진을 잡는지,
path_block 방식이 바꾸기 전(c817a93)과 같은지(git에서 그 코드를 꺼내 무작위 순서로 비교)도 본다.
"""
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src import blocking as B  # noqa: E402
import event_forwarder as F  # noqa: E402

S = 1_000_000_000
T0 = 1_000_000 * S  # 카메라 시계(ns)
BEFORE = 'c817a93'


class StopContextTests(unittest.TestCase):
    """막힘 정지 사실(12/23 block_context): 정지 거리 안의 가장 가까운 앞·뒤 값."""
    def test_direction(self):
        self.assertEqual(B.stop_direction('deceleration', 1.46, 3.0), ('front', 1.5))
        self.assertEqual(B.stop_direction('deceleration', 4.0, 1.2), ('rear', 1.2))
        self.assertEqual(B.stop_direction('emergency', 1.4, None, .43), ('front', .4))
        self.assertEqual(B.stop_direction('emergency', 1.6, 2.0), (None, None))   # 즉시 정지 1.0 + 0.3 밖: 카메라 막힘 등
        self.assertEqual(B.stop_direction('deceleration', float('nan'), float('inf')), (None, None))
        self.assertEqual(B.stop_direction(None, 1.7, None), ('front', 1.7))
        # 12/28: 전진 키로 앞 1.49 m 감속 정지, 뒤 1.03 m가 더 가까움 → 누른 쪽(앞). 키가 없거나 회전이면 예전처럼 가까운 쪽
        self.assertEqual(B.stop_direction('deceleration', 1.49, 1.03, drive='forward_left'), ('front', 1.5))
        self.assertEqual(B.stop_direction('deceleration', 1.49, 1.03), ('rear', 1.0))
        self.assertEqual(B.stop_direction('deceleration', 1.49, 1.03, drive='left'), ('rear', 1.0))
        self.assertEqual(B.stop_direction('emergency', 2.5, .99, drive='forward'), ('rear', 1.0))   # 앞은 정지 거리 밖: 뒤 그대로
        self.assertEqual(B.block_context(1, 'deceleration', 5, 1.49, 1.03, drive='reverse')['direction'], 'rear')

    def test_context(self):
        c = B.block_context(3, 'deceleration', 123, 1.4, 5.0, None, ['o12'], [1, 2, 3, 4])
        self.assertEqual((c['block_id'], c['stop'], c['stop_ns'], c['direction'], c['distance_m']), (3, 'deceleration', 123, 'front', 1.4))
        self.assertEqual((c['cause_ids'], c['cause_bbox']), (['o12'], [1, 2, 3, 4]))
        json.dumps(c)
        c = B.block_context(3, 'deceleration', 123, 4.0, 1.2, None, ['o12'], [1, 2, 3, 4])  # 뒤쪽 정지: 앞 카메라 물체는 원인이 아님
        self.assertEqual((c['direction'], c['cause_ids'], c['cause_bbox']), ('rear', [], None))

    def test_amr_cause(self):
        ev = B.StopBlockEvents()
        self.assertEqual(ev.amr_cause(0.), (None, [], None))
        ev.on_amr(dict(state='blocked', nearest_m=.6, object_ids=['o5'], objects=[dict(id='o5'), dict(id='o5', bbox=[1, 2, 3, 4])]), 10.)
        self.assertEqual(ev.amr_cause(10.5), (.6, ['o5'], [1, 2, 3, 4]))
        self.assertEqual(ev.amr_cause(12.), (None, [], None))   # 오래됨


class StopTests(unittest.TestCase):
    def setUp(self):
        self.ev = B.StopBlockEvents(run_id='r')
        self.t, self.out, self.relays = 0., [], []

    def play(self, seconds, dec=False, emg=False):
        """0.1초마다 두 신호를 준다(None = 안 옴). 0.2초마다 타이머. 나온 이벤트 (kind, event_id) 목록."""
        out = []
        for _ in range(round(seconds * 10)):
            self.t = round(self.t + .1, 3)
            stamp = T0 + int(self.t * S)
            for kind, value in (('deceleration', dec), ('emergency', emg)):
                if value is not None:
                    out += self.ev.on_stop(kind, value, self.t, stamp, 'cam')
            if round(self.t * 10) % 2 == 0:
                out += self.ev.step(self.t, stamp, 'cam')
                self.relays.append(self.ev.relay(self.t, stamp))
        self.out += out
        return [(e['kind'], e['event_id']) for e in out]

    def stamps(self, kind):
        return [round((e['stamp_ns'] - T0) / S, 2) for e in self.out if e['kind'] == kind]

    def test_deceleration_stop_and_clear(self):
        self.assertEqual(self.play(2), [])
        self.assertEqual(self.play(.1, dec=True), [('blocked', 'path-r-1')])  # 5초를 기다리지 않음
        self.assertEqual(self.play(9.9, dec=True), [])
        self.assertEqual(self.play(.9), [])
        self.assertEqual(self.play(1), [('cleared', 'path-r-1')])
        self.assertEqual(self.play(5), [])
        self.assertEqual((self.stamps('blocked'), self.stamps('cleared')), ([2.1], [12.1]))  # cleared 시각 = False가 된 때
        self.assertEqual([e['blocked_s'] for e in self.out], [0., 10.])
        self.assertEqual([e['stop_type'] for e in self.out], ['deceleration'] * 2)
        self.assertEqual({e['source'] for e in self.out}, {'amr_control'})

    def test_emergency_stop(self):
        self.play(1)
        self.assertEqual(self.play(1, emg=True), [('blocked', 'path-r-1')])
        self.assertEqual(self.play(2), [('cleared', 'path-r-1')])
        self.assertEqual([e['stop_type'] for e in self.out], ['emergency'] * 2)

    def test_deceleration_to_emergency_is_one_block(self):
        self.play(1)
        self.assertEqual(self.play(3, dec=True), [('blocked', 'path-r-1')])
        self.assertEqual(self.play(.7), [])                 # 감속 False, 모터 정지 확인 중
        self.assertEqual(self.ev.active_block(), 'path-r-1')
        self.assertEqual(self.play(5, emg=True), [])
        self.assertEqual(self.play(2), [('cleared', 'path-r-1')])
        self.assertEqual([e['stop_type'] for e in self.out], ['deceleration', 'emergency'])
        self.assertEqual(self.out[-1]['blocked_s'], 8.7)

    def test_gap_longer_than_clear_is_two_blocks(self):
        self.play(1)
        self.play(3, dec=True)
        self.assertEqual(self.play(1.3), [('cleared', 'path-r-1')])
        self.assertEqual(self.play(1, emg=True), [('blocked', 'path-r-2')])

    def test_still_blocked(self):
        self.play(1)
        self.play(.1, dec=True)
        out = self.play(75, dec=True)
        self.assertEqual(out, [('still_blocked', 'path-r-1')] * 2)
        self.assertEqual([e['blocked_s'] for e in self.out if e['kind'] == 'still_blocked'], [30., 60.])

    def test_flicker(self):
        self.play(1)
        self.play(2, dec=True)
        self.assertEqual(self.play(.5) + self.play(2, dec=True), [])
        self.assertEqual(self.play(1.2), [('cleared', 'path-r-1')])

    def test_signal_lost_and_back(self):
        for back, after in ((True, []), (False, [('cleared', 'path-r-1')])):
            with self.subTest(back=back):
                self.setUp()
                self.play(1)
                self.play(2, dec=True)
                self.assertEqual(self.play(40, dec=None, emg=None), [])  # 모름: still_blocked도 cleared도 없음
                self.assertEqual(self.ev.active_block(), 'path-r-1')
                self.assertEqual(self.ev.status(self.t)[1], dict(deceleration=None, emergency=None))
                if back:  # 같은 막힘을 잇고, 밀린 still_blocked는 한 번
                    self.assertEqual(self.play(2, dec=True), [('still_blocked', 'path-r-1')])
                    self.assertEqual(self.play(2), [('cleared', 'path-r-1')])
                else:     # 돌아온 False가 1초 이어진 뒤
                    self.assertEqual(self.play(.9), [])
                    self.assertEqual(self.play(1), after)

    def test_stale_limit(self):
        self.play(1)
        self.play(1, dec=True)
        self.play(1, dec=None, emg=None)
        self.assertEqual(self.ev.status(self.t)[1], dict(deceleration=True, emergency=False))  # 1초까지는 아는 값
        self.play(.1, dec=None, emg=None)
        self.assertEqual(self.ev.status(self.t)[1], dict(deceleration=None, emergency=None))

    def test_stopped_while_lost_is_new_block(self):
        self.play(1)
        self.assertEqual(self.play(5, dec=None, emg=None), [])
        self.assertEqual(self.play(1, dec=True), [('blocked', 'path-r-1')])  # 끊긴 사이에 멈춤

    def test_one_topic_lost(self):
        # True인 신호가 살아 있으면 막힘 유지·still_blocked
        self.play(1)
        self.play(.1, dec=True)
        self.assertEqual(self.play(31, dec=True, emg=None), [('still_blocked', 'path-r-1')])
        # True가 False로 바뀌어도 나머지가 모름이면 cleared 없음. 돌아와 False면 1초 뒤
        self.assertEqual(self.play(10, dec=False, emg=None), [])
        self.assertEqual(self.ev.active_block(), 'path-r-1')
        self.assertEqual(self.play(.9) + self.play(.4), [('cleared', 'path-r-1')])
        # 막고 있던 신호만 끊김(나머지는 False): 모름이라 아무것도 내지 않음
        self.play(1, dec=True)
        self.assertEqual(self.play(40, dec=None, emg=False), [])
        self.assertEqual(self.play(1, dec=True, emg=False), [('still_blocked', 'path-r-2')])
        self.play(2)
        # 한 신호가 끊긴 채로도 다른 신호의 정지는 새 막힘
        self.play(3, dec=None)
        self.assertEqual(self.play(1, dec=None, emg=True), [('blocked', 'path-r-3')])

    def test_topic_that_never_came(self):
        self.play(1, emg=None)
        self.assertEqual(self.play(2, dec=True, emg=None), [('blocked', 'path-r-1')])
        self.assertEqual(self.play(20, emg=None), [])  # 다른 신호를 한 번도 못 받음: cleared 없음

    def test_already_stopped_at_start(self):
        self.assertEqual(self.play(40, dec=True), [])  # blocked·still_blocked 없음
        self.assertIsNone(self.ev.active_block())
        self.assertEqual({(r['state'], r['block_id']) for r in self.relays}, {('clear', 0)})  # Jetson에도 막힘으로 보내지 않음
        self.assertEqual(self.play(.5) + self.play(2, emg=True), [])  # 감속 → 긴급 전환도 같은 정지
        self.assertEqual(self.play(3), [])                            # cleared 없음
        self.assertEqual(self.play(1, dec=True), [('blocked', 'path-r-1')])

    def test_first_value_decides_each_topic(self):
        self.play(2, emg=None)                                          # 감속은 False로 시작
        self.assertEqual(self.play(2, emg=True), [])                    # 긴급은 처음 받은 값이 True → 시작 때 이미 멈춤
        self.assertEqual(self.play(2), [])
        self.assertEqual(self.play(1, emg=True), [('blocked', 'path-r-1')])
        self.setUp()
        self.assertEqual(self.play(5, dec=None, emg=None), [])          # 받기 전은 모름
        self.assertEqual(self.play(1, dec=True), [])
        self.setUp()
        self.play(1, emg=None)
        self.play(1, dec=True, emg=None)
        self.assertEqual(self.play(.5, emg=True), [])                   # 막힘 중 처음 온 긴급 True는 같은 막힘
        self.assertEqual(self.play(2), [('cleared', 'path-r-1')])

    def test_lost_while_ignored(self):
        self.play(2, dec=True)
        self.play(5, dec=None, emg=None)
        self.assertEqual(self.play(5, dec=True) + self.play(3), [])
        self.assertEqual(self.play(1, dec=True), [('blocked', 'path-r-1')])

    def test_two_stops(self):
        self.play(1)
        out = []
        for _ in range(2):
            out += self.play(2, dec=True) + self.play(3)
        self.assertEqual(out, [('blocked', 'path-r-1'), ('cleared', 'path-r-1'), ('blocked', 'path-r-2'), ('cleared', 'path-r-2')])
        self.assertNotEqual(B.StopBlockEvents().run_id, B.StopBlockEvents().run_id)  # IPC 실행마다 다른 앞머리

    def answer(self, bid, tag, see='box'):
        item = dict(block_id=bid, status='normal', answer=dict(see=see), stamps_ns=[tag - S, tag], source_id='cam', block_stamp_ns=tag)
        return [(e['kind'], e['event_id'], e['detail']['see'], e['source']) for e in self.ev.on_situation(item)]

    def test_answer_during_and_after_block(self):
        self.play(1)
        self.play(2, dec=True)
        self.assertEqual(self.answer(1, self.relays[-1]['stamp_ns'], 'in'), [('blocked_detail', 'path-r-1', 'in', 'amr_control')])
        self.play(3)
        self.assertEqual(self.answer(1, T0 + int(1.2 * S)), [])  # 이미 설명이 감
        self.play(2, dec=True)
        tag = next(r['stamp_ns'] for r in self.relays if r['block_id'] == 2)
        self.play(3)
        self.assertEqual(self.out[-1]['kind'], 'cleared')
        self.assertEqual(self.answer(2, tag, 'late'), [('blocked_detail', 'path-r-2', 'late', 'amr_control')])  # cleared 뒤에 옴
        self.assertEqual(self.answer(2, tag), [])
        self.assertEqual(self.answer(2, T0 + 500 * S), [])  # 구간 밖
        self.assertEqual(self.answer(9, tag), [])

    def test_amr_restart_does_not_touch_block(self):
        self.play(1)
        self.ev.on_session('a')
        self.play(2, dec=True)
        self.assertEqual(self.ev.on_session('b'), [])
        self.assertEqual((self.ev.run_id, self.ev.active_block()), ('r', 'path-r-1'))
        self.assertEqual(self.play(2, dec=True) + self.play(2), [('cleared', 'path-r-1')])

    AMR = dict(state='blocked', block_id=7, held_s=3., stamp_ns=1, nearest_m=.42, widest_gap_m=.3, visible_half_m=.7, blind_m=.5, blind_hold=False,
               wall=False, points=70, object_ids=['o1'], objects=[dict(id='o1', class_id='obstacle', distance_m=.42, bbox=[1, 2, 3, 4])])

    def test_amr_values(self):
        for item, age, filled in ((self.AMR, .5, True), (dict(self.AMR, state='caution'), 1., True), (self.AMR, 1.3, False),
                                  (dict(self.AMR, state='clear'), .1, False), (None, 0, False)):
            with self.subTest(item=item and item['state'], age=age):
                self.setUp()
                self.play(2)
                if item:
                    self.ev.on_amr(item, self.t + .1 - age)
                self.play(.1, dec=True)
                got = {k: self.out[0][k] for k in B.AMR_KEYS}
                self.assertEqual(got, {k: self.AMR[k] for k in B.AMR_KEYS} if filled else dict.fromkeys(B.AMR_KEYS))
                flat = F.to_acs_flat(self.out[0], dict(manufacturer='HANA_AI', serial_number='HA-AMR-002'))
                self.assertEqual(flat['target'], dict(class_id='obstacle', distance_m=.42) if filled else None)
                self.assertEqual((flat['kind'], flat['event_id'], flat['schema_version'], len(flat)), ('blocked', 'path-r-1', 1, 15))

    def test_relay_and_jetson_questions(self):
        """중계 값을 Jetson BlockQuestions에 그대로: 정지마다 한 번, 멈춘 순간 사진 3장, 모름·깜빡임·전환에서 다시 묻지 않음."""
        from scripts.jetson_situation import BlockQuestions
        q, asked, seen = BlockQuestions(), [], 0
        frames, pngs, objects = [], {}, {}

        def run(seconds, **kw):
            nonlocal seen
            for _ in range(round(seconds * 5)):
                self.play(.2, **kw)
                key = f'c:{self.t:.1f}'
                frames.append((T0 + int(self.t * S), self.t, key))
                pngs[key], objects[key] = key, [dict(id='d0')]
                q.on_image(frames[-1], key)
                for r in self.relays[seen:]:
                    if q.on_block(r['block_id'], r['state'] == 'blocked', r['stamp_ns'], r['held_s'], self.t, frames[-20:], pngs):
                        asked.append(r['block_id'])
                seen = len(self.relays)
                q.update(self.t, frames[-1][0], objects, [], None)
        run(5)
        run(6, dec=True)
        cap = q.turn()
        self.assertEqual((cap['block_id'], [p[2] for p in cap['picks']]), (1, ['c:3.0', 'c:4.0', 'c:5.0']))  # 5.1초에 멈춤
        self.assertEqual(self.answer(1, cap['tag_ns'])[0][:2], ('blocked_detail', 'path-r-1'))
        q.asked_question(cap)
        q.asked_question()
        run(.6)
        run(4, emg=True)
        run(8, dec=None, emg=None)  # 모름: 같은 번호 BLOCKED를 계속 보냄
        run(3, emg=True)
        run(3)
        self.assertEqual(asked, [1])
        run(3, dec=True)
        self.assertEqual(asked, [1, 2])
        # IPC를 다시 켬: 번호가 다시 1부터지만 CLEAR·0부터 보내므로 다시 묻는다
        self.ev, self.relays, seen = B.StopBlockEvents(run_id='s'), [], 0
        run(2)
        run(2, emg=True)
        self.assertEqual(asked, [1, 2, 1])
        self.assertEqual({r['state'] for r in self.relays}, {'clear', 'blocked'})
        self.assertTrue(all(r['held_s'] >= 0 for r in self.relays))

    def test_relay_never_pauses(self):
        self.play(3)
        self.play(3, dec=True)
        self.play(10, dec=None, emg=None)
        stamps = [r['stamp_ns'] for r in self.relays]
        self.assertLessEqual(max(b - a for a, b in zip(stamps, stamps[1:])), .25 * S)  # BlockQuestions gap_new_s 2초보다 짧음
        self.assertEqual((self.relays[-1]['state'], self.relays[-1]['block_id']), ('blocked', 1))  # 모름: 마지막으로 아는 상태


class PathBlockUnchangedTests(unittest.TestCase):
    def test_same_as_before(self):
        """path_block 방식: 무작위 판정·4B 답·amr 재시작 순서에서 바꾸기 전 코드와 이벤트가 글자까지 같음."""
        try:
            out = subprocess.run(['git', '-c', f'safe.directory={ROOT.as_posix()}', 'show', f'{BEFORE}:src/blocking.py'], cwd=ROOT, capture_output=True)
        except OSError:
            out = None
        if out is None or out.returncode:
            self.skipTest(f'git 커밋 {BEFORE}을 꺼낼 수 없음')
        old = dict(__name__='old_blocking')
        exec(compile(out.stdout.decode('utf-8'), BEFORE, 'exec'), old)
        total = 0
        for seed in range(60):
            rnd = random.Random(seed)
            ids = itertools.count()
            old['_detail'].__globals__['uuid'] = type('U', (), dict(uuid4=staticmethod(lambda: type('H', (), dict(hex=f'{next(ids):08x}')))))
            new_ids = itertools.count()
            saved, B.uuid = B.uuid, type('U', (), dict(uuid4=staticmethod(lambda: type('H', (), dict(hex=f'{next(new_ids):08x}')))))
            try:
                a, b = old['PathBlockEvents'](5., 30., 'r'), B.PathBlockEvents(5., 30., 'r')
                t, bid, state, since, results = 0., 0, 'clear', 0., [[], []]
                for _ in range(700):
                    t += .2
                    if rnd.random() < .04:
                        new = rnd.choice(('clear', 'caution', 'blocked', 'blocked'))
                        if state == 'clear' and new != 'clear':
                            bid += 1
                        if new != state:
                            state, since = new, t
                    session = None
                    if rnd.random() < .004:
                        session, bid, state = f's{t}', 0, 'clear'
                    item = dict(state=state, block_id=bid, held_s=round(t - since, 2), stamp_ns=int(t * S), source_id='c', nearest_m=.5, objects=[], points=3)
                    answer = dict(block_id=rnd.randint(1, max(1, bid)), status='normal', answer=dict(see='x'), stamps_ns=[int((t - 1) * S)], source_id='c',
                                  **({'block_stamp_ns': int((t - rnd.random() * 8) * S)} if rnd.random() < .7 else {})) if rnd.random() < .05 else None
                    for ev, got in ((a, results[0]), (b, results[1])):
                        if session:
                            got += ev.on_session(session)
                        got += ev.on_block(item)
                        if answer:
                            got += ev.on_situation(answer)
                        got.append(ev.active_block())
                self.assertEqual(json.dumps(results[0]), json.dumps(results[1]))
                total += sum(isinstance(r, dict) for r in results[0])
            finally:
                B.uuid = saved
        self.assertGreater(total, 500)  # 비교한 이벤트가 충분히 있음


if __name__ == '__main__':
    unittest.main()
