"""앞길 막힘 이벤트(src/blocking.PathBlockEvents)의 ROS·모델 없는 단위 검사.

amr 막힘 판정 상태 순서(주의 → 막힘 5초 → 30초마다 → 해제), 놓친 메시지, 번호 바뀜, 4B 설명 붙이기를 본다.
"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import blocking as B

S = 1_000_000_000


class PathBlockEventTests(unittest.TestCase):
    """amr 막힘 판정(/amr/vision/path_block, 11/13 A안) → 이벤트."""
    def item(self, t, state, bid, held):
        return dict(state=state, block_id=bid, held_s=held, stamp_ns=int(t * S), nearest_m=.5, widest_gap_m=.3, object_ids=['o5'],
                    objects=[dict(id='o5', class_id='obstacle')])

    def run_seq(self, ev, seq):
        out = []
        for t, state, bid, held in seq:
            out += [(t, e['kind'], e['event_id']) for e in ev.on_block(self.item(t, state, bid, held))]
        return out

    def test_caution_blocked_event_repeat_clear(self):
        ev = B.PathBlockEvents(run_id='r')
        seq = [(0., 'caution', 1, 0.), (1., 'blocked', 1, 0.), (3., 'blocked', 1, 2.), (6., 'blocked', 1, 5.)]
        seq += [(t, 'blocked', 1, t - 1) for t in range(7, 40)] + [(40., 'clear', 0, 0.)]
        out = self.run_seq(ev, seq)
        self.assertEqual([(t, k) for t, k, _ in out], [(6., 'blocked'), (36, 'still_blocked'), (40., 'cleared')])
        self.assertEqual({e for _, _, e in out}, {'path-r-1'})

    def test_short_block_or_caution_never_events(self):
        ev = B.PathBlockEvents(run_id='r')
        seq = [(0., 'caution', 1, 0.), (1., 'blocked', 1, 0.), (3., 'blocked', 1, 2.), (4., 'caution', 1, 0.), (6., 'blocked', 1, 0.),
               (9., 'blocked', 1, 3.), (10., 'clear', 0, 0.)]
        self.assertEqual(self.run_seq(ev, seq), [])  # 주의로 내려가면 막힘 시간을 다시 센다, 5초 못 채움

    def test_missed_messages_use_amr_held_time(self):
        ev = B.PathBlockEvents(run_id='r')
        self.assertEqual([k for _, k, _ in self.run_seq(ev, [(10., 'blocked', 2, 6.)])], ['blocked'])

    def test_new_block_id_ends_previous(self):
        ev = B.PathBlockEvents(run_id='r')
        out = self.run_seq(ev, [(0., 'blocked', 1, 5.), (1., 'blocked', 2, 0.)])
        self.assertEqual([(k, e) for _, k, e in out], [('blocked', 'path-r-1'), ('cleared', 'path-r-1')])

    def test_detail_after_cleared(self):
        """11/23: 설명 없이 blocked를 보낸 막힘이 먼저 풀려도 4B 답은 blocked_detail로 감(blocked → cleared → blocked_detail)."""
        ev = B.PathBlockEvents(run_id='r')
        self.run_seq(ev, [(0., 'blocked', 2, 0.), (5.2, 'blocked', 2, 5.2)])
        self.assertEqual(self.run_seq(ev, [(7., 'clear', 0, 0.)]), [(7., 'cleared', 'path-r-2')])
        out = ev.on_situation(dict(block_id=2, status='normal', answer=dict(see='box', situation='Box stays'), stamps_ns=[5], source_id='cam'))
        self.assertEqual([(e['kind'], e['event_id'], e['detail']['see'], e['stamp_ns']) for e in out], [('blocked_detail', 'path-r-2', 'box', 5)])
        self.assertEqual(ev.on_situation(dict(block_id=2, status='normal', answer=dict(see='again'))), [])  # 한 번만

    def test_no_detail_for_unsent_or_described_block(self):
        ev = B.PathBlockEvents(run_id='r')
        self.run_seq(ev, [(0., 'blocked', 4, 0.), (2., 'clear', 0, 0.)])  # 5초 안 된 막힘: blocked 안 보냄
        self.assertEqual(ev.on_situation(dict(block_id=4, status='normal', answer=dict(see='x'))), [])
        ev.on_situation(dict(block_id=5, status='normal', answer=dict(see='first')))  # 막힘 이벤트 전에 온 답 → blocked에 들어감
        out = self.run_seq(ev, [(10., 'blocked', 5, 0.), (15.1, 'blocked', 5, 5.1), (16., 'clear', 0, 0.)])
        self.assertEqual([k for _, k, _ in out], ['blocked', 'cleared'])
        self.assertNotIn('path-r-5', ev.waiting)  # 이미 설명이 간 막힘은 기다리지 않음

    def test_waiting_limit(self):
        ev = B.PathBlockEvents(run_id='r')
        for bid in range(1, 26):
            t = bid * 10.
            self.run_seq(ev, [(t, 'blocked', bid, 0.), (t + 5.1, 'blocked', bid, 5.1), (t + 6., 'clear', 0, 0.)])
        self.assertEqual(len(ev.waiting), 20)
        self.assertEqual(ev.on_situation(dict(block_id=1, status='normal', answer=dict(see='old'))), [])  # 오래된 것은 버림

    def test_situation_detail_before_and_after(self):
        ev = B.PathBlockEvents(run_id='r')
        ev.on_block(self.item(0., 'blocked', 3, 1.))
        self.assertEqual(ev.active_block(), 'path-r-3')
        self.assertEqual(ev.on_situation(dict(block_id=3, status='normal', answer=dict(see='box'))), [])
        first = ev.on_block(self.item(5., 'blocked', 3, 6.))
        self.assertEqual(first[0]['detail']['see'], 'box')
        self.assertEqual(first[0]['objects'], [dict(id='o5', class_id='obstacle')])
        later = ev.on_situation(dict(block_id=3, status='abnormal', answer=dict(see='tray'), stamps_ns=[1]))
        self.assertEqual((later[0]['kind'], later[0]['detail']['see']), ('blocked_detail', 'tray'))


class AmrRestartTests(unittest.TestCase):
    """amr 재시작(11/23): block_id가 1부터 다시 시작해도 event_id가 안 겹치고, 예전 4B 답이 새 막힘에 안 붙음."""

    def setUp(self):
        self.ev = B.PathBlockEvents(run_id='r')
        self.assertEqual(self.ev.on_session('s1'), [])  # 처음 받은 값은 재시작이 아님
        self.assertEqual(self.ev.run_id, 'r')

    def feed(self, *seq):
        return [(e['kind'], e['event_id']) for t, state, bid, held in seq
                for e in self.ev.on_block(dict(state=state, block_id=bid, held_s=held, stamp_ns=int(t * S)))]

    def restart(self, session='s2'):
        out = [(e['kind'], e['event_id']) for e in self.ev.on_session(session)]
        self.new = self.ev.run_id
        self.assertNotEqual(self.new, 'r')
        return out

    def answer(self, bid, last_t, see='box', **kw):
        item = dict(block_id=bid, status='normal', answer=dict(see=see), stamps_ns=[int((last_t - b) * S) for b in (2, 1, 0)], **kw)
        return [(e['kind'], e['event_id'], e['detail']['see']) for e in self.ev.on_situation(item)]

    def test_ids_do_not_repeat(self):
        self.assertEqual(self.feed((0, 'blocked', 1, 0), (5.1, 'blocked', 1, 5.1), (7, 'clear', 1, 0)),
                         [('blocked', 'path-r-1'), ('cleared', 'path-r-1')])
        self.assertEqual(self.restart(), [])  # 이미 풀린 막힘은 다시 cleared를 내지 않음
        self.assertEqual(self.feed((20, 'blocked', 1, 0), (25.1, 'blocked', 1, 5.1), (27, 'clear', 1, 0)),
                         [('blocked', f'path-{self.new}-1'), ('cleared', f'path-{self.new}-1')])

    def test_same_number_restart_while_blocked(self):
        """막힘 중 재시작, 번호도 같음(1→1): 예전 번호로 cleared, 새 막힘은 새 번호(번호가 줄지 않아도 알아챔)."""
        self.feed((0, 'blocked', 1, 0), (5.1, 'blocked', 1, 5.1), (8, 'blocked', 1, 8))
        self.assertEqual(self.restart(), [('cleared', 'path-r-1')])
        self.assertIsNone(self.ev.active_block())  # 새 amr의 막힘 판정이 오기 전에는 없는 번호를 붙이지 않음
        self.assertEqual(self.feed((20, 'caution', 1, 0), (21, 'blocked', 1, 0)), [])
        self.assertEqual(self.ev.active_block(), f'path-{self.new}-1')
        self.assertEqual(self.feed((26.1, 'blocked', 1, 5.1), (28, 'clear', 1, 0)),
                         [('blocked', f'path-{self.new}-1'), ('cleared', f'path-{self.new}-1')])

    def test_new_amr_block_before_status(self):
        """새 amr의 막힘 판정이 실행 번호(1초마다)보다 먼저 옴: 이벤트 전(5초 안)이라 새 번호로 나가고 막힌 시간은 amr 값으로 잇는다."""
        self.feed((0, 'blocked', 1, 0), (2, 'blocked', 1, 2))  # 5초가 안 돼 안 보낸 막힘
        self.feed((20, 'caution', 1, 0), (21, 'blocked', 1, 0), (21.8, 'blocked', 1, .8))
        self.assertEqual(self.restart(), [])
        out = self.ev.on_block(dict(state='blocked', block_id=1, held_s=5.1, stamp_ns=int(26.1 * S)))
        self.assertEqual([(e['kind'], e['event_id'], e['blocked_s']) for e in out], [('blocked', f'path-{self.new}-1', 5.1)])
        self.assertEqual(self.answer(1, 21.2), [('blocked_detail', f'path-{self.new}-1', 'box')])

    def test_late_old_answer_goes_to_old_id(self):
        """막힘 중 재시작 뒤 늦게 온 예전 답: 사진이 새 막힘보다 앞서므로 예전 번호로, 새 막힘에는 안 붙음."""
        self.feed((0, 'blocked', 1, 0), (5.1, 'blocked', 1, 5.1))
        self.restart()
        self.feed((20, 'blocked', 1, 0), (25.1, 'blocked', 1, 5.1))
        self.assertEqual(self.answer(1, 4., 'old'), [('blocked_detail', 'path-r-1', 'old')])
        self.assertEqual(self.answer(1, 4., 'old'), [])  # 한 번만
        self.assertEqual(self.answer(1, 21., 'new'), [('blocked_detail', f'path-{self.new}-1', 'new')])

    def test_late_old_answer_before_new_block(self):
        """예전 답이 새 막힘보다 먼저 옴: 예전 번호로만 가고, 같은 번호의 새 blocked 설명으로 쓰이지 않음."""
        self.feed((0, 'blocked', 1, 0), (5.1, 'blocked', 1, 5.1))
        self.restart()
        self.assertEqual(self.answer(1, 4., 'old'), [('blocked_detail', 'path-r-1', 'old')])
        out = self.ev.on_block(dict(state='blocked', block_id=1, held_s=5.1, stamp_ns=int(25.1 * S)))
        self.assertEqual((out[0]['event_id'], out[0]['detail']), (f'path-{self.new}-1', None))

    def test_old_answer_of_unsent_block_is_dropped(self):
        self.feed((0, 'blocked', 1, 0), (2, 'blocked', 1, 2))  # 5초가 안 돼 안 보낸 막힘
        self.restart()
        self.assertEqual(self.answer(1, 2., 'old'), [])
        out = self.ev.on_block(dict(state='blocked', block_id=1, held_s=5.1, stamp_ns=int(25.1 * S)))
        self.assertIsNone(out[0]['detail'])

    def test_answer_stored_before_restart_not_used(self):
        self.feed((0, 'blocked', 1, 0))
        self.answer(1, 1., 'old')  # blocked 전에 온 답(보관)
        self.restart()
        out = self.ev.on_block(dict(state='blocked', block_id=1, held_s=5.1, stamp_ns=int(25.1 * S)))
        self.assertIsNone(out[0]['detail'])

    def test_new_answer_before_blocked_is_used(self):
        self.feed((0, 'blocked', 1, 0), (5.1, 'blocked', 1, 5.1))
        self.restart()
        self.feed((20, 'blocked', 1, 0))
        self.assertEqual(self.answer(1, 20.3, 'new'), [])
        out = self.ev.on_block(dict(state='blocked', block_id=1, held_s=5.1, stamp_ns=int(25.1 * S)))
        self.assertEqual(out[0]['detail']['see'], 'new')

    def test_ambiguous_or_unknown_answer_is_not_attached(self):
        self.feed((0, 'blocked', 1, 0), (5.1, 'blocked', 1, 5.1))
        self.restart()
        self.feed((20, 'blocked', 1, 0), (25.1, 'blocked', 1, 5.1))
        self.assertEqual(self.answer(1, 19.5, '?'), [])  # 새 막힘 직전 사진 + 예전 답도 아직: 구별 못 함
        self.assertEqual(self.ev.on_situation(dict(block_id=1, status='normal', answer=dict(see='?'))), [])  # 사진 시각 없음
        self.assertEqual(self.answer(9, 21., '?'), [])  # 두 실행 모두 본 적 없는 번호
        self.assertEqual(self.answer(1, 4., 'old')[0][1], 'path-r-1')
        self.assertEqual(self.answer(1, 19.5, 'new')[0][1], f'path-{self.new}-1')  # 예전 답이 이미 왔으면 새 막힘 것

    def test_block_moment_answers(self):
        """막힌 순간 사진(11/23): 마지막 사진이 BLOCKED 시각 근처(앞일 수도 있음)여도 막힘 신호 시각(block_stamp_ns)으로 정확히 가린다."""
        def moment(bid, stamp, last_t, see):
            return self.answer(bid, last_t, see, block_stamp_ns=int(stamp * S), photo_moment='block')
        self.feed((0, 'blocked', 1, 0), (5.1, 'blocked', 1, 5.1))
        self.restart()
        self.feed((20, 'blocked', 1, 0), (25.1, 'blocked', 1, 5.1))
        # 새 막힘 직전 0.4초 사진 + 예전 같은 번호의 답이 아직 안 옴: 정상 답을 버리지 않음
        self.assertEqual(moment(1, 20., 19.6, 'new'), [('blocked_detail', f'path-{self.new}-1', 'new')])
        self.assertEqual(moment(1, 0., -.4, 'old'), [('blocked_detail', 'path-r-1', 'old')])  # 늦게 온 예전 답은 예전 번호

    def test_tag_from_other_message_of_the_block(self):
        """Jetson이 처음 본 BLOCKED 메시지가 IPC의 첫 메시지와 다른 경우(신호를 놓침): 그 구간 안이면 그 막힘, 밖이면 붙이지 않음."""
        self.feed((0, 'blocked', 1, 0), (5.1, 'blocked', 1, 5.1))
        self.restart()
        self.feed((20, 'blocked', 1, 0), (20.2, 'blocked', 1, .2), (25.1, 'blocked', 1, 5.1))
        self.assertEqual(self.answer(1, 20.1, 'new', block_stamp_ns=int(20.2 * S)), [('blocked_detail', f'path-{self.new}-1', 'new')])
        # 예전 막힘을 재시작 뒤에 최신 사진으로 물은 경우(사진을 못 잡음): 사진은 새 막힘 뒤지만 예전 막힘의 답
        self.assertEqual(self.answer(1, 26., 'old', block_stamp_ns=int(.4 * S), photo_moment='now'), [('blocked_detail', 'path-r-1', 'old')])
        for bid, t in ((9, 20.), (1, 12.), (1, 30.)):  # 본 적 없는 번호, 두 구간 사이, 구간 뒤
            self.assertEqual(self.answer(bid, 26., '?', block_stamp_ns=int(t * S)), [])

    def test_tag_seen_before_restart_was_known(self):
        """새 amr의 BLOCKED 신호가 실행 번호(status)보다 먼저 옴: 그 신호로 예약한 답도 새 막힘에 붙는다(held_s로 구간 시작을 되짚음)."""
        self.feed((0, 'blocked', 1, 0), (5.1, 'blocked', 1, 5.1), (20, 'caution', 1, 0), (21, 'blocked', 1, 0), (21.4, 'blocked', 1, .4))
        self.assertEqual(self.restart(), [('cleared', 'path-r-1')])
        self.feed((21.6, 'blocked', 1, .6), (26.1, 'blocked', 1, 5.1))
        self.assertEqual(self.answer(1, 20.9, 'new', block_stamp_ns=21 * S), [('blocked_detail', f'path-{self.new}-1', 'new')])
        self.assertEqual(self.answer(1, .2, 'old', block_stamp_ns=0), [('blocked_detail', 'path-r-1', 'old')])

    def test_tag_flicker_and_many_restarts(self):
        self.feed((0, 'blocked', 1, 0), (2, 'caution', 1, 0), (4, 'blocked', 1, 0), (9.1, 'blocked', 1, 5.1))  # 깜빡임: 같은 구간
        ids = []
        for n in range(2, 7):  # 재시작 5번
            self.restart(f's{n}')
            ids.append(self.new)
        self.assertEqual(self.answer(1, .2, 'old', block_stamp_ns=0), [('blocked_detail', 'path-r-1', 'old')])  # 첫 BLOCKED 신호로 예약한 답

    def test_tag_without_restart(self):
        ev = B.PathBlockEvents(run_id='r')  # 실행 번호를 못 받아도 같은 규칙
        item = lambda t, bid, held: dict(state='blocked', block_id=bid, held_s=held, stamp_ns=int(t * S))
        for t, bid, held in ((0, 1, 0), (5.1, 1, 5.1), (6, 2, 0), (11.1, 2, 5.1)):  # 연속 막힘
            ev.on_block(item(t, bid, held))
        def answer(bid, t):
            return [e['event_id'] for e in ev.on_situation(dict(block_id=bid, status='normal', answer=dict(see='x'), stamps_ns=[1], block_stamp_ns=int(t * S)))]
        self.assertEqual((answer(2, 6), answer(1, 0), answer(2, 0)), (['path-r-2'], ['path-r-1'], []))

    def test_block_moment_before_blocked_event(self):
        """재시작 뒤 blocked(5초)보다 먼저 온 새 막힘의 답은 그 blocked 설명이 된다."""
        self.feed((0, 'blocked', 1, 0), (5.1, 'blocked', 1, 5.1))
        self.restart()
        self.feed((20, 'blocked', 1, 0))
        self.assertEqual(self.answer(1, 19.7, 'new', block_stamp_ns=20 * S), [])
        out = self.ev.on_block(dict(state='blocked', block_id=1, held_s=5.1, stamp_ns=int(25.1 * S)))
        self.assertEqual((out[0]['event_id'], out[0]['detail']['see']), (f'path-{self.new}-1', 'new'))

    def test_two_restarts(self):
        self.feed((0, 'blocked', 1, 0), (5.1, 'blocked', 1, 5.1))
        self.restart()
        middle = self.new
        self.feed((20, 'blocked', 1, 0), (25.1, 'blocked', 1, 5.1))
        self.assertEqual(self.restart('s3'), [('cleared', f'path-{middle}-1')])
        self.feed((40, 'blocked', 1, 0), (45.1, 'blocked', 1, 5.1))
        self.assertEqual(len({'r', middle, self.new}), 3)
        self.assertEqual([self.answer(1, t)[0][1] for t in (41., 21., 4.)], [f'path-{self.new}-1', f'path-{middle}-1', 'path-r-1'])

    def test_no_or_repeated_session_keeps_number(self):
        for session in ('', None, 's1', 's1'):
            self.assertEqual(self.ev.on_session(session), [])
        self.assertEqual(self.ev.run_id, 'r')
        self.restart()
        for session in ('s1', 's2', 's1', 's2'):  # amr 두 개가 번갈아 와도 번호는 한 번만 바뀜
            self.ev.on_session(session)
        self.assertEqual(self.ev.run_id, self.new)


if __name__ == '__main__':
    unittest.main()
