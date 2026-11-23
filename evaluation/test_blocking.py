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


if __name__ == '__main__':
    unittest.main()
