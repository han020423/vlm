"""깊이 막힘(D, src/blocking.py)의 ROS·모델 없는 단위 검사.

화면 채움 계산, 상태 순서(의심 2초 → 막힘 5초 → 30초마다 → 해제 3초), 끊김 허용, 조각 번호, 같은 자리 다시 막힘,
로봇 속도, 사람 시간, IPC 이벤트 변환(BlockEvents)을 본다.
"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import blocking as B

K = [295., 0, 256., 0, 295., 192., 0, 0, 1]  # 전송 사진(512) 기준
S = 1_000_000_000


def obj(oid, x, z, w=500, cid='obstacle'):
    """x·z(m) 위치, 박스 폭 w(px). 박스 중심은 x에 맞춘다."""
    return dict(id=oid, class_id=cid, score=1., bbox=[K[2] + x * K[0] / z, 200, w, 150], position=[x, .1, z])


def run(tracker, frames, step=.5, speed=None):
    """frames: 프레임마다 물체 목록. step초 간격. 반환: 전환이 있던 (초, 전환, block_id) 목록과 마지막 상태."""
    seen, out = [], None
    for i, objs in enumerate(frames):
        out = tracker.update(int(i * step * S), objs, K, speed)
        if out['transition']:
            seen.append((i * step, out['transition'], out['block_id']))
    return seen, out


class FillGapTests(unittest.TestCase):
    def test_full_frame_is_closed(self):
        t = obj('o1', 0, .5, w=512)
        self.assertLess(B.fill_gap(t, [t], K), 1.2)

    def test_floor_beside_is_open(self):
        t = obj('o1', .2, .5, w=150)
        self.assertGreaterEqual(B.fill_gap(t, [t], K), 1.2)

    def test_far_object_does_not_count(self):
        t, far = obj('o1', 0, .5, w=512), obj('o2', -1.0, 2.5, w=512)
        self.assertEqual(B.fill_gap(t, [t], K), B.fill_gap(t, [t, far], K))


class TrackerTests(unittest.TestCase):
    def test_suspect_then_blocked_then_cleared(self):
        box = [obj('o1', 0, .5)]
        seen, _ = run(B.BlockTracker(), [box] * 13 + [[]] * 8)  # 6초 막힘, 4초 없음
        self.assertEqual([t for _, t, _ in seen], ['suspect', 'blocked', 'cleared'])
        self.assertEqual([s for s, _, _ in seen[:2]], [2., 5.])

    def test_short_block_never_events(self):
        seen, _ = run(B.BlockTracker(), [[obj('o1', 0, .5)]] * 8 + [[]] * 8)  # 3.5초
        self.assertEqual([t for _, t, _ in seen], ['suspect', 'cleared'])

    def test_far_or_open_does_not_count(self):
        far = [obj('o1', 0, 1.2)]
        side = [obj('o1', .2, .5, w=150)]
        for frames in ([far] * 20, [side] * 20):
            seen, out = run(B.BlockTracker(), frames)
            self.assertEqual(seen, [])
            self.assertEqual(out['state'], 'none')

    def test_short_dropouts_are_bridged(self):
        box = [obj('o1', 0, .5)]
        frames = ([box] * 3 + [[]] * 2) * 4  # 1초 끊김이 섞인 10초
        seen, _ = run(B.BlockTracker(), frames)
        self.assertIn('blocked', [t for _, t, _ in seen])

    def test_split_piece_keeps_base_id(self):
        frames = [[obj('o1', 0, .5)]] * 6 + [[obj('o1-1', 0, .5)]] * 6
        seen, _ = run(B.BlockTracker(), frames)
        self.assertEqual([t for _, t, _ in seen], ['suspect', 'blocked'])

    def test_new_id_same_place_continues(self):
        frames = [[obj('o1', 0, .5)]] * 6 + [[obj('o7', .05, .5)]] * 6  # 추적 번호만 바뀜
        seen, _ = run(B.BlockTracker(), frames)
        self.assertEqual([(s, t) for s, t, _ in seen], [(2., 'suspect'), (5., 'blocked')])

    def test_other_object_elsewhere_starts_new_block(self):
        frames = [[obj('o1', 0, .4)]] * 6 + [[obj('o2', 0, .8)]] * 14
        seen, _ = run(B.BlockTracker(), frames)
        ids = {b for _, t, b in seen if t == 'suspect'}
        self.assertEqual(len(ids), 2)

    def test_still_blocked_every_repeat(self):
        seen, _ = run(B.BlockTracker(), [[obj('o1', 0, .5)]] * 141)  # 70초
        self.assertEqual([s for s, t, _ in seen if t == 'still_blocked'], [35., 65.])

    def test_reopen_same_place_reuses_id(self):
        box = [obj('o1', 0, .5)]
        seen, out = run(B.BlockTracker(), [box] * 12 + [[]] * 8 + [[obj('o9', .05, .52)]] * 12)
        blocked = [b for _, t, b in seen if t == 'blocked']
        self.assertEqual(len(blocked), 2)
        self.assertEqual(blocked[0], blocked[1])
        self.assertTrue(out['reopened'])

    def test_moving_robot_does_not_count(self):
        seen, _ = run(B.BlockTracker(), [[obj('o1', 0, .5)]] * 20, speed=.3)
        self.assertEqual(seen, [])
        seen, _ = run(B.BlockTracker(), [[obj('o1', 0, .5)]] * 20, speed=0.)
        self.assertIn('blocked', [t for _, t, _ in seen])

    def test_person_time(self):
        person = [[obj('t1', 0, .5, cid='person')]] * 20
        seen, _ = run(B.BlockTracker(person_s=8.), person)
        self.assertEqual([s for s, t, _ in seen if t == 'blocked'], [8.])

    def test_no_camera_info(self):
        out = B.BlockTracker().update(0, [obj('o1', 0, .5)], None)
        self.assertEqual(out['state'], 'none')


class EventTests(unittest.TestCase):
    def msg(self, transition, state='blocked', bid=1, held=5.):
        return dict(run_id='r', block_id=bid, transition=transition, state=state, held_s=held, stamp_ns=1, source_id='cam',
                    object=dict(id='o1', class_id='obstacle', distance_m=.5))

    def test_flow(self):
        ev = B.BlockEvents()
        self.assertEqual(ev.on_block(self.msg('suspect', 'suspect', held=2.)), [])
        self.assertEqual(ev.active_block(), 'block-r-1')
        first = ev.on_block(self.msg('blocked'))
        self.assertEqual([e['kind'] for e in first], ['blocked'])
        self.assertIsNone(first[0]['detail'])
        detail = ev.on_situation(dict(block_id=1, status='normal', answer=dict(see='box'), stamps_ns=[1]))
        self.assertEqual(detail[0]['kind'], 'blocked_detail')
        self.assertEqual(detail[0]['detail']['see'], 'box')
        self.assertEqual([e['kind'] for e in ev.on_block(self.msg('still_blocked'))], ['still_blocked'])
        self.assertEqual([e['kind'] for e in ev.on_block(self.msg('cleared', 'none'))], ['cleared'])

    def test_answer_before_block_goes_into_event(self):
        ev = B.BlockEvents()
        ev.on_block(self.msg('suspect', 'suspect'))
        self.assertEqual(ev.on_situation(dict(block_id=1, status='abnormal', answer=dict(see='tray'))), [])
        first = ev.on_block(self.msg('blocked'))
        self.assertEqual(first[0]['detail']['see'], 'tray')

    def test_cleared_without_event_is_silent(self):
        ev = B.BlockEvents()
        ev.on_block(self.msg('suspect', 'suspect'))
        self.assertEqual(ev.on_block(self.msg('cleared', 'none')), [])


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
