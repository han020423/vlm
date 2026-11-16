"""큰 VLM 상황 판단(src/situation.py)의 ROS·모델 없는 단위 검사.

실행용 프롬프트가 11/09 Jetson 시험 프롬프트(run_status_vlm.change(..., general=True))와 5번 status 줄만 빼고 글자까지 같은지,
대상 고르기·답 해석·이벤트 한 번만 보내기를 본다.
"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import situation as S
from evaluation import run_real_event_vlm as E
from evaluation.run_status_vlm import STEP_GENERAL, change

GENERAL = STEP_GENERAL.splitlines()[1]  # 11/09 general 5번 줄(실행 기본은 amr_cable)


def obj(class_id, x, z, bbox=(256, 300, 100, 80)):
    return dict(id=class_id, class_id=class_id, score=1., bbox=list(bbox), position=[x, .1, z])


class PromptTests(unittest.TestCase):
    def test_hints_prompt_matches_test(self):
        target, other = obj('registered:our_amr', .1, 2.1, (256, 300, 92, 34)), obj('person', 1.2, 3.3)
        k = [369.07, 0, 320, 0, 368.93, 240, 0, 0, 1]
        _, marked = S.pick([other, target])
        w, h = S.size_m(target, k, 640 / 512)
        event = dict(id='x', gap_s=1.0, others=['object 2: person, 3.3 m'],
                     target=dict(kind='registered our_amr', distance_m=2.1, width_m=w, height_m=h))
        self.assertEqual(S.build_prompt(1.0, marked, k, 640 / 512),
                         change(E.prompt_clean(event), general=True).replace(GENERAL, S.STATUS_LINES['amr_cable']))

    def test_photo_prompt_has_no_hints(self):
        text = S.build_prompt(1.0, [])
        self.assertNotIn('Sensor hints', text)
        self.assertIn('5. status: compare the scene', text)
        self.assertTrue(text.startswith(E.HEAD))

    def test_pick_target_in_way(self):
        side, far, ahead = obj('forklift', 1.0, 1.0), obj('obstacle', 0, 3.0), obj('obstacle', -.3, 1.5)
        target, marked = S.pick([side, far, ahead])
        self.assertIs(target, ahead)
        self.assertEqual(marked, [ahead, side, far])
        self.assertEqual(S.pick([side, far]), (None, []))
        self.assertEqual(S.kind(ahead), 'unknown obstacle')


class FrameTests(unittest.TestCase):
    def test_choose_frames(self):
        from scripts.jetson_situation import choose_frames
        s = 1_000_000_000
        frames = [(int(t * s), 100 + t, f'c:{t}') for t in (0, .2, .4, .6, .8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2)]
        picks = choose_frames(frames, {'c:2.0'}, 102.3)
        self.assertEqual([p[2] for p in picks], ['c:0', 'c:1.0', 'c:2.0'])
        self.assertEqual([p[2] for p in choose_frames(frames, set(), 102.3)], ['c:0.2', 'c:1.2', 'c:2.2'])
        self.assertIsNone(choose_frames(frames[5:], set(), 102.3))
        self.assertIsNone(choose_frames(frames, set(), 104.0))


class ParseTests(unittest.TestCase):
    def test_parse(self):
        ok = '{"see":"a","implication":"b","situation":"c","expected":"stays","status":"abnormal"}'
        self.assertEqual(S.parse('```json\n' + ok + '\n```')[1], 'ok')
        self.assertEqual(S.parse(ok.replace('abnormal', 'odd'))[1], 'bad_status')
        self.assertEqual(S.parse('{"see":"a"}')[1], 'missing_keys')
        self.assertEqual(S.parse('no json')[1], 'no_json')


class GateTests(unittest.TestCase):
    def test_send_once_until_clear(self):
        g = S.EventGate(clear_n=3, repeat_s=60)
        self.assertTrue(g.update('abnormal', 0))
        self.assertFalse(g.update('abnormal', 3))
        self.assertFalse(g.update(None, 6))
        self.assertFalse(g.update('normal', 9))
        self.assertFalse(g.update('abnormal', 12))
        for t in (15, 18, 21):
            g.update('normal', t)
        self.assertTrue(g.update('abnormal', 24))
        self.assertTrue(g.update('abnormal', 90))

    def test_new_event_when_scene_changes(self):
        g = S.EventGate()
        fallen = dict(see='Person lying on floor in warehouse aisle', situation='Person lying motionless on floor')
        fallen2 = dict(see='Person lying on floor in warehouse aisle', situation='Person lying still in aisle')
        spill = dict(see='Boxes and pallets scattered on floor', situation='Goods spilled, not cleared')
        spill2 = dict(see='Fallen boxes and pallets on floor', situation='Goods scattered, no movement')
        self.assertTrue(g.update('abnormal', 0, fallen))
        self.assertFalse(g.update('abnormal', 5, fallen2))
        self.assertTrue(g.update('abnormal', 10, spill))
        self.assertFalse(g.update('abnormal', 15, spill2))


class CategoryTests(unittest.TestCase):
    """2B 분류를 4B 물체에 붙이기(attach_categories)·구조물 빼기·후보 힌트."""
    def test_attach_same_frame_by_id_other_frame_by_box(self):
        a, b = obj('obstacle', 0, 1.5, (200, 300, 80, 120)), obj('obstacle', .8, 2.0, (400, 250, 60, 90))
        a['id'], b['id'] = 'd0', 'd1'
        same = [(100, [dict(id='d1', category='structure', distance_m=2.0, bbox=[400, 250, 60, 90])])]
        out = S.attach_categories([a, b], same, 100)
        self.assertEqual([o.get('category') for o in out], [None, 'structure'])
        moved = [(100, [dict(id='d7', category='item', distance_m=1.6, bbox=[205, 305, 80, 120])])]
        self.assertEqual(S.attach_categories([a], moved, 1_500_000_000)[0]['category'], 'item')
        self.assertNotIn('category', S.attach_categories([a], moved, 5_000_000_000)[0])   # 3초 넘음
        far = [(100, [dict(id='d7', category='item', distance_m=2.5, bbox=[205, 305, 80, 120])])]
        self.assertNotIn('category', S.attach_categories([a], far, 200)[0])              # 거리 차 0.5m 넘음
        self.assertNotIn('category', a)                                                  # 원래 목록은 그대로

    def test_drop_structure_and_hint(self):
        wall, box = obj('obstacle', 0, 1.0), obj('obstacle', .1, 1.8)
        wall['category'], box['category'] = 'structure', 'item'
        self.assertIs(S.pick([wall, box])[0], wall)
        target, marked = S.pick([wall, box], drop_structure=True)
        self.assertIs(target, box)
        self.assertEqual(marked, [box])
        self.assertIn('Target 1: unknown obstacle (possibly an item), 1.8 m ahead', S.build_prompt(1.0, marked, category_hint=True))
        self.assertIn('Target 1: unknown obstacle, 1.8 m ahead', S.build_prompt(1.0, marked))
        self.assertEqual(S.kind(dict(class_id='person', category='item'), True), 'person')


if __name__ == '__main__':
    unittest.main(verbosity=2)
