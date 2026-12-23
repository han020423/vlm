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


class BlockPromptTests(unittest.TestCase):
    """막힘 질문 새 판(12/23 stop_fact): 정지 사실이 맨 앞, 막힘 여부는 묻지 않음, 번호 대신 이름, 답 키·status 줄은 평소와 같음."""
    K = [369.07, 0, 320, 0, 368.93, 240, 0, 0, 1]

    def marked(self):
        return S.pick([obj('person', .1, 1.4, (250, 200, 100, 300)), obj('registered:black_chair', 1., 2.1), obj('obstacle', -1., 3.)])[1]

    def test_stop_fact_first_and_names(self):
        fact = dict(stop='deceleration', direction='front', distance_m=1.5, stop_ns=10_000_000_000)
        p = S.build_block_prompt(1.0, self.marked(), fact, 10_200_000_000, self.K, 640 / 512)
        self.assertTrue(p.startswith(S.HEAD + "Fact from the robot's sensors. It is true:\n"
                                     'The robot has already slowed down and stopped because of something 1.5 m ahead. '
                                     'The nearest detected thing ahead is in box 1, 1.4 m ahead. The detector calls it a person, which can be wrong. '
                                     'It is not known whether it stopped the robot. The last frame was taken when it stopped.\n'))
        self.assertIn('- box 2: black chair, 2.1 m\n', p)
        self.assertIn('Never write box numbers', p)
        self.assertNotIn('Target 1', p)
        self.assertNotIn('object 2', p)
        self.assertIn('Do not judge whether the way is blocked.', p)
        self.assertIn(S.STATUS_LINES['amr_strict4'], p)
        self.assertIn('{"see":"<max 15 words>","implication":"<max 15 words>","situation":"<max 15 words>","expected":"<one value>","status":"normal or abnormal"}', p)

    def test_far_stop_names_nearest_separately(self):
        fact = dict(stop='emergency', direction='front', distance_m=.4, stop_ns=10_000_000_000)
        p = S.build_block_prompt(1.0, self.marked(), fact, 13_000_000_000)
        self.assertIn('made a sudden stop because of something 0.4 m ahead. The nearest detected thing ahead is in box 1, 1.4 m ahead.'
                      ' The detector calls it a person, which can be wrong. It is not known whether it stopped the robot. It had been stopped for 3 s', p)

    def test_rear_and_unknown(self):
        p = S.build_block_prompt(1.0, self.marked(), dict(stop='deceleration', direction='rear', distance_m=1.2))
        self.assertIn('because of something 1.2 m behind it. The cause is behind the robot and is not in the images. The things in the images did not stop it.'
                      ' In see, say the cause is behind the robot and cannot be seen. In situation, say to check behind the robot.', p)
        self.assertNotIn('in box 1', p.split('\n\n')[1])
        # 뒤쪽 정지는 확인된 원인이 있어도 앞 상자를 원인이라고 하지 않는다(앞 카메라 상자를 '뒤'라고 부르지 않음)
        p = S.build_block_prompt(1.0, self.marked(), dict(stop='deceleration', direction='rear', distance_m=1.2), confirmed=True)
        self.assertNotIn('in box 1', p.split('\n\n')[1])
        p = S.build_block_prompt(1.0, [], dict(stop='emergency', direction=None, distance_m=None))
        self.assertIn('made a sudden stop because something came close to it. The sensors did not say where.', p)
        p = S.build_block_prompt(1.0, [], None)
        self.assertIn('The robot has already stopped because something is in the way ahead.', p)
        self.assertIn('No object was detected in the way ahead.', p)

    def test_pick_cause(self):
        robot, person, chair = obj('o12', 0., .8), obj('t3', .3, .7), obj('registered:black_chair', 1.5, 2.)
        robot['class_id'], person['class_id'] = 'obstacle', 'person'
        objs = [person, robot, chair]
        self.assertIs(S.pick(objs)[0], person)                                                   # 예전: 앞길 가장 가까운 것
        c, marked, how = S.pick_cause(objs, dict(direction='front', distance_m=.8, cause_ids=['o12-2']))
        self.assertEqual((c, how), (robot, 'ids'))
        self.assertEqual(marked, [robot, person, chair])
        c, _, how = S.pick_cause(objs, dict(direction='front', distance_m=.8, cause_bbox=list(robot['bbox'])))
        self.assertEqual(how, 'box')                                                              # 상자가 같은 물체가 여럿이면 첫 것
        box = obj('obstacle', .2, 2.)
        self.assertEqual(S.pick_cause([robot, chair, box], dict(direction='front', distance_m=2.1))[2], None)  # 거리로는 맞추지 않음
        c, marked, how = S.pick_cause(objs, dict(direction='rear', distance_m=.8, cause_ids=['o12']))        # 뒤쪽 정지: 앞 물체는 원인 아님
        self.assertEqual((c, how, marked[0]), (None, None, person))
        self.assertEqual(S.pick_cause(objs, None)[2], None)

    def test_confirmed_cause_and_people(self):
        p = S.build_block_prompt(1.0, self.marked(), dict(stop='deceleration', direction='front', distance_m=1.4), confirmed=True)
        self.assertIn('because of the thing in box 1, 1.4 m ahead. The detector calls it a person, which can be wrong. '
                      'The detector did not mark the other boxes as the cause.', p)
        self.assertIn('For a person lying on the floor, fallen, hurt, stuck or in danger, a worker should go and check on them.', p)
        self.assertIn('For a person standing, walking, working (also crouching to work) or sitting, ask them to step aside.', p)
        self.assertIn('A person lying or fallen on the floor stays.', p)
        self.assertIn('The stop itself, and advice such as asking someone to step aside or moving things away, are not reasons for abnormal.', p)
        self.assertIn('lying on the floor, fallen, hurt, stuck or in danger', S.STATUS_LINES['amr_strict4'])  # 이상 판단 줄과 같은 낱말
        self.assertNotIn('did not mark', S.build_block_prompt(1.0, self.marked(), dict(stop='deceleration', direction='front', distance_m=1.4)))

    def test_readable(self):
        self.assertEqual(S.readable(obj('registered:our_amr', 0, 1)), 'mobile robot')
        self.assertEqual(S.readable(dict(obj('obstacle', 0, 1), category='item'), True), 'unknown object (possibly an item)')
        self.assertEqual(S.readable(obj('palletjack', 0, 1)), 'pallet jack')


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


class BlockQuestionTests(unittest.TestCase):
    """막힘 질문(11/23): 4B가 바빠 늦게 물어도 막힌 순간 사진, 부족하면 최신 사진, 연속 막힘, 재시작."""
    S = 1_000_000_000

    def setUp(self):
        from scripts.jetson_situation import BlockQuestions
        self.q = BlockQuestions()
        self.frames, self.pngs, self.objects = [], {}, {}

    def image(self, t, now=None, objects=True):
        """t초에 찍은 사진(0.2초 뒤 받음). 4초 지난 사진은 노드처럼 지운다."""
        now = t + .2 if now is None else now
        key = f'c:{t:.1f}'
        self.frames.append((int(round(t * self.S)), now, key))
        self.pngs[key] = f'png{t:.1f}'
        if objects:
            self.objects[key] = [dict(id=key)]
        self.q.on_image(self.frames[-1], self.pngs[key])
        while self.frames and now - self.frames[0][1] > 4:
            self.pngs.pop(self.frames.pop(0)[2], None)
        self.update(now)

    def update(self, now):
        self.q.update(now, self.frames[-1][0] if self.frames else 0, self.objects, [(1, ['n'])], dict(camera_k=[1]))

    def block(self, bid, since, now=None, blocked=True, held=0.):
        stamp = since + held
        return self.q.on_block(bid, blocked, int(round(stamp * self.S)), held, stamp + .2 if now is None else now, self.frames, self.pngs)

    def images(self, a, b, **kw):
        for n in range(round((b - a) / .2) + 1):
            self.image(round(a + n * .2, 1), **kw)

    def test_late_question_uses_block_moment(self):
        self.images(0, 10)
        self.assertTrue(self.block(4, 10.))
        self.update(10.2)
        self.images(10.2, 16)  # 4B가 6초 동안 바쁨: 노드의 사진은 4초가 지나 지워짐
        self.assertNotIn('c:10.0', self.pngs)
        cap = self.q.turn()
        self.assertEqual([p[2] for p in cap['picks']], ['c:8.0', 'c:9.0', 'c:10.0'])
        self.assertEqual([cap['pngs'][p[2]] for p in cap['picks']], ['png8.0', 'png9.0', 'png10.0'])
        self.assertEqual((cap['objects'], cap['floor'], cap['named']), ([dict(id='c:10.0')], dict(camera_k=[1]), [(1, ['n'])]))
        self.assertFalse(self.block(4, 10., held=1.8))  # 같은 막힘은 한 번만
        self.assertEqual(cap['tag_ns'], 10 * self.S)
        self.q.asked_question(cap)
        self.assertIsNone(self.q.turn())

    def test_waits_for_objects_of_nearest_frame(self):
        self.images(0, 9.8)
        self.image(10., objects=False)
        self.block(1, 10.)
        self.update(10.3)
        self.assertFalse(self.q.turn()['done'])  # 가장 가까운 장의 물체 결과를 기다림(차례를 미룸)
        self.objects['c:10.0'] = [dict(id='late')]
        self.update(10.5)
        self.assertEqual((self.q.turn()['done'], self.q.turn()['objects']), (True, [dict(id='late')]))

    def test_objects_never_come(self):
        self.images(0, 10, objects=False)
        self.objects['c:9.8'] = [dict(id='near')]
        self.block(1, 10.)
        self.update(11.1)
        self.assertFalse(self.q.turn()['done'])
        self.update(11.21)  # 1초 기다린 뒤: 범위 안에서 물체 결과가 있는 장
        self.assertEqual([p[2] for p in self.q.turn()['picks']][-1], 'c:9.8')
        self.q.asked_question(self.q.turn())
        self.q.asked_question()
        self.objects.clear()
        self.images(10.2, 20, objects=False)
        self.block(2, 20.)
        self.update(21.3)
        cap = self.q.turn()
        self.assertEqual(([p[2] for p in cap['picks']], cap['objects']), (['c:18.0', 'c:19.0', 'c:20.0'], None))  # 사진만

    def test_image_arrives_after_block_message(self):
        self.images(0, 9.6)
        self.block(1, 10., now=10.05)
        self.update(10.05)
        self.assertFalse(self.q.turn()['done'])
        self.images(9.8, 10.2)
        self.assertEqual([p[2] for p in self.q.turn()['picks']], ['c:8.0', 'c:9.0', 'c:10.0'])

    def test_not_enough_photos_falls_back(self):
        self.images(9., 10.)  # 시작 직후: 앞 두 장이 없음
        self.block(1, 10.)
        self.update(11.3)
        cap = self.q.turn()
        self.assertEqual((cap['done'], cap['picks'], cap['pngs']), (True, None, {}))
        self.images(10.2, 20.)
        self.block(2, 12., held=8.)  # 막힘 중간에 연결돼 막힌 순간 사진이 이미 없음(held_s가 김)
        self.update(21.3)
        self.q.asked_question(cap)
        self.q.asked_question()
        self.assertIsNone(self.q.turn()['picks'])

    def test_blocks_in_a_row_keep_each_moment(self):
        self.images(0, 10)
        self.block(1, 10.)
        self.update(10.2)
        self.images(10.2, 13)
        self.block(2, 13.)
        self.update(13.2)
        self.images(13.2, 20)
        first = self.q.turn()
        self.assertEqual((first['block_id'], first['picks'][-1][2]), (1, 'c:10.0'))
        self.q.asked_question(first)
        self.assertIsNone(self.q.turn())  # 막힘 질문을 연달아 하지 않음: 다음은 지금 장면
        self.q.asked_question()
        second = self.q.turn()
        self.assertEqual((second['block_id'], second['picks'][-1][2]), (2, 'c:13.0'))

    def test_queue_limit_and_age(self):
        self.images(0, 10)
        for bid in (1, 2, 3):
            self.block(bid, 10.)
        self.assertEqual(([c['block_id'] for c in self.q.items], self.q.dropped), ([2, 3], 1))
        self.update(41.)
        self.assertEqual((len(self.q.items), self.q.dropped), (0, 3))

    def test_amr_restart(self):
        self.images(0, 10)
        self.block(3, 10.)
        self.assertFalse(self.block(0, 12., blocked=False))  # 새 amr: CLEAR, 번호 0
        self.images(10.2, 20)
        self.assertTrue(self.block(3, 20.))  # 같은 번호라도 다시 잡음(예전 것과 since로 구별)
        self.update(20.2)
        self.assertEqual([(c['block_id'], c['tag_ns']) for c in self.q.items], [(3, 10 * self.S), (3, 20 * self.S)])
        self.assertFalse(self.block(0, 22.))  # 번호 0은 구간 아님

    def feed(self, *seq):
        """(stamp, block_id, blocked, held_s) 판정을 넣어 새로 물은 (번호, stamp) 목록."""
        return [(bid, t) for t, bid, blocked, held in seq if self.q.on_block(bid, blocked, int(round(t * self.S)), held, t + .2, [], {})]

    def test_same_number_restart_is_asked_again(self):
        """1→1 재시작(CLEAR·0 없이 바로 1): 판정이 끊긴 뒤 시작 시각이 다르면 새 막힘."""
        self.assertEqual(self.feed((10, 1, True, 0), (10.2, 1, True, .2)), [(1, 10)])
        self.assertEqual(self.feed((16, 1, False, 0), (17, 1, True, 0), (17.2, 1, True, .2)), [(1, 17)])
        self.assertEqual(self.feed((23, 1, True, .1)), [(1, 23)])  # 또 재시작, 첫 판정부터 BLOCKED

    def test_flicker_or_short_stall_is_not_asked_again(self):
        seq = [(10, 1, True, 0)] + [(10.2 + n * .2, 1, n % 10 < 5, n % 5 * .2) for n in range(40)]  # 한 막힘 안 깜빡임
        self.assertEqual(self.feed(*seq), [(1, 10)])
        self.assertEqual(self.feed((20, 2, True, 0), (23.2, 2, True, 3.2), (27, 2, True, 7.), (33, 2, True, 13.)), [(2, 20)])  # 끊겨도 이어진 막힘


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
