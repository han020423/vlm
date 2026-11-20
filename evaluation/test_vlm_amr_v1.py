"""query_set vlm_amr_v1(A1·C1·B2) 연동의 ROS 없는 단위 검사."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vlm_amr_queries as V
from src.fast_queries import query_settings
from scripts.ipc_vlm import check_result


class FakeReply:
    def __init__(self, text):
        self.text, self.finish_reason, self.token_ids, self.prompt_tokens = text, 'stop', [1], 10


class FakeModel:
    """질의 문장과 출력 보정을 기록하고 정해 둔 답(없으면 허용값 첫 단어)을 낸다."""
    def __init__(self, bundle_dir, answers=None):
        self.bundle_dir, self.answers, self.prompts, self.biases = bundle_dir, answers or {}, [], []

    def chat(self, messages, params):
        text = messages[0]['content'][1]['text']
        self.prompts.append(text)
        self.biases.append(params.get('logit_bias'))
        for key, answer in self.answers.items():
            if key in text:
                return FakeReply(answer)
        return FakeReply(params['guided_decoding'][1].strip('()').split('|')[0])


def run(objects, status, answers=None):
    with tempfile.TemporaryDirectory() as bundle:
        vocab = {w: i for i, w in enumerate(['yes', 'no', 'unknown', 'clear', 'blocked'])}
        (Path(bundle)/'tokenizer.json').write_text(json.dumps({'model': {'vocab': vocab}}))
        model = FakeModel(bundle, answers)
        entry, calls = V.infer_v1(model, lambda **kw: kw, 'data:image/png;base64,AA', objects, status, 512)
        return model, entry, calls


def obj(cls, cx, z, i, w=40, h=80):
    return dict(id=i, class_id=cls, score=1.0, bbox=[cx, 200, w, h], position=[0, 0, z] if z else None)


class V1Tests(unittest.TestCase):
    def test_a1_is_saved_path_query_with_bias(self):
        model, entry, calls = run([], 'ok')
        a1 = [p for f, p, _ in query_settings(V.PATH_MODE) if f == 'path'][0]
        self.assertEqual(model.prompts[:2], [a1, V.C1])
        self.assertEqual(model.biases[0], {3: 0.2})  # clear +0.2 (path512_v2 정책)
        self.assertEqual([c['query'] for c in calls], ['A1', 'C1'])
        self.assertEqual(entry['person'], {'status': 'no_person'})

    def test_b2_targets_nearest_person(self):
        objects = [obj('obstacle', 256, 0.8, 'o1'), obj('person', 60, 3.2, 't1'), obj('person', 450, 1.4, 't2')]
        model, entry, calls = run(objects, 'ok', {'Look at the person': 'in_path', 'Look at the floor and the space': 'blocked'})
        self.assertEqual(model.prompts[2], V.B2.replace('{POS}', 'at the right of the image, about 1.5 m away'))
        self.assertEqual(entry['person']['answer'], 'in_path')
        self.assertEqual(entry['person']['target_id'], 't2')
        self.assertEqual(entry['path'], 'blocked_suspected')
        self.assertEqual(entry['persons_detected'], 2)
        self.assertEqual(V.response_text(entry), 'path=blocked_suspected;floor=yes;person=in_path')

    def test_no_detections_skips_b2(self):
        model, entry, calls = run([obj('person', 256, 1.0, 't1')], 'unavailable')
        self.assertEqual(len(model.prompts), 2)
        self.assertEqual(entry['person'], {'status': 'unavailable'})

    def test_person_without_depth_uses_largest_box(self):
        objects = [obj('person', 100, None, 'small', 20, 40), obj('person', 300, None, 'big', 120, 300)]
        self.assertEqual(V.choose_person(objects)['id'], 'big')
        self.assertEqual(V.position_phrase(300, 512, None), 'at the center of the image')

    def test_b2_text_uses_revised_in_path(self):
        self.assertIn('in_path: the person stands on the open floor straight ahead of the camera.', V.B2)


class V1ResultCheckTests(unittest.TestCase):
    SENT = {'stamp_ns': 7, 'input_sha256': 'abc'}

    def item(self, entry, **extra):
        return dict(schema_version=3, query_set='vlm_amr_v1', path_mode='path512_v2', stamp_ns=7, input_sha256='abc',
                    success=True, states={'path': entry['path']}, amr_queries=entry, **extra)

    def test_accepts_valid_and_rejects_bad(self):
        _, entry, _ = run([obj('person', 256, 1.0, 't1')], 'ok')
        self.assertEqual(check_result(self.item(entry), self.SENT), 'states')
        bad = dict(entry, person={'status': 'ok', 'answer': 'unknown'})
        with self.assertRaises(ValueError):
            check_result(self.item(bad), self.SENT)
        with self.assertRaises(ValueError):
            check_result(dict(self.item(entry), query_set='path512_v2'), self.SENT)
        # 실패 결과는 amr_queries 없이도 받는다.
        failed = dict(schema_version=3, query_set='vlm_amr_v1', path_mode='path512_v2', stamp_ns=7, success=False, error='x')
        self.assertEqual(check_result(failed, self.SENT), 'states')


FLOOR = {'schema_version': 1, 'normal': [0.0, -0.998, -0.057], 'd': 0.268, 'source': 'ransac', 'stamp_ns': 5,
         'camera_k': [369.0, 0, 317.6, 0, 368.9, 239.9, 0, 0, 1], 'image_width': 640, 'image_height': 480}


def run_v2(floor, answers=None):
    import numpy as np
    with tempfile.TemporaryDirectory() as bundle:
        vocab = {w: i for i, w in enumerate(['yes', 'no', 'unknown', 'clear', 'blocked'])}
        (Path(bundle)/'tokenizer.json').write_text(json.dumps({'model': {'vocab': vocab}}))
        model = FakeModel(bundle, answers)
        uris = []
        orig_chat = model.chat
        def chat(messages, params):
            uris.append(messages[0]['content'][0]['image_url']['url'])
            return orig_chat(messages, params)
        model.chat = chat
        frame = np.full((384, 512, 3), 128, np.uint8)
        entry, calls = V.infer_v2(model, lambda **kw: kw, 'data:image/png;base64,PLAIN', frame, floor)
        return model, entry, calls, uris


class V2Tests(unittest.TestCase):
    def test_prompt_is_evaluated_mixxb(self):
        from evaluation.compare_person_path import VARIANTS
        self.assertEqual(V.PERSON_PATH, VARIANTS['MIXXB'])

    def test_drawing_matches_evaluation(self):
        import numpy as np
        from src.corridor import corridor_polygon, HALF_W, NEAR_Z, FAR_Z
        from evaluation.corridor_overlay import corridor_polygon as eval_polygon
        self.assertEqual((HALF_W, NEAR_Z, FAR_Z), (.75, .3, 4.0))
        np.testing.assert_allclose(corridor_polygon(FLOOR['camera_k'], FLOOR),
                                   eval_polygon(FLOOR['camera_k'], FLOOR, .75, .3, 4.0))

    def test_asks_a1_plain_then_p_on_painted_image(self):
        model, entry, calls, uris = run_v2(FLOOR, {'Is any person standing inside the green area?': 'yes'})
        self.assertEqual([c['query'] for c in calls], ['A1', 'P'])
        self.assertEqual(uris[0], 'data:image/png;base64,PLAIN')
        self.assertNotEqual(uris[1], uris[0])
        self.assertEqual(model.prompts[1], V.PERSON_PATH)
        self.assertEqual(entry['person_in_path']['in_path'], 'yes')
        self.assertEqual(V.response_text(entry), 'path=clear;person_in_path=yes')

    def test_no_floor_skips_p(self):
        for floor in (None, dict(FLOOR, normal=[0, 0, 1])):
            model, entry, calls, uris = run_v2(floor)
            self.assertEqual([c['query'] for c in calls], ['A1'])
            self.assertEqual(entry['person_in_path'], {'status': 'unavailable'})

    def test_no_objects_asks_nothing(self):
        # 경로 질문(A1)은 11/16 지웠다: 물체 결과가 없으면 아무것도 묻지 않는다.
        def fake_ask(model, sampling_params, calls, query, uri, prompt, guide, word_bias=None):
            calls.append({'query': query})
            return 'clear'
        original = V._ask
        V._ask = fake_ask
        try:
            entry, calls = V.infer_path(None, None, 'data:x')
        finally:
            V._ask = original
        self.assertEqual(entry, {'query_set': 'vlm_path', 'path': None, 'objects_status': 'off', 'named': []})
        self.assertEqual(calls, [])
        self.assertEqual(V.response_text(entry), 'path=off')
        item = dict(schema_version=3, query_set='vlm_path', path_mode='path512_v2', stamp_ns=7, input_sha256='abc',
                    success=True, states={'path': entry['path']}, amr_queries=entry)
        self.assertEqual(check_result(item, {'stamp_ns': 7, 'input_sha256': 'abc'}), 'states')
        with self.assertRaises(ValueError):
            check_result(dict(item, amr_queries=dict(entry, path='maybe')), {'stamp_ns': 7, 'input_sha256': 'abc'})

    def test_category_once(self):
        import numpy as np
        frame = np.zeros((384, 512, 3), np.uint8)
        objs = [dict(id='o5', class_id='obstacle', bbox=[200, 200, 60, 80], position=[0, 0, 1.0], score=1),
                dict(id='o7-1', class_id='obstacle', bbox=[300, 200, 60, 80], position=[0, 0, 1.2], score=1)]
        answers = iter(['item', 'vehicle', 'structure', 'person', 'item'])
        def fake_ask(model, sampling_params, calls, uri, prompt):
            calls.append({'query': 'NAME'})
            return next(answers), 0.9
        memory = V.CategoryMemory()
        original = V._ask_name
        V._ask_name = fake_ask
        try:
            e1, c1 = V.infer_path(None, None, 'data:x', frame, objs, 'ok', FLOOR, memory=memory, stamp_ns=0)
            e2, c2 = V.infer_path(None, None, 'data:x', frame, objs, 'ok', FLOOR, memory=memory, stamp_ns=int(1e9))
            e3, c3 = V.infer_path(None, None, 'data:x', frame, objs[:1], 'ok', FLOOR, memory=memory, stamp_ns=int(20e9))
        finally:
            V._ask_name = original
        # o5는 처음 한 번만 묻고, 조각(o7-1)은 매번 묻는다. 10초 넘게 안 보이면 잊고 다시 묻는다.
        self.assertEqual([(n['id'], n['category'], n['asked']) for n in e1['named']], [('o5', 'item', True), ('o7-1', 'vehicle', True)])
        self.assertEqual([(n['id'], n['category'], n['asked']) for n in e2['named']], [('o5', 'item', False), ('o7-1', 'structure', True)])
        self.assertEqual((len(c1), len(c2)), (2, 1))
        self.assertEqual([(n['category'], n['asked']) for n in e3['named']], [('person', True)])
        majority = V.CategoryMemory(asks=3)
        for word in ('item', 'structure', 'structure'):
            self.assertIsNone(majority.decided('o1', 0))
            majority.add('o1', word, 0)
        self.assertEqual(majority.decided('o1', 0), 'structure')
        # 두 번 같으면 끝, 다르면 3번째로 다수결
        early = V.CategoryMemory(asks=3, agree=2)
        early.add('o2', 'item', 0)
        self.assertIsNone(early.decided('o2', 0))
        early.add('o2', 'item', 0)
        self.assertEqual(early.decided('o2', 0), 'item')
        for word in ('vehicle', 'item'):
            early.add('o3', word, 0)
            self.assertIsNone(early.decided('o3', 0))
        early.add('o3', 'item', 0)
        self.assertEqual(early.decided('o3', 0), 'item')

    def test_name_scores_and_abstain(self):
        import numpy as np
        from types import SimpleNamespace as NS
        frame = np.zeros((384, 512, 3), np.uint8)
        objs = [dict(id=f'o{i}', class_id='obstacle', bbox=[200, 200, 60, 80], position=[0, 0, 1.0 + i / 10], score=1) for i in range(3)]
        steps = iter([[[NS(token='item', logprob=-0.1), NS(token='structure', logprob=-2.5)]],          # 차 큼 → item
                      [[NS(token='item', logprob=-0.69), NS(token='structure', logprob=-0.72)]],        # 차 작음 → 보류
                      [[NS(token='person', logprob=-0.69), NS(token='item', logprob=-0.70)]]])          # 사람은 보류 안 함
        class M:
            def chat(self, messages, params):
                assert params['max_tokens'] == 1 and params['num_logprobs'] == V.NAME_LOGPROBS
                return NS(text='', finish_reason='length', token_ids=[1], prompt_tokens=10, logprobs=next(steps))
        memory = V.CategoryMemory(asks=3, agree=2)
        entry, calls = V.infer_path(M(), lambda **kw: kw, 'data:x', frame, objs, 'ok', FLOOR, memory=memory, stamp_ns=0)
        self.assertEqual([(n['id'], n['category']) for n in entry['named']], [('o0', 'item'), ('o2', 'person')])
        self.assertEqual([(u['id'], u['top']) for u in entry['uncertain']], [('o1', 'item')])
        self.assertIsNone(memory.decided('o1', 0))       # 보류한 번호는 기억하지 않아 다음에 다시 묻는다
        self.assertFalse(memory.gave_up('o1'))
        memory.add_uncertain('o1', 0)
        memory.add_uncertain('o1', 0)                     # 기본 asks 3번 모두 보류 → 더 묻지 않음
        self.assertTrue(memory.gave_up('o1'))
        self.assertEqual(memory.answers['o0'], ['item'])   # 확신한 답만 기억(asks 3·agree 2라 아직 정해지지는 않음)
        self.assertEqual(len(calls), 3)
        self.assertGreater(calls[0]['margin'], 0.5)
        item = dict(schema_version=3, query_set='vlm_path', path_mode='path512_v2', stamp_ns=7, input_sha256='abc',
                    success=True, states={'path': None}, amr_queries=entry)
        self.assertEqual(check_result(item, {'stamp_ns': 7, 'input_sha256': 'abc'}), 'states')

    def test_name_retries_once_on_encoder_cache_error(self):
        # 11/18: Edge-LLM 인코더 캐시 오류면 한 화소만 바꾼 그림으로 한 번 다시 묻는다. 다른 오류는 그대로 올린다.
        import numpy as np
        import cv2
        from types import SimpleNamespace as NS
        frame = np.full((384, 512, 3), 80, np.uint8)
        objs = [dict(id='o1', class_id='obstacle', bbox=[200, 200, 60, 80], position=[0, 0, 1.0], score=1)]
        seen = []
        class M:
            def __init__(self, error):
                self.error = error
            def chat(self, messages, params):
                seen.append(messages[0]['content'][0]['image_url']['url'])
                if len(seen) == 1:
                    raise RuntimeError(self.error)
                return NS(text='', finish_reason='length', token_ids=[1], prompt_tokens=10,
                          logprobs=[[NS(token='item', logprob=-0.1), NS(token='structure', logprob=-2.5)]])
        entry, calls = V.infer_path(M('./edgellm_pybind.cpp:275: Failed to handle generation request'), lambda **kw: kw,
                                    'data:x', frame, objs, 'ok', FLOOR)
        self.assertEqual([n['category'] for n in entry['named']], ['item'])
        self.assertEqual(calls[0]['retry'], 'encoder_cache')
        self.assertNotEqual(seen[0], seen[1])  # 다른 그림 바이트(캐시를 피함)
        a, b = (cv2.imdecode(np.frombuffer(__import__('base64').b64decode(u.split(',', 1)[1]), np.uint8), cv2.IMREAD_COLOR) for u in seen)
        self.assertEqual(int(np.abs(a.astype(int) - b.astype(int)).sum()), 1)  # 한 화소의 한 값만 1 차이
        seen.clear()
        with self.assertRaises(RuntimeError):
            V.infer_path(M('CUDA out of memory'), lambda **kw: kw, 'data:x', frame, objs, 'ok', FLOOR)
        self.assertEqual(len(seen), 1)

    def test_word_probs(self):
        from types import SimpleNamespace as NS
        p = V.word_probs([[NS(token='item', logprob=0.0), NS(token=' struct', logprob=0.0), NS(token='xyz', logprob=0.0)]])
        self.assertEqual((round(p['item'], 2), round(p['structure'], 2), p['person']), (0.5, 0.5, 0.0))
        self.assertIsNone(V.word_probs([]))

    def test_name_only(self):
        import numpy as np
        frame = np.zeros((384, 512, 3), np.uint8)
        near = [dict(id='n0', class_id='obstacle', bbox=[200, 200, 60, 80], position=[0, 0, 1.0], score=1)]
        def fake_ask(model, sampling_params, calls, uri, prompt):
            calls.append({'query': 'NAME'})
            return 'item', 0.9
        original = V._ask_name
        V._ask_name = fake_ask
        try:
            empty, none_calls = V.infer_path(None, None, 'data:x')
            entry, calls = V.infer_path(None, None, 'data:x', frame, near, 'ok', FLOOR)
        finally:
            V._ask_name = original
        self.assertEqual((empty['path'], none_calls), (None, []))
        self.assertEqual([c['query'] for c in calls], ['NAME'])
        self.assertEqual(V.response_text(entry), 'path=off;categories=item')
        item = dict(schema_version=3, query_set='vlm_path', path_mode='path512_v2', stamp_ns=7, input_sha256='abc',
                    success=True, states={'path': None}, amr_queries=entry)
        self.assertEqual(check_result(item, {'stamp_ns': 7, 'input_sha256': 'abc'}), 'states')

    def test_path_names(self):
        import numpy as np
        frame = np.zeros((384, 512, 3), np.uint8)
        far = dict(id='a', class_id='obstacle', bbox=[100, 100, 60, 60], position=[0, 0, 4.5], score=1)
        small = dict(id='b', class_id='obstacle', bbox=[100, 100, 20, 60], position=[0, 0, 1.0], score=1)
        named = dict(id='c', class_id='registered:our_amr', bbox=[100, 100, 60, 60], position=[0, 0, 1.0], score=.8)
        near = [dict(id=f'n{i}', class_id='obstacle', bbox=[200, 200, 60, 80], position=[0, 0, 1.0 + i / 10], score=1) for i in (3, 1, 2, 0)]
        self.assertEqual([o['id'] for o in V.name_targets([far, small, named] + near)], ['n0', 'n1', 'n2'])
        facts = V.object_facts(near[3], FLOOR, 512, 384)
        self.assertIn('about 1.0 m ahead', facts)
        self.assertIsNone(V.object_facts(near[3], None, 512, 384))
        prompts = []

        def fake_ask(model, sampling_params, calls, uri, prompt):
            calls.append({'query': 'NAME'})
            prompts.append(prompt)
            return 'item', 0.9
        original = V._ask_name
        V._ask_name = fake_ask
        try:
            entry, calls = V.infer_path(None, None, 'data:x', frame, near, 'ok', FLOOR)
        finally:
            V._ask_name = original
        self.assertEqual([c['query'] for c in calls], ['NAME', 'NAME', 'NAME'])
        self.assertEqual([n['category'] for n in entry['named']], ['item'] * 3)
        self.assertIn(facts, prompts[0])
        self.assertEqual(V.response_text(entry), 'path=off;categories=item,item,item')
        item = dict(schema_version=3, query_set='vlm_path', path_mode='path512_v2', stamp_ns=7, input_sha256='abc',
                    success=True, states={'path': None}, amr_queries=entry)
        self.assertEqual(check_result(item, {'stamp_ns': 7, 'input_sha256': 'abc'}), 'states')
        wrong = dict(item, amr_queries=dict(entry, named=[dict(entry['named'][0], category='box')]))
        with self.assertRaises(ValueError):
            check_result(wrong, {'stamp_ns': 7, 'input_sha256': 'abc'})

    def test_ipc_accepts_v2(self):
        _, entry, _, _ = run_v2(FLOOR)
        item = dict(schema_version=3, query_set='vlm_amr_v2', path_mode='path512_v2', stamp_ns=7, input_sha256='abc',
                    success=True, states={'path': entry['path']}, amr_queries=entry)
        self.assertEqual(check_result(item, {'stamp_ns': 7, 'input_sha256': 'abc'}), 'states')
        bad = dict(item, amr_queries=dict(entry, person_in_path={'status': 'ok', 'in_path': 'maybe'}))
        with self.assertRaises(ValueError):
            check_result(bad, {'stamp_ns': 7, 'input_sha256': 'abc'})


if __name__ == '__main__':
    unittest.main(verbosity=2)
