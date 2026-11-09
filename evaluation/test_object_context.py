"""물체 정보(object_context) 연동의 ROS 없는 단위 검사. off일 때 기존 질의가 그대로인지 함께 본다."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import object_context
from src.fast_queries import infer_queries, query_settings
from scripts.ipc_vlm import FramePairer, LatestPairer, check_result, scale_box, send_ratio
from scripts.jetson_vlm import DetectionMatcher, MODE


class FakeReply:
    def __init__(self, text):
        self.text, self.finish_reason, self.token_ids, self.prompt_tokens = text, 'stop', [1], 10


class FakeModel:
    """질의 문장을 기록하고 허용값 중 첫 단어를 답한다."""
    def __init__(self, bundle_dir):
        self.bundle_dir, self.prompts = bundle_dir, []

    def chat(self, messages, params):
        self.prompts.append(messages[0]['content'][1]['text'])
        return FakeReply(params['guided_decoding'][1].strip('()').split('|')[0])


def run(prompt_context=None):
    with tempfile.TemporaryDirectory() as bundle:
        vocab = {w: i for i, w in enumerate(['yes', 'no', 'unknown', 'clear', 'blocked', 'unavailable'])}
        (Path(bundle)/'tokenizer.json').write_text(json.dumps({'model': {'vocab': vocab}}))
        model = FakeModel(bundle)
        states, calls = infer_queries(model, lambda **kw: kw, 'data:image/png;base64,AA', MODE, prompt_context=prompt_context)
        return model.prompts, states, calls


class ObjectContextTests(unittest.TestCase):
    REG = {'our_amr': {'category': 'transport_equipment', 'description': 'in-house mobile robot'}}

    def obj(self, cls, x, z, i='f0'):
        return dict(id=i, class_id=cls, score=1.0, bbox=[x, 100, 40, 60], position=[0, 0, z] if z else None)

    def test_describe_orders_by_distance_and_names(self):
        text = object_context.describe([self.obj('obstacle', 50, 2.3, 'f1'), self.obj('registered:our_amr', 256, 1.6, 't3'),
                                        self.obj('person', 480, None, 't4')], self.REG, 512)
        self.assertEqual(text, 'Depth and object detection found (may be incomplete): center 1.6 m: registered object '
                               '"our_amr" (transport equipment; in-house mobile robot); left 2.3 m: unidentified obstacle; right: person.')

    def test_empty_and_unavailable(self):
        self.assertEqual(object_context.describe([], {}, 512), 'Depth and object detection found no obstacles in view.')
        self.assertIsNone(object_context.context_block([self.obj('obstacle', 1, 1)], {}, 512, 'unavailable'))
        self.assertEqual(len(object_context.describe([self.obj('obstacle', 1, i + 1) for i in range(10)], {}, 512).split(';')),
                         object_context.MAX_OBJECTS)

    def test_off_keeps_original_queries_and_records(self):
        prompts, states, calls = run()
        self.assertEqual(prompts, [p for _, p, _ in query_settings(MODE)])
        self.assertTrue(all('prompt_context_sha256' not in c for c in calls))
        prompts2, states2, calls2 = run({'equipment': 'CONTEXT LINE'})
        self.assertEqual(states, states2)
        fields = [f for f, _, _ in query_settings(MODE)]
        for field, before, after in zip(fields, prompts, prompts2):
            self.assertEqual(after, 'CONTEXT LINE\n' + before if field == 'equipment' else before)
        self.assertEqual(['prompt_context_sha256' in c for c in calls2], [f == 'equipment' for f in fields])


class PairingTests(unittest.TestCase):
    def test_detection_matcher(self):
        m = DetectionMatcher(wait_s=.15)
        m.add('s:2', [1])
        self.assertEqual(m.take('s:2', 10.0, 10.0), ('ok', [1]))
        self.assertEqual(m.take('s:3', 10.0, 10.1), ('wait', None))
        self.assertEqual(m.take('s:3', 10.0, 10.2), ('unavailable', []))

    def test_frame_pairer(self):
        frames = [(i, 0., 100 + i, f'frame{i}') for i in range(5)]
        p = FramePairer(timeout_s=.6)
        self.assertEqual(p.choose(frames, {102: 'det'}, 0, 1.0), ('pair', frames[2], 'det'))
        # 짝이 끝난 뒤 timeout 전에는 기다리고, 지나면 최신 프레임만 보낸다.
        self.assertEqual(p.choose(frames, {}, 102, 1.3)[0], 'wait')
        self.assertEqual(p.choose(frames, {}, 102, 1.7), ('image', frames[-1], None))
        # 이미 보낸 시각보다 오래된 박스는 쓰지 않는다.
        self.assertEqual(p.choose(frames, {101: 'old'}, 104, 3.0)[0], 'wait')

    def test_latest_pairer(self):
        frames = [(i, 0., 1_000_000_000 + i * 100_000_000, f'frame{i}') for i in range(4)]
        p = LatestPairer(max_age_s=.6)
        boxes = {1_000_000_000: 'old', 1_100_000_000: 'new'}
        self.assertEqual(p.choose(frames, boxes, 0, 1.0), ('pair', frames[-1], 'new'))
        self.assertEqual(p.choose(frames, boxes, frames[-1][2], 1.0)[0], 'wait')
        self.assertEqual(p.choose(frames, {}, 0, 1.0), ('image', frames[-1], None))
        self.assertEqual(p.choose(frames, {100_000_000: 'stale'}, 0, 1.0), ('image', frames[-1], None))
        self.assertEqual(p.choose([], boxes, 0, 1.0)[0], 'wait')

    def test_scale(self):
        import numpy as np
        self.assertAlmostEqual(send_ratio(np.zeros((480, 640, 3))), 0.8)
        self.assertEqual(scale_box(320, 240, 100, 50, 0.8), (256.0, 192.0, 80.0, 40.0))


class ResultCheckTests(unittest.TestCase):
    SENT = {'stamp_ns': 7, 'input_sha256': 'abc'}
    STATES = {'people': 'present', 'equipment': 'not_observed', 'path': 'clear'}

    def item(self, **extra):
        return dict(path_mode='path512_v2', stamp_ns=7, input_sha256='abc', success=True, states=self.STATES, **extra)

    def test_schema2_requires_object_context(self):
        ok = self.item(schema_version=2, object_context={'status': 'ok', 'objects': []})
        self.assertEqual(check_result(ok, self.SENT), 'states')
        with self.assertRaises(ValueError):
            check_result(self.item(schema_version=2), self.SENT)
        self.assertEqual(check_result(self.item(schema_version=1), self.SENT), 'states')


if __name__ == '__main__':
    unittest.main(verbosity=2)
