"""이벤트 번역(scripts/event_translator.py의 translate_event·Translator)의 ROS 없는 단위 검사(11/20).

가짜 번역기로 이벤트 모양별 필드를 보고, 모델 폴더가 있으면 실제 모델로 몇 문장을 번역해 본다(없으면 건너뜀).
"""
import json
from pathlib import Path
import sys
import unittest
from collections import OrderedDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import event_translator as T  # noqa: E402


class Fake:
    name = 'fake'
    vocab = {'person', 'on', 'floor', 'not', 'moving', 'kiosk', 'ahead', 'stays'}

    def __init__(self):
        self.calls = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return ['한국어 ' + t for t in texts]

    def unknown(self, text):
        return sorted(T.words(text) - self.vocab)


class Broken(Fake):
    def __call__(self, texts):
        raise RuntimeError('boom')


class TranslateEventTests(unittest.TestCase):
    def test_abnormal_top_level(self):
        ev = dict(kind='abnormal', stamp_ns=7, see='Person on floor', implication='Person not moving', situation='Person sprawled',
                  expected='stays', target=dict(kind='person'))
        fake = Fake()
        new, rows = T.translate_event(ev, fake)
        self.assertEqual(new['see_ko'], '한국어 Person on floor')
        self.assertEqual(new['situation_ko'], '한국어 Person sprawled')
        self.assertEqual(new['see'], 'Person on floor')  # 원문 유지
        self.assertNotIn('see_ko', ev)  # 받은 이벤트는 그대로
        self.assertEqual(len(fake.calls), 1)  # 한 이벤트 = 번역 한 번
        self.assertEqual(new['translation']['model'], 'fake')
        self.assertEqual(new['translation']['unknown_words'], ['sprawled'])
        self.assertEqual([r['unknown'] for r in rows], [[], [], ['sprawled']])
        self.assertNotIn('expected_ko', new)

    def test_blocked_detail(self):
        ev = dict(kind='blocked_detail', event_id='path-r-3', detail=dict(see='Kiosk ahead', implication='', situation='Kiosk stays',
                                                                            expected='stays'))
        new, rows = T.translate_event(ev, Fake())
        self.assertEqual(new['detail']['see_ko'], '한국어 Kiosk ahead')
        self.assertEqual(new['detail']['situation_ko'], '한국어 Kiosk stays')
        self.assertNotIn('implication_ko', new['detail'])  # 빈 문장은 안 바꿈
        self.assertNotIn('see_ko', new)
        self.assertEqual(len(rows), 2)

    def test_events_without_sentences_pass_through(self):
        for ev in (dict(kind='blocked', event_id='path-r-3', detail=None, nearest_m=.4),
                   dict(kind='still_blocked', event_id='path-r-3', blocked_s=35.),
                   dict(kind='cleared', event_id='path-r-3', blocked_s=40.)):
            new, rows = T.translate_event(ev, Fake())
            self.assertEqual(new, ev)
            self.assertEqual(rows, [])

    def test_failure_keeps_event(self):
        ev = dict(kind='abnormal', see='Person on floor', implication='x', situation='y')
        for translator in (Broken(), None):
            new, rows = T.translate_event(ev, translator, 'quickmt_x')
            self.assertIsNone(new['see_ko'])
            self.assertIn('error', new['translation'])
            self.assertEqual(new['see'], 'Person on floor')
            self.assertEqual(len(rows), 3)
        self.assertEqual(T.translate_event(ev, None, 'quickmt_x')[0]['translation']['model'], 'quickmt_x')

    def test_result_is_json(self):
        new, _ = T.translate_event(dict(kind='abnormal', see='Person on floor', implication='a', situation='b'), Fake())
        json.dumps(new, ensure_ascii=False)


class ScreenKoTests(unittest.TestCase):
    """IPC 화면 '최근 이벤트' 줄에 번역(<prefix>/event_ko)이 붙는지(scripts/ipc_vlm.py Link.note_event·note_event_ko)."""

    def setUp(self):
        import threading
        from collections import deque
        sys.path.insert(0, str(ROOT))
        from scripts.ipc_vlm import Link
        self.Link = Link
        self.link = type('L', (), {})()
        self.link.lock, self.link.recent_events, self.link.event_ko = threading.Lock(), deque(maxlen=6), {}

    def note(self, ev):
        self.Link.note_event(self.link, ev)

    def note_ko(self, ev):
        self.Link.note_event_ko(self.link, ev)

    def test_ko_after_event(self):
        ev = dict(kind='abnormal', stamp_ns=5, situation='Person not moving')
        self.note(ev)
        self.note_ko(dict(ev, situation_ko='사람이 움직이지 않음'))
        self.assertEqual(self.link.recent_events[0][3:], ('Person not moving', '사람이 움직이지 않음'))

    def test_ko_before_event_and_detail(self):
        ev = dict(kind='blocked_detail', event_id='path-r-3', detail=dict(situation='Kiosk stays'))
        self.note_ko(dict(ev, detail=dict(situation='Kiosk stays', situation_ko='키오스크가 남아 있음')))
        self.note(ev)
        self.assertEqual(self.link.recent_events[0][3:], ('Kiosk stays', '키오스크가 남아 있음'))
        self.assertEqual(self.link.event_ko, {})

    def test_no_ko(self):
        self.note(dict(kind='blocked', event_id='path-r-3', nearest_m=.4))
        self.note_ko(dict(kind='blocked', event_id='path-r-3', nearest_m=.4))
        self.assertEqual(self.link.recent_events[0][3:], ('앞 0.4 m', None))


class SituationKoTests(unittest.TestCase):
    """화면 4B 칸 번역(11/20): translate_situation과 Link.note_situation_ko·situation_text."""

    def test_translate_situation(self):
        item = dict(request_id='cam:7', source_id='cam', stamps_ns=[1, 2, 7], status='normal', image_png='xx',
                    answer=dict(see='Kiosk ahead', implication='Nothing', situation='Kiosk stays', expected='stays', status='normal'))
        out, rows = T.translate_situation(item, Fake())
        self.assertEqual((out['request_id'], out['see_ko'], out['situation_ko']), ('cam:7', '한국어 Kiosk ahead', '한국어 Kiosk stays'))
        self.assertNotIn('image_png', out)
        self.assertEqual(len(rows), 3)
        self.assertEqual(T.translate_situation(dict(request_id='cam:8', answer={}), Fake()), (None, []))
        failed, _ = T.translate_situation(item, Broken())
        self.assertIsNone(failed['situation_ko'])

    def test_screen_text(self):
        import threading
        sys.path.insert(0, str(ROOT))
        from scripts.ipc_vlm import Link
        link = type('L', (), {})()
        link.lock, link.source, link.situation_ko = threading.Lock(), 'cam', OrderedDict()
        item = dict(request_id='cam:7', answer=dict(see='Kiosk ahead', situation='Kiosk stays'))
        self.assertEqual(Link.situation_text(link, item, 'situation'), 'Kiosk stays')  # 번역 전에는 영어
        Link.note_situation_ko(link, dict(request_id='cam:7', source_id='cam', situation_ko='키오스크가 그대로 있음', see_ko=None))
        Link.note_situation_ko(link, dict(request_id='cam:9', source_id='other', situation_ko='다른 카메라'))
        self.assertEqual(Link.situation_text(link, item, 'situation'), '키오스크가 그대로 있음')
        self.assertEqual(Link.situation_text(link, item, 'see'), 'Kiosk ahead')  # 번역 실패(None)면 영어
        self.assertEqual(list(link.situation_ko), ['cam:7'])


@unittest.skipUnless((T.MODEL / 'model.bin').is_file(), '번역 모델 없음')
class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr = T.Translator(T.MODEL, threads=2)

    def test_translates_known_sentences(self):
        new, rows = T.translate_event(dict(kind='abnormal', see='Cable on floor, chair, desk', implication='Cable may trip people',
                                           situation='Person lying on floor, not moving'), self.tr)
        for k in T.KEYS:
            self.assertTrue(new[k + '_ko'])
            self.assertNotRegex(new[k + '_ko'], r'[A-Za-z]{2,}')
        self.assertIn('바닥', new['situation_ko'])
        self.assertLess(new['translation']['ms'], 2000)
        self.assertEqual(new['translation']['unknown_words'], [])

    def test_unknown_words(self):
        self.assertEqual(self.tr.unknown('Worker sprawled on floor'), ['sprawled'])


if __name__ == '__main__':
    unittest.main()
