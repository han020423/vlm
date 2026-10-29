"""ROS 전송용 전처리가 기존 VLM 입력과 같고 비정상 크기를 거부하는지 확인한다."""
import base64
from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.ipc_vlm import check_result, encode_image
from scripts.jetson_vlm import png_dimensions
from src.fast_state import encode_frame


class TransportTests(unittest.TestCase):
    def test_preprocessing_matches_existing_path512(self):
        import numpy as np
        rng = np.random.default_rng(123)
        for shape in [(800,1280,3),(1080,1920,3),(1280,800,3),(90,120,3)]:
            with self.subTest(shape=shape):
                frame = rng.integers(0,256,size=shape,dtype=np.uint8)
                uri,metadata = encode_frame(frame,512,'opencv_area')
                raw = encode_image(frame)
                self.assertEqual(raw,base64.b64decode(uri.split(',',1)[1]))
                self.assertEqual(png_dimensions(raw),tuple(metadata['sent_size']))

    def test_reject_invalid_png_before_decode(self):
        for raw in (b'',b'JPEG'+b'0'*100):
            with self.assertRaises(ValueError):
                png_dimensions(raw)
        for width,height in [(513,1),(1,513),(0,1),(1,0),(100000,100000)]:
            raw = b'\x89PNG\r\n\x1a\n'+struct.pack('>I',13)+b'IHDR'+struct.pack('>II',width,height)+b'0'*9
            with self.assertRaises(ValueError):
                png_dimensions(raw)


class OutputModeTests(unittest.TestCase):
    SENT = {'stamp_ns': 7, 'input_sha256': 'abc'}
    STATES = {'people': 'present', 'equipment': 'not_observed', 'path': 'clear'}

    def item(self, **extra):
        return dict(schema_version=1, path_mode='path512_v2', stamp_ns=7, input_sha256='abc', **extra)

    def test_existing_result_without_output_mode_is_states(self):
        self.assertEqual(check_result(self.item(success=True, states=self.STATES), self.SENT), 'states')

    def test_sentence_requires_description_not_states(self):
        ok = self.item(output_mode='sentence', success=True, description='A person stands near a rack.')
        self.assertEqual(check_result(ok, self.SENT), 'sentence')
        with self.assertRaises(ValueError):
            check_result(self.item(output_mode='sentence', success=True, description=' '), self.SENT)
        # 실패 응답은 원문 없이도 실패로 기록한다.
        self.assertEqual(check_result(self.item(output_mode='sentence', success=False, error='x'), self.SENT), 'sentence')

    def test_append_summary_keeps_states_when_summary_fails(self):
        failed = self.item(output_mode='append_summary', success=False, state_success=True,
                           states=self.STATES, summary_success=False)
        self.assertEqual(check_result(failed, self.SENT), 'append_summary')
        with self.assertRaises(ValueError):
            check_result(dict(failed, input_sha256='other'), self.SENT)
        with self.assertRaises(ValueError):
            check_result(dict(failed, states=dict(self.STATES, path='open')), self.SENT)

    def test_reject_unknown_mode_and_metadata(self):
        with self.assertRaises(ValueError):
            check_result(self.item(output_mode='event_json', success=False), self.SENT)
        with self.assertRaises(ValueError):
            check_result(dict(self.item(success=True, states=self.STATES), stamp_ns=8), self.SENT)


if __name__=='__main__':
    unittest.main(verbosity=2)
