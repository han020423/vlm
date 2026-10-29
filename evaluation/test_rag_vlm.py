"""참고 사진이 현재 관측과 분리되고 평가 정답이 VLM 입력에 유입되지 않는지 확인한다."""
import base64
from pathlib import Path
import tempfile
import unittest

from src.rag_vlm import build_rag_messages, REFERENCE_INSTRUCTION


class RagInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.scene = Path(self.temp.name) / 'scene.jpg'
        self.reference = Path(self.temp.name) / 'reference.png'
        self.scene.write_bytes(b'current-scene-bytes')
        self.reference.write_bytes(b'reference-example-bytes')
        self.ref = {'reference_id': 'R01', 'object_id': 'OBJ-CART', 'class_name': 'cart',
                    'description': '하단 바퀴가 있는 금속 카트', 'image_path': str(self.reference),
                    'expected_states': 'SECRET_EVALUATION_ANSWER', 'selection_note': 'SECRET_SELECTION_NOTE'}

    def test_current_scene_remains_first_and_original_prompt_remains_last(self):
        for count in (0, 1, 3):
            content = build_rag_messages(self.scene, 'original-four-state-prompt', [self.ref] * count)[0]['content']
            images = [item for item in content if item['type'] == 'image_url']
            self.assertEqual(len(images), 1 + count)
            decoded = [base64.b64decode(item['image_url']['url'].split(',', 1)[1]) for item in images]
            self.assertEqual(decoded, [b'current-scene-bytes'] + [b'reference-example-bytes'] * count)
            self.assertEqual(content[-1], {'type': 'text', 'text': 'original-four-state-prompt'})

    def test_references_are_labeled_and_query_answers_are_not_serialized(self):
        content = build_rag_messages(self.scene, 'prompt', [self.ref])[0]['content']
        text = '\n'.join(item['text'] for item in content if item['type'] == 'text')
        self.assertIn(REFERENCE_INSTRUCTION, text)
        self.assertIn('not observations of the CURRENT SCENE', text)
        self.assertIn('reference_id=R01', text)
        self.assertIn('OBJ-CART', text)
        self.assertIn(self.ref['description'], text)
        self.assertNotIn('SECRET_EVALUATION_ANSWER', text)
        self.assertNotIn('SECRET_SELECTION_NOTE', text)

    def test_missing_reference_is_an_error_instead_of_silent_rag_omission(self):
        self.reference.unlink()
        with self.assertRaises(FileNotFoundError):
            build_rag_messages(self.scene, 'prompt', [self.ref])


if __name__ == '__main__':
    unittest.main()
