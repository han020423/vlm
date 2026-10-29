"""속도 평가에서 세 필드·입력 바이트·원본 보존 조건을 확인한다."""

import base64
import hashlib
import io
import json
import re
from pathlib import Path
import unittest
from unittest.mock import patch
from contextlib import redirect_stderr

from evaluation.run_small_vlm_speed import image_input, keyed_gbnf, main, event_output_guide, validate_event_output
from scripts.test_edgellm import output_settings
from src.semantic import parse_keyed_response
from scripts.quantize_vlm_awq import resize_calibration_images


class SmallVlmSpeedTests(unittest.TestCase):
    def test_event_policy_keeps_occupancy_separate_from_blockage(self):
        cases = [
            ("in_path", "outside_path", "not_observed", "clear", "person_in_path", True, "stop"),
            ("outside_path", "in_path", "not_observed", "blocked_suspected", "equipment_in_path", True, "stop"),
            ("not_observed", "not_observed", "in_path", "unknown", "cargo_in_path", True, "stop"),
            ("in_path", "in_path", "not_observed", "clear", "multiple_obstacles_in_path", True, "stop"),
            ("unknown", "unknown", "unknown", "blocked_suspected", "path_blocked_suspected", True, "stop"),
            ("outside_path", "not_observed", "not_observed", "clear", "no_obstacle_observed", False, "none"),
            ("unknown", "not_observed", "not_observed", "clear", "unknown", None, "review"),
        ]
        for people, equipment, cargo, path, event, hazard, action in cases:
            value = dict(people=people, equipment=equipment, cargo=cargo, path=path,
                         event=event, hazard=hazard, action=action, summary="Visible scene assessment.")
            text = json.dumps(value, separators=(",", ":"))
            with self.subTest(event=event):
                self.assertIsNotNone(re.fullmatch(event_output_guide()[1], text))
                parsed, errors = validate_event_output(text)
                self.assertEqual(parsed, value)
                self.assertEqual(errors, [])

    def test_event_invalid_structure_or_summary_is_not_repaired(self):
        value = dict(people="not_observed", equipment="not_observed", cargo="not_observed",
                     path="clear", event="no_obstacle_observed", hazard=False, action="none", summary="No obstacle observed.")
        for change in ({"hazard": 0}, {"summary": "한글"}, {"summary": "word " * 11}, {"people": "present"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_event_output(json.dumps(dict(value, **change)))
        for text in ('{"people":"in_path","people":"outside_path"}', '{"people":', '[]'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                validate_event_output(text)
        wrong = dict(value, people="in_path")
        parsed, errors = validate_event_output(json.dumps(wrong))
        self.assertEqual(parsed, wrong)
        self.assertEqual(len(errors), 2)

    def test_image_token_limits_reject_invalid_or_native_override(self):
        for runtime, extra in (("gguf", ["--image-min-tokens", "769"]),
                               ("gguf", ["--image-min-tokens", "0"]),
                               ("edgellm", ["--image-min-tokens", "32"])):
            argv = ["benchmark", "--runtime", runtime, "--model-id", "test",
                    "--revision", "test", "--output-dir", "unused-invalid-output"] + extra
            with self.subTest(runtime=runtime, extra=extra), patch("sys.argv", argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)

    def test_awq_calibration_resize_preserves_question_and_source(self):
        from PIL import Image
        image = Image.new("RGB", (1024, 768), "red")
        question = "What is visible?"
        resized, received = next(resize_calibration_images(lambda: iter([(image, question)]), 512))
        self.assertEqual(image.size, (1024, 768))
        self.assertEqual(resized.size, (512, 384))
        self.assertEqual(received, question)
        self.assertEqual(resized.getpixel((0, 0)), (255, 0, 0))

    def test_three_fields_keep_unknown_and_unavailable(self):
        prompt, guide = output_settings(True, "keyed", path_assessment="visible_scene", omit_visibility=True)
        grammar = keyed_gbnf()
        self.assertIn("p=people; e=equipment; r=path", prompt)
        self.assertNotIn("visibility:", prompt)
        self.assertIn("unknown", grammar)
        self.assertIn("unavailable", grammar)
        self.assertNotIn('"v="', grammar)
        self.assertEqual(guide[0], "regex")
        parse_keyed_response("p=unknown;e=unknown;r=unavailable", True, omit_visibility=True)

    def test_full_scene_resize_preserves_source_and_aspect_ratio(self):
        from PIL import Image
        image = Path(__file__).resolve().parents[1] / "data/images/03_aihub_person_box_frame_025470.jpg"
        before = hashlib.sha256(image.read_bytes()).hexdigest()
        uri, note = image_input(image, 512)
        payload = base64.b64decode(uri.split(",", 1)[1])
        self.assertEqual(hashlib.sha256(image.read_bytes()).hexdigest(), before)
        self.assertEqual(note["source_sha256"], before)
        self.assertEqual(note["sent_sha256"], hashlib.sha256(payload).hexdigest())
        with Image.open(io.BytesIO(payload)) as resized:
            self.assertEqual(resized.size, tuple(note["sent_size"]))
            self.assertLessEqual(max(resized.size), 512)
            self.assertAlmostEqual(resized.width / resized.height,
                note["original_size"][0] / note["original_size"][1], places=2)


if __name__ == "__main__":
    unittest.main()
