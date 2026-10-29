"""느린 추론 중에도 영상 시계가 진행하고 최신 프레임을 받는지 검증한다."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class VideoLiveTest(unittest.TestCase):
    def test_slow_inference_does_not_queue_old_video_frames(self):
        self.check_live_transport("queue", "pil_lanczos")

    def test_shared_memory_preserves_latest_frame_and_shutdown(self):
        self.check_live_transport("shared_memory", "opencv_area")

    def test_sentence_mode_preserves_description_without_fabricating_states(self):
        self.check_live_transport("shared_memory", "opencv_area", "sentence")

    def test_event_json_reuses_original_prompt_and_validator(self):
        self.check_live_transport("shared_memory", "pil_lanczos", "event_json")

    def test_state_summary_preserves_model_text_and_marks_semantic_review(self):
        self.check_live_transport("shared_memory", "pil_lanczos", "state_summary")

    def test_state_summary_rejects_duplicate_keys_and_long_text(self):
        from scripts.run_video_vlm import validate_state_summary
        value = dict(people="present", equipment="not_observed", path="clear", summary="A person stands left of an open passage.")
        self.assertEqual(validate_state_summary(json.dumps(value)), value)
        with self.assertRaises(ValueError):
            validate_state_summary(json.dumps(value).replace('"people":', '"people":"unknown","people":', 1))
        value["summary"] = "word " * 21
        with self.assertRaises(ValueError):
            validate_state_summary(json.dumps(value))

    def test_append_summary_keeps_separate_states(self):
        self.check_live_transport("shared_memory", "opencv_area", "separate", append_summary=True)

    def test_summary_failure_cannot_replace_states(self):
        from scripts.run_video_vlm import generate_appended_summary
        from types import SimpleNamespace
        states = dict(people="present", equipment="present", path="clear")
        class Model:
            def chat(self, messages, params):
                return SimpleNamespace(text="word " * 21, finish_reason="stop", token_ids=[1]*21)
        result = generate_appended_summary(Model(), lambda **kwargs: kwargs, "data:image/png;base64,mock", states)
        self.assertFalse(result["summary_success"])
        self.assertEqual(result["summary_response"], "word " * 21)
        self.assertNotIn("states", result)
        self.assertEqual(states, dict(people="present", equipment="present", path="clear"))

    def check_live_transport(self, transport, preprocess, state_mode="joint", append_summary=False):
        import cv2
        import numpy as np
        with tempfile.TemporaryDirectory(prefix="vlm_video_") as directory:
            folder = Path(directory)
            video = folder/"input.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
            self.assertTrue(writer.isOpened())
            for index in range(80):
                frame = np.full((360, 640, 3), index*3, dtype=np.uint8)
                writer.write(frame)
            writer.release()
            completed = subprocess.run([sys.executable, "-X", "utf8", str(ROOT/"scripts/run_video_vlm.py"),
                "--video", str(video), "--headless", "--backend", "mock", "--mock-delay", "1.1",
                "--transport", transport, "--preprocess", preprocess,
                "--state-mode", state_mode,
                *(["--append-summary", "--path-mode", "path512_v2"] if append_summary else []),
                "--duration", "4.2", "--start-seconds", "1", "--output-dir", str(folder/"run")],
                capture_output=True, text=True, encoding="utf-8", timeout=35)
            self.assertEqual(completed.returncode, 0, completed.stdout+completed.stderr)
            session = json.loads((folder/"run/session.json").read_text(encoding="utf-8"))
            responses = [json.loads(line) for line in (folder/"run/responses.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertGreaterEqual(len(responses), 3)
            self.assertGreater(session["displayed_frames"], 25)
            self.assertGreaterEqual(session["final_video_seconds"], 4.8)
            self.assertTrue(all(r["success"] and r["backend"] == "mock" for r in responses))
            if state_mode == "sentence":
                self.assertTrue(all(r["description"] == r["response"] and "states" not in r for r in responses))
                self.assertIn("문장 설명", completed.stdout)
                self.assertIn("short English sentences", session["prompt"])
                self.assertIsNone(session["guided_decoding"])
            if state_mode == "event_json":
                self.assertEqual(session["prompt"], (ROOT/"data/path_event_prompt_20261015.txt").read_text(encoding="utf-8"))
                self.assertTrue(all(r["format_success"] and r["consistency_success"] and "states" not in r for r in responses))
                self.assertTrue(all(json.loads(r["response"]) == r["event_result"] for r in responses))
                self.assertEqual(session["guided_decoding"][0], "regex")
            if state_mode == "state_summary":
                self.assertEqual(session["prompt"], (ROOT/"data/state_summary_prompt_20261020.txt").read_text(encoding="utf-8"))
                self.assertTrue(all(r["format_success"] and r["semantic_review_required"] for r in responses))
                self.assertTrue(all(json.loads(r["response"]) == r["summary_result"] for r in responses))
                self.assertTrue(all("consistency_success" not in r for r in responses))
            if append_summary:
                self.assertTrue(all(r["state_success"] and r["summary_success"] for r in responses))
                self.assertTrue(all(r["states"] == dict(people="unknown", equipment="unknown", path="unknown") for r in responses))
                self.assertTrue(all(r["response"] == "p=unknown;e=unknown;r=unknown" for r in responses))
                self.assertTrue(all(r["summary_semantic_review_required"] for r in responses))
                self.assertEqual(session["model_calls_per_result"], 4)
                self.assertEqual(session["query_policy"]["word_biases"], {"path": {"clear": .2}})
            # 추론보다 영상이 10배 빠르다. 오래된 프레임이 줄지어 처리되면 인덱스가 1씩 증가한다.
            self.assertTrue(all(b["frame_index"]-a["frame_index"] >= 8 for a, b in zip(responses, responses[1:])))
            self.assertTrue(all(r["preprocessing"]["sent_size"] == [512, 288] for r in responses))
            self.assertEqual(len({r["preprocessing"]["sent_sha256"] for r in responses}), len(responses))
            # 공유 버퍼가 프레임 번호와 다른 시점의 영상으로 덮이지 않았는지 실제 입력을 대조한다.
            from scripts.run_video_vlm import image_payload
            capture = cv2.VideoCapture(str(video))
            try:
                for row in responses:
                    self.assertTrue(capture.set(cv2.CAP_PROP_POS_FRAMES, row["frame_index"]))
                    ok, expected_frame = capture.read()
                    self.assertTrue(ok)
                    _, expected = image_payload(expected_frame, 512, preprocess)
                    self.assertEqual(row["preprocessing"]["sent_sha256"], expected["sent_sha256"])
            finally:
                capture.release()
            self.assertEqual(session["transport"], transport)
            self.assertTrue(all(r["frame_to_output_ms"] >= r["inference_ms"] for r in responses))
            self.assertEqual(session["worker_exit_code"], 0)
            self.assertNotIn("resource_tracker", completed.stderr)


if __name__ == "__main__":
    unittest.main()
