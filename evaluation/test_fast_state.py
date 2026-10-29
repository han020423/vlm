"""전처리 기준선 보존과 불균형 상태 채점의 실패 처리를 확인한다."""

from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from src.fast_queries import infer_queries, states_from_calls, query_settings, ENSEMBLE_MODE, BINARY_MODE

from evaluation.run_fast_state_matrix import score
from evaluation.run_small_vlm_speed import image_input
from src.fast_state import encode_file


class FastStateTest(unittest.TestCase):
    def test_binary_path_keeps_people_equipment_and_rejects_unknown(self):
        from unittest.mock import Mock
        self.assertEqual(query_settings(BINARY_MODE)[:2], query_settings('simple')[:2])
        self.assertEqual(set(query_settings(BINARY_MODE)[2][2]), {'clear','blocked'})
        for word, expected in [('clear','clear'),('blocked','blocked_suspected')]:
            model=Mock()
            model.chat.side_effect=[SimpleNamespace(text=t,finish_reason='stop',token_ids=[1,2],prompt_tokens=100)
                                    for t in ('unknown','no',word)]
            states,calls=infer_queries(model,lambda **kwargs:kwargs,'same-frame',BINARY_MODE)
            self.assertEqual(states,dict(people='unknown',equipment='not_observed',path=expected))
            self.assertEqual(model.chat.call_count,3)
            self.assertEqual(model.chat.call_args.args[1]['guided_decoding'],('regex','(clear|blocked)'))
            calls[2]['response']='unknown'
            with self.assertRaises(ValueError): states_from_calls(calls,BINARY_MODE)

    def test_original_file_input_bytes_are_preserved(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"input.png"
            Image.new("RGB", (1300, 710), (220, 20, 40)).save(path)
            old_uri, old_meta = image_input(path, 512)
            uri, meta = encode_file(path, 512, "pil_lanczos")
            self.assertEqual(uri, old_uri)
            self.assertEqual(meta["sent_size"], old_meta["sent_size"])
            self.assertEqual(meta["sent_sha256"], old_meta["sent_sha256"])

    def test_failure_counts_as_wrong_and_always_clear_has_no_blocked_recall(self):
        annotations = {"images": []}
        rows = []
        for i in range(10):
            expected = dict(people="present", equipment="present", path="clear" if i < 9 else "blocked_suspected")
            annotations["images"].append(dict(number=i, image_sha256=str(i), expected_states=expected))
            rows.append(dict(image_number=i, image_sha256=str(i), success=i != 0,
                             states=dict(people="present", equipment="present", path="clear"), pipeline_ms=500))
        result = score(rows, annotations)
        self.assertEqual(result["failed"], 1)
        self.assertEqual(result["accuracy"]["path"], .8)
        self.assertEqual(result["blocked_recall"], 0)
        self.assertEqual(result["accuracy"]["equipment"], .9)

    def test_image_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            score([dict(image_number=1, image_sha256="different")],
                  {"images": [dict(number=1, image_sha256="original")]})

    def test_separate_queries_preserve_raw_words_and_same_image(self):
        from unittest.mock import Mock
        model = Mock()
        model.chat.side_effect = [SimpleNamespace(text=t, finish_reason="stop", token_ids=[1, 2], prompt_tokens=100)
                                  for t in ("yes", "no", "unknown")]
        states, calls = infer_queries(model, lambda **kwargs: kwargs, "data:image/png;base64,example", "simple")
        self.assertEqual(states, dict(people="present", equipment="not_observed", path="unknown"))
        self.assertEqual([c["response"] for c in calls], ["yes", "no", "unknown"])
        for call in model.chat.call_args_list:
            self.assertEqual(call.args[0][0]["content"][0]["image_url"]["url"], "data:image/png;base64,example")
            self.assertFalse(call.args[1]["reuse_context"])

    def test_complementary_path_evidence_and_uncertainty(self):
        for route, near, expected in (("blocked", "no", "blocked_suspected"),
                                      ("clear", "yes", "blocked_suspected"),
                                      ("clear", "no", "clear"),
                                      ("unknown", "no", "unknown"),
                                      ("unavailable", "no", "unavailable")):
            calls = [dict(field=field, response=response, finish_reason="stop")
                     for (field, _, _), response in zip(query_settings(ENSEMBLE_MODE), ("yes", "no", route, near))]
            with self.subTest(route=route, near=near):
                self.assertEqual(states_from_calls(calls, ENSEMBLE_MODE)["path"], expected)
        with self.assertRaises(ValueError):
            states_from_calls(calls[:3], ENSEMBLE_MODE)
        calls[2]["response"] = "blocked"
        self.assertEqual(states_from_calls(calls[:3], ENSEMBLE_MODE)["path"], "blocked_suspected")

    def test_route_bias_uses_runtime_vocabulary_and_does_not_change_people_equipment(self):
        import json
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/"tokenizer.json").write_text(json.dumps({"model": {"vocab": {"clear": 12345}}}))
            model = Mock(bundle_dir=directory)
            model.chat.side_effect = [SimpleNamespace(text=t, finish_reason="stop", token_ids=[1, 2], prompt_tokens=100)
                                      for t in ("yes", "no", "clear", "yes")]
            states, calls = infer_queries(model, lambda **kwargs: kwargs, "same-image", ENSEMBLE_MODE)
            self.assertEqual(states["path"], "blocked_suspected")
            parameters = [c.args[1] for c in model.chat.call_args_list]
            self.assertEqual(parameters[2]["logit_bias"], {12345: 1.0})
            self.assertTrue(all("logit_bias" not in parameters[i] for i in (0, 1, 3)))
            self.assertEqual(calls[2]["word_bias"], {"clear": 1.0})


if __name__ == "__main__":
    unittest.main()
