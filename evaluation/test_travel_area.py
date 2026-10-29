"""이동 공간 응답 파싱과 기존 상태 보존을 GPU 없이 확인한다."""

from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.travel_area import OBJECT_LABELS, QUERIES, consistency_flags, infer_additions, parse_answer
from src.fast_queries import query_settings, query_policy


class TravelAreaTests(unittest.TestCase):
    def test_multilabel_order(self):
        self.assertEqual(len(OBJECT_LABELS), 33)
        for label in OBJECT_LABELS:
            self.assertIsNotNone(re.fullmatch("(" + "|".join(OBJECT_LABELS) + ")", label))
        self.assertEqual(parse_answer("travel_area_objects", "person,equipment,cargo"),
                         ["person", "equipment", "cargo"])

    def test_unknown_is_not_none_observed(self):
        self.assertIsNone(parse_answer("travel_area_objects", "unknown"))
        self.assertEqual(parse_answer("travel_area_objects", "none"), [])

    def test_invalid_rejected(self):
        for answer in ("", "person,none", "equipment,person", "person,person", "yes", "person "):
            with self.assertRaises(ValueError):
                parse_answer("travel_area_objects", answer)
        with self.assertRaises(ValueError):
            parse_answer("occupancy", "blocked")

    def test_occupancy(self):
        for value in ("none", "partial", "extensive", "unknown"):
            self.assertEqual(parse_answer("occupancy", value), value)

    def test_no_state_mutation(self):
        states = {"people": "not_observed", "equipment": "present", "path": "clear"}
        before = dict(states)
        self.assertEqual(consistency_flags(states, ["person"], "none"),
                         ["objects_but_no_occupancy", "person_in_area_but_not_in_scene"])
        self.assertEqual(states, before)
        self.assertEqual(consistency_flags(states, ["equipment"], "partial"), [])

    def test_failed_addition_is_separate(self):
        class Model:
            def chat(self, messages, sampling):
                if sampling["max_tokens"] == 24:
                    return SimpleNamespace(text="person,", finish_reason="length", token_ids=[1], prompt_tokens=10)
                return SimpleNamespace(text="partial", finish_reason="stop", token_ids=[1], prompt_tokens=10)
        values, calls = infer_additions(Model(), lambda **kw: kw, "same-image")
        self.assertEqual(values, {"occupancy": "partial"})
        self.assertFalse(calls[0]["success"])
        self.assertTrue(calls[1]["success"])
        self.assertEqual(calls[0]["image_uri_sha256"], calls[1]["image_uri_sha256"])

    def test_base_configuration(self):
        self.assertEqual([q[0] for q in query_settings("path512_v2")], ["people", "equipment", "path"])
        self.assertEqual(query_policy("path512_v2")["word_biases"], {"path": {"clear": 0.2}})
        self.assertEqual(len(QUERIES), 2)


if __name__ == "__main__":
    unittest.main()
