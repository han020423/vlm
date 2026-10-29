"""모델·GPU 없이 시멘틱 검증과 이벤트 변환을 확인하는 회귀 테스트."""

import argparse
import copy
import json
import sys
import contextlib
import io
import tempfile
import unittest
import importlib.util
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.semantic import (
    SemanticValidationError, parse_semantic_response, convert_events,
    attach_semantic_result, add_semantic_arguments, resolve_semantic_arguments,
    semantic_json_schema,
    build_status_prompt, status_json_schema, parse_status_response, convert_status_events,
    build_minimal_prompt, minimal_json_schema, parse_minimal_response, convert_minimal_events,
    semantic_schema_version,
    COMPACT_STATE_CODES, parse_compact_response, build_compact_prompt,
    parse_values_response, build_values_prompt,
)
from evaluation.evaluate_results import compare_results, equipment_reference


def observation():
    """이미지 내용과 무관한 단위 테스트 입력을 만든다."""
    return {"objects": [], "relations": [], "people": "not_observed",
            "visibility": {"status": "clear", "reason": ""},
            "path": {"status": "unknown", "reason": ""}, "summary": "Empty scene."}


class FastVLMConstraintTests(unittest.TestCase):
    """문법 제약이 정답을 주입하거나 unknown 상태를 제거하지 않는지 확인한다."""

    class Tokenizer:
        eos_token_id = 999

        def encode(self, text, add_special_tokens=False):
            return [ord(char) for char in text]

    class Prefix:
        def __init__(self, ids):
            self.ids = ids

        def tolist(self):
            return self.ids

    def test_all_minimal_state_combinations_allowed(self):
        import itertools
        from evaluation.run_fastvlm_benchmark import allowed_json_tokens
        schema = minimal_json_schema(True)
        keys = list(schema["properties"])
        combos = itertools.product(*(schema["properties"][key]["enum"] for key in keys))
        for values in combos:
            text = json.dumps(dict(zip(keys, values)), separators=(",", ":"))
            callback = allowed_json_tokens(self.Tokenizer(), schema)
            prefix = []
            for token in self.Tokenizer().encode(text) + [999]:
                self.assertIn(token, callback(0, self.Prefix(prefix)))
                prefix.append(token)
            parse_minimal_response(text, True)

    def test_invalid_prefix_is_not_silently_repaired(self):
        from evaluation.run_fastvlm_benchmark import allowed_json_tokens
        callback = allowed_json_tokens(self.Tokenizer(), minimal_json_schema(True))
        callback(0, self.Prefix([]))
        with self.assertRaises(RuntimeError):
            callback(0, self.Prefix([123456]))

    def test_padding_preserves_whole_wide_scene(self):
        from PIL import Image
        from evaluation.run_fastvlm_benchmark import pad_vision_image
        image = Image.new("RGB", (8, 4), (10, 20, 30))
        padded = pad_vision_image(image, [0, 0, 0])
        self.assertEqual(padded.size, (8, 8))
        self.assertEqual(padded.getpixel((0, 2)), (10, 20, 30))
        self.assertEqual(padded.getpixel((7, 5)), (10, 20, 30))
        self.assertEqual(padded.getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(image.size, (8, 4))

    def test_square_padding_does_not_change_image(self):
        from PIL import Image
        from evaluation.run_fastvlm_benchmark import pad_vision_image
        image = Image.new("RGB", (4, 4), (1, 2, 3))
        self.assertIs(pad_vision_image(image, [0, 0, 0]), image)


class CompactStateTests(unittest.TestCase):
    """출력 표현을 줄여도 기존 상태·이벤트와 실패 처리가 유지되는지 확인한다."""

    def test_all_codes_equivalent_to_minimal(self):
        import itertools
        for letters in itertools.product(*(codes for codes in COMPACT_STATE_CODES.values())):
            encoded = "".join(letters)
            expected = {field: mapping[letter] for (field, mapping), letter in zip(COMPACT_STATE_CODES.items(), letters)}
            actual = parse_compact_response(encoded, True)
            self.assertEqual(actual, expected)
            self.assertEqual(convert_minimal_events(actual, True), convert_minimal_events(expected, True))

    def test_invalid_codes_not_repaired(self):
        for value in (None, True, [], "", "NNC", "NNCCX", "nncc", "NN C", '"NNCC"', "```NNCC```", "ANCC", "NNQC"):
            with self.subTest(value=value), self.assertRaises(SemanticValidationError):
                parse_compact_response(value, True)
        self.assertEqual(parse_compact_response(" NNCU\n")["path"], "unknown")
        with self.assertRaises(SemanticValidationError):
            parse_compact_response("NNCC", False)

    def test_full_definitions_preserved(self):
        for forward in (False, True):
            self.assertTrue(build_compact_prompt(forward).endswith(build_minimal_prompt(forward).split("\n", 1)[1]))
            self.assertLess(len(build_compact_prompt(forward, True)), len(build_compact_prompt(forward)))
            self.assertIn("not transport equipment", build_compact_prompt(forward, True))
            self.assertIn("U=unknown", build_compact_prompt(forward, True))

    def test_raw_preserved_and_unknown_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "frame.jpg"
            image.write_bytes(b"test-hash-only")
            result = {"image": str(image), "response": "UULX", "success": True, "latency_ms": 10,
                      "finish_reason": "stop", "response_encoding": "codes"}
            attach_semantic_result(result, True, "minimal")
            self.assertTrue(result["pipeline_success"])
            self.assertEqual(result["response"], "UULX")
            self.assertEqual(result["structured_result"]["people"], "unknown")
            self.assertEqual(result["structured_result"]["path"], "unavailable")
            self.assertTrue(all(e["evidence"] is None for e in result["structured_result"]["ai_events"]))
            for invalid in ("NNCC extra", '{"people":"present"}'):
                broken = dict(result, response=invalid, latency_ms=10)
                attach_semantic_result(broken, True, "minimal")
                self.assertFalse(broken["pipeline_success"])
                self.assertIsNone(broken["structured_result"]["ai_events"])

    def test_raw_evaluator_reads_codes_only_when_declared(self):
        from evaluation.evaluate_results import diagnose_raw_states
        reference = {"image_sha256": "test", "equipment_presence": {"state": "not_observed"},
                     "proposed_events": {name: {"state": "not_observed"} for name in (
                         "person_presence", "visibility_degraded", "path_blocked_suspected", "path_visibility_unavailable")}}
        result = {"image": "frame.jpg", "image_sha256": "test", "response": "NNCC", "success": True,
                  "finish_reason": "stop", "semantic_profile": "minimal", "response_encoding": "codes",
                  "semantic_forward_view_assumed": True}
        scores = diagnose_raw_states([result], {"frame.jpg": reference})["counts"]
        self.assertEqual(scores["equipment_presence"]["matched"], 1)
        scores = diagnose_raw_states([dict(result, response_encoding="json")], {"frame.jpg": reference})["counts"]
        self.assertEqual(scores["equipment_presence"]["prediction_failed"], 1)

    def test_statistics_no_fabricated_samples(self):
        from evaluation.run_speed_experiment import distribution
        self.assertIsNone(distribution([None]))
        self.assertEqual(distribution([5, 1, None, 3])["p95"], 5)
        self.assertEqual(distribution([5, 1, 3])["count"], 3)

    def test_natural_values_equivalent_and_strict(self):
        import itertools
        for values in itertools.product(*(codes.values() for codes in COMPACT_STATE_CODES.values())):
            expected = dict(zip(COMPACT_STATE_CODES, values))
            self.assertEqual(parse_values_response(" ".join(values), True), expected)
        for invalid in (True, "present clear unknown", "present present clear unknown extra",
                        "present  present clear unknown", "P P C U", "present,present,clear,unknown"):
            with self.subTest(value=invalid), self.assertRaises(SemanticValidationError):
                parse_values_response(invalid, True)
        with self.assertRaises(SemanticValidationError):
            parse_values_response("present present clear clear", False)
        self.assertTrue(build_values_prompt(True).endswith(build_minimal_prompt(True).split("\n", 1)[1]))

    def test_values_attach_and_evaluator(self):
        import hashlib
        from evaluation.evaluate_results import diagnose_raw_states
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.jpg"
            path.write_bytes(b"value-hash-test")
            response = "present not_observed clear unknown"
            result = {"image": str(path), "response": response, "success": True, "latency_ms": 10,
                      "finish_reason": "stop", "response_encoding": "values"}
            attach_semantic_result(result, False, "minimal")
            self.assertTrue(result["pipeline_success"])
            self.assertEqual(result["response"], response)
            reference = {"image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "equipment_presence": {"state": "not_observed"}, "proposed_events": {
                             name: {"state": "present" if name == "person_presence" else "not_observed"}
                             for name in ("person_presence", "visibility_degraded", "path_blocked_suspected", "path_visibility_unavailable")}}
            scores = diagnose_raw_states([result], {"frame.jpg": reference})["counts"]
            self.assertEqual(scores["person_presence"]["matched"], 1)
            self.assertEqual(scores["equipment_presence"]["matched"], 1)


class VisibilityAblationTests(unittest.TestCase):
    """시야 생략을 정상 시야로 채우거나 다른 상태의 의미를 바꾸지 않는지 확인한다."""

    def test_only_visibility_instruction_removed(self):
        from evaluation.run_prompt_experiment import visibility_candidates
        baseline, reduced = visibility_candidates()
        original = build_minimal_prompt(True)
        self.assertEqual(baseline["prompt"], original)
        expected = original.replace("four string values, keys in order: people, equipment, visibility, path.",
                                    "three string values, keys in order: people, equipment, path.").replace(
            "visibility: limited if blur, darkness or haze restricts main object identification; otherwise clear or unknown. ", "")
        self.assertEqual(reduced["prompt"], expected)
        self.assertNotIn("visibility", reduced["prompt"])
        self.assertIn("unknown", reduced["prompt"])
        self.assertTrue(reduced["prompt"].endswith(original[original.index("For this development test only,"):]))

    def test_three_state_parser_is_strict(self):
        import itertools
        schema = minimal_json_schema(True, True)
        self.assertEqual(schema["required"], ["people", "equipment", "path"])
        for values in itertools.product(*(r["enum"] for r in schema["properties"].values())):
            data = dict(zip(schema["required"], values))
            self.assertEqual(parse_minimal_response(json.dumps(data), True, True), data)
        for data in ({"people": "present", "equipment": "present"},
                     {"people": True, "equipment": "present", "path": "unknown"},
                     {"people": "present", "equipment": "present", "path": "unknown", "visibility": "clear"}):
            with self.assertRaises(SemanticValidationError):
                parse_minimal_response(json.dumps(data), True, True)
        with self.assertRaises(SemanticValidationError):
            parse_minimal_response('{"people":"present","equipment":"present","path":"clear"}', False, True)

    def test_removed_visibility_not_normal_or_event(self):
        data = {"people": "not_observed", "equipment": "not_observed", "path": "clear"}
        result = convert_minimal_events(data, True, True)
        self.assertNotIn("visibility", result)
        self.assertNotIn("visibility_degraded", result["event_assessments"])
        self.assertFalse(result["context"]["visibility_assessed"])
        self.assertEqual(result["analysis_status"], "ok")
        self.assertEqual(result["ai_events"], [])
        for path in ("unavailable", "unknown"):
            uncertain = convert_minimal_events(dict(data, people="unknown", path=path), True, True)
            self.assertEqual(uncertain["people"], "unknown")
            self.assertEqual(uncertain["path"], path)
            self.assertEqual(uncertain["analysis_status"], "partial")
            self.assertFalse(any(e["type"] == "visibility_degraded" for e in uncertain["ai_events"]))

    def test_attachment_and_omitted_scoring(self):
        from evaluation.evaluate_results import diagnose_raw_states
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "frame.jpg"
            image.write_bytes(b"hash-only-no-inference")
            result = {"image": str(image), "response": '{"people":"not_observed","equipment":"not_observed","path":"clear"}',
                      "success": True, "finish_reason": "stop", "latency_ms": 10}
            attach_semantic_result(result, True, "minimal", True)
            self.assertTrue(result["pipeline_success"])
            self.assertEqual(result["structured_result"]["schema_version"], semantic_schema_version("minimal", True))
            reference = {"image_sha256": result["image_sha256"], "equipment_presence": {"state": "not_observed"},
                         "proposed_events": {f: {"state": "not_observed"} for f in (
                             "person_presence", "visibility_degraded", "path_blocked_suspected", "path_visibility_unavailable")}}
            scores = diagnose_raw_states([result], {image.name: reference}, True)["counts"]
            self.assertEqual(scores["equipment_presence"]["matched"], 1)
            self.assertEqual(scores["visibility_degraded"]["omitted_by_profile"], 1)
            self.assertEqual(scores["visibility_degraded"]["prediction_failed"], 0)
            broken = dict(result, response='{"people":"present"}', latency_ms=10)
            attach_semantic_result(broken, True, "minimal", True)
            self.assertFalse(broken["pipeline_success"])
            self.assertIsNone(broken["structured_result"]["ai_events"])


class SemanticTests(unittest.TestCase):
    """실패·불확실·음성 결과를 서로 혼동하지 않는지 확인한다."""

    def test_valid_wrappers(self):
        text = json.dumps(observation())
        for wrapped in (text, "```json\n" + text + "\n```", "<think>\n</think>" + text):
            self.assertEqual(parse_semantic_response(wrapped), observation())

    def test_invalid_json(self):
        text = json.dumps(observation())
        for invalid in ("", text + text, "explanation " + text,
                        text.replace('"summary":', '"people":"unknown","summary":'),
                        text.replace('"Empty scene."', "NaN")):
            with self.subTest(invalid=invalid):
                with self.assertRaises(SemanticValidationError):
                    parse_semantic_response(invalid)

    def test_invalid_schema(self):
        variants = []
        item = observation(); item["extra"] = True; variants.append(item)
        item = observation(); item["objects"] = [{"id": "a", "category": "invalid", "position": "left"}]; variants.append(item)
        item = observation(); item["people"] = "present"; variants.append(item)
        item = observation(); item["relations"] = [{"subject": "a", "relation": "on", "object": "b"}]; variants.append(item)
        item = observation(); item["visibility"]["status"] = "limited"; variants.append(item)
        item = observation(); item["path"] = {"status": "blocked_suspected", "reason": "object"}; variants.append(item)
        for item in variants:
            with self.subTest(item=item):
                with self.assertRaises(SemanticValidationError):
                    parse_semantic_response(json.dumps(item))

    def test_object_and_relation_integrity(self):
        item = observation()
        item["objects"] = [{"id": "a", "category": "person", "position": "center"}]
        item["people"] = "present"
        for relation in ({"subject": "a", "relation": "on", "object": "a"},
                         {"subject": "a", "relation": "on", "object": "missing"}):
            item["relations"] = [relation]
            with self.assertRaises(SemanticValidationError):
                parse_semantic_response(json.dumps(item))
        item["relations"] = []; item["objects"] *= 2
        with self.assertRaises(SemanticValidationError):
            parse_semantic_response(json.dumps(item))

    def test_transport_not_fixed_machine(self):
        item = observation()
        item["objects"] = [{"id": "a", "category": "person", "position": "center"},
                           {"id": "b", "category": "industrial_equipment", "position": "right"}]
        item["people"] = "present"
        self.assertEqual(convert_events(item)["event_assessments"]["person_equipment_coexistence"], "not_observed")
        item["objects"][1]["category"] = "pallet_jack"
        self.assertEqual(convert_events(item)["event_assessments"]["person_equipment_coexistence"], "present")

    def test_uncertainty_not_normal(self):
        item = observation(); item["people"] = "unknown"
        result = convert_events(item)
        self.assertEqual(result["analysis_status"], "partial")
        self.assertEqual(result["event_assessments"]["person_presence"], "unknown")
        self.assertEqual(result["ai_events"], [])

    def test_visibility_does_not_imply_path(self):
        item = observation(); item["visibility"] = {"status": "limited", "reason": "dark"}
        result = convert_events(item, True)
        self.assertEqual([event["type"] for event in result["ai_events"]], ["visibility_degraded"])

    def test_conditional_path_events(self):
        for status, event in (("blocked_suspected", "path_blocked_suspected"),
                              ("unavailable", "path_visibility_unavailable")):
            item = observation(); item["path"] = {"status": status, "reason": "visible obstruction"}
            parsed = parse_semantic_response(json.dumps(item), True)
            events = convert_events(parsed, True)["ai_events"]
            self.assertEqual([entry["type"] for entry in events], [event])
            self.assertEqual(events[0]["suggested_action"], "request_operator_review")
            self.assertEqual(convert_events(parsed, False)["ai_events"], [])

    def test_cli_defaults(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--prompt"); parser.add_argument("--max-new-tokens", type=int)
        add_semantic_arguments(parser)
        normal = resolve_semantic_arguments(parser.parse_args([]), parser)
        semantic = resolve_semantic_arguments(parser.parse_args(["--semantic"]), parser)
        self.assertIsNone(normal.prompt); self.assertEqual(normal.max_new_tokens, 128)
        self.assertIn("JSON", semantic.prompt); self.assertEqual(semantic.max_new_tokens, 384)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            resolve_semantic_arguments(parser.parse_args(["--forward-view"]), parser)

    def test_result_preservation_and_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.jpg"; path.write_bytes(b"test-only")
            raw = {"image": str(path), "response": json.dumps(observation()), "success": True, "latency_ms": 1234.0}
            result = attach_semantic_result(copy.deepcopy(raw))
            self.assertTrue(result["pipeline_success"])
            self.assertEqual(result["response"], raw["response"])
            self.assertEqual(result["vlm_latency_ms"], 1234.0)
            self.assertGreaterEqual(result["latency_ms"], 1234.0)
            for change, code in (({"response": "broken"}, "INVALID_JSON"),
                                 ({"finish_reason": "length"}, "TRUNCATED_RESPONSE"),
                                 ({"success": False}, "INFERENCE_FAILED")):
                failed = dict(raw, **change); attach_semantic_result(failed)
                self.assertFalse(failed["pipeline_success"])
                self.assertIsNone(failed["structured_result"]["ai_events"])
                self.assertEqual(failed["semantic_error_type"], code)

    def test_grammar_schema_constraints(self):
        schema = semantic_json_schema(False)
        self.assertEqual(schema["properties"]["objects"]["maxItems"], 6)
        self.assertEqual(schema["properties"]["path"]["properties"]["status"]["enum"], ["unknown"])
        self.assertFalse(schema["additionalProperties"])

    def test_missing_image_is_explicit_failure(self):
        raw = {"image": "missing/test.jpg", "response": json.dumps(observation()),
               "success": True, "latency_ms": 20}
        attach_semantic_result(raw)
        self.assertFalse(raw["pipeline_success"])
        self.assertEqual(raw["semantic_error_type"], "IMAGE_READ_FAILED")

    def test_review_rejects_non_semantic_output(self):
        with self.assertRaises(ValueError):
            compare_results({"predictions": []}, {"images": []})

    def test_review_exclusions_and_required_categories(self):
        events = {key: {"state": "not_observed"} for key in convert_events(observation())["event_assessments"]}
        events["path_blocked_suspected"] = {"state": "present", "assessment_status": "conditional_reference"}
        events["path_visibility_unavailable"] = {"state": "unknown", "assessment_status": "not_assessed"}
        reference = {"file": "images/frame.jpg", "image_sha256": "hash", "proposed_events": events,
                     "objects": [{"category": "material_handling_equipment"}, {"category": "column"}],
                     "confirmed_scene_equipment_types": {"categories": ["amr"]}}
        item = observation(); item["objects"] = [{"id": "a", "category": "forklift", "position": "left"}]
        result = {"image": "C:\\images\\frame.jpg", "image_sha256": "hash", "pipeline_success": True,
                  "semantic_success": True, "semantic_forward_view_assumed": True,
                  "structured_result": convert_events(item, True), "pipeline_latency_ms": 2000}
        document = {"model": "test", "predictions": [result]}
        annotations = {"schema_version": "test", "images": [reference]}
        report = compare_results(document, annotations)
        self.assertEqual(report["event_counts"]["path_blocked_suspected"]["conditional_excluded"], 1)
        self.assertEqual(report["event_counts"]["path_visibility_unavailable"]["unassessed"], 1)
        self.assertEqual([row["item"] for row in report["missing_required_categories"]], ["amr"])
        report = compare_results(document, annotations, True)
        self.assertEqual(report["event_counts"]["path_blocked_suspected"]["prediction_unknown"], 1)
        self.assertEqual(report["latency_seconds"]["mean"], 2)
        result["pipeline_success"] = False
        report = compare_results(document, annotations, True)
        self.assertEqual(report["event_counts"]["person_presence"]["prediction_failed"], 1)
        self.assertEqual(report["event_counts"]["person_presence"]["tn"], 0)


class StatusTests(unittest.TestCase):
    """짧은 상태가 정답·객체 정보를 임의로 보완하지 않는지 확인한다."""

    def observation(self):
        return {"people": "not_observed", "equipment": [], "visibility": "clear",
                "path": "unknown", "reason": ""}

    def test_short_cli_and_unbiased_prompt(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--prompt"); parser.add_argument("--max-new-tokens", type=int)
        add_semantic_arguments(parser)
        args = resolve_semantic_arguments(parser.parse_args(["--semantic", "--semantic-profile", "status"]), parser)
        self.assertEqual(args.max_new_tokens, 128)
        self.assertEqual(args.prompt, build_status_prompt())
        self.assertNotIn('"people":"present"', args.prompt)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            resolve_semantic_arguments(parser.parse_args(["--semantic-profile", "status"]), parser)

    def test_valid_status_wrappers(self):
        item = self.observation(); text = json.dumps(item)
        for wrapped in (text, "```json\n" + text + "\n```", "<think>\n</think>" + text):
            self.assertEqual(parse_status_response(wrapped), item)
        self.assertEqual(status_json_schema()["properties"]["path"]["enum"], ["unknown"])

    def test_invalid_status(self):
        changes = [
            {"extra": True}, {"people": []}, {"visibility": "good"}, {"equipment": "forklift"},
            {"equipment": ["rack"]}, {"equipment": ["forklift", "forklift"]},
            {"equipment": ["unknown", "amr"]}, {"path": "clear"}, {"visibility": "limited"},
            {"reason": "word " * 13}, {"reason": "x" * 121},
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(SemanticValidationError):
                parse_status_response(json.dumps(dict(self.observation(), **change)))
        text = json.dumps(self.observation())
        for response in ("", text + text, "explanation " + text,
                         text.replace('"reason":', '"people":"unknown","reason":'),
                         text.replace('"reason": ""', '"reason": NaN')):
            with self.subTest(response=response), self.assertRaises(SemanticValidationError):
                parse_status_response(response)

    def test_unknown_not_negative(self):
        item = dict(self.observation(), people="present", equipment=["unknown"])
        result = convert_status_events(item)
        self.assertEqual(result["event_assessments"]["person_equipment_coexistence"], "unknown")
        self.assertIsNone(result["objects"]); self.assertIsNone(result["relations"])
        self.assertNotIn("object_ids", result["ai_events"][0])
        item["people"] = "unknown"; item["equipment"] = []
        self.assertEqual(convert_status_events(item)["event_assessments"]["person_presence"], "unknown")
        self.assertEqual(convert_status_events(item)["event_assessments"]["person_equipment_coexistence"], "unknown")

    def test_five_event_conversion(self):
        item = dict(self.observation(), people="present", equipment=["forklift"],
                    visibility="limited", path="blocked_suspected", reason="Person and vehicle obscure forward space.")
        parsed = parse_status_response(json.dumps(item), True)
        result = convert_status_events(parsed, True)
        self.assertEqual(len(result["ai_events"]), 4)
        self.assertEqual(result["event_assessments"]["path_visibility_unavailable"], "not_observed")
        self.assertEqual(result["ai_events"][-1]["suggested_action"], "request_operator_review")
        item["path"] = "unavailable"
        result = convert_status_events(item, True)
        self.assertEqual(result["event_assessments"]["path_blocked_suspected"], "unknown")
        self.assertEqual(result["event_assessments"]["path_visibility_unavailable"], "present")

    def test_failure_not_empty_events(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.jpg"; path.write_bytes(b"test-only")
            raw = {"image": str(path), "response": json.dumps(self.observation()),
                   "success": True, "latency_ms": 1234.0}
            result = attach_semantic_result(copy.deepcopy(raw), profile="status")
            self.assertTrue(result["pipeline_success"])
            self.assertEqual(result["response"], raw["response"])
            self.assertEqual(result["structured_result"]["schema_version"], "semantic-status-dev-0.1")
            failed = dict(raw, finish_reason="length"); attach_semantic_result(failed, profile="status")
            self.assertEqual(failed["semantic_error_type"], "TRUNCATED_RESPONSE")
            self.assertIsNone(failed["structured_result"]["ai_events"])

    def test_status_review_does_not_invent_objects(self):
        item = dict(self.observation(), people="present", equipment=["forklift"])
        assessments = convert_status_events(item)["event_assessments"]
        reference = {"file": "images/frame.jpg", "image_sha256": "hash",
                     "proposed_events": {key: {"state": value} for key, value in assessments.items()},
                     "objects": [{"category": "person"}, {"category": "forklift"}, {"category": "rack"}]}
        result = {"image": "frame.jpg", "image_sha256": "hash", "pipeline_success": True,
                  "semantic_success": True, "semantic_profile": "status",
                  "structured_result": convert_status_events(item), "pipeline_latency_ms": 1000}
        report = compare_results({"model": "test", "semantic_profile": "status", "predictions": [result]},
                                 {"schema_version": "test", "images": [reference]})
        self.assertEqual(report["missing_required_categories"], [])
        omitted = [row["item"] for row in report["rows"] if row["outcome"] == "omitted_by_status_profile"]
        self.assertEqual(omitted, ["person", "rack"])
        self.assertEqual(report["event_counts"]["person_presence"]["tp"], 1)
        result["response"] = json.dumps(item)
        result["success"] = True; result["pipeline_success"] = False
        report = compare_results({"model": "test", "semantic_profile": "status", "predictions": [result]},
                                 {"schema_version": "test", "images": [reference]})
        self.assertEqual(report["event_counts"]["person_presence"]["prediction_failed"], 1)
        self.assertEqual(report["raw_state_diagnostics"]["counts"]["person_presence"]["matched"], 1)
        result["finish_reason"] = "length"
        report = compare_results({"model": "test", "predictions": [result]},
                                 {"schema_version": "test", "images": [reference]})
        self.assertEqual(report["raw_state_diagnostics"]["counts"]["person_presence"]["prediction_failed"], 1)


class MinimalTests(unittest.TestCase):
    """최소 출력에서 불확실·실패를 유지하고 생략한 종류와 근거를 채우지 않는지 확인한다."""

    def observation(self):
        return {"people": "not_observed", "equipment": "not_observed",
                "visibility": "clear", "path": "unknown"}

    def test_cli_schema_and_prompt(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--prompt"); parser.add_argument("--max-new-tokens", type=int)
        add_semantic_arguments(parser)
        args = resolve_semantic_arguments(parser.parse_args(["--semantic", "--semantic-profile", "minimal"]), parser)
        self.assertEqual(args.max_new_tokens, 128)
        self.assertEqual(args.prompt, build_minimal_prompt())
        self.assertEqual(minimal_json_schema()["properties"]["path"]["enum"], ["unknown"])
        self.assertEqual(semantic_schema_version("minimal"), "semantic-minimal-dev-0.1")
        self.assertNotIn('"people":"present"', args.prompt)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            resolve_semantic_arguments(parser.parse_args(["--semantic-profile", "minimal"]), parser)

    def test_strict_minimal_parse(self):
        item = self.observation()
        for wrapped in (json.dumps(item), "```json\n" + json.dumps(item) + "\n```"):
            self.assertEqual(parse_minimal_response(wrapped), item)
        for change in ({"reason": ""}, {"equipment": []}, {"people": False},
                       {"visibility": "good"}, {"path": "clear"}, {"equipment": "none"}):
            with self.subTest(change=change), self.assertRaises(SemanticValidationError):
                parse_minimal_response(json.dumps(dict(item, **change)))
        with self.assertRaises(SemanticValidationError):
            parse_minimal_response(json.dumps(item).replace('"equipment":', '"people":"present","equipment":'))

    def test_events_without_fabricated_evidence(self):
        item = dict(self.observation(), people="present", equipment="present", visibility="limited", path="unavailable")
        result = convert_minimal_events(parse_minimal_response(json.dumps(item), True), True)
        self.assertEqual(result["equipment"], "present")
        self.assertNotIn("reason", result)
        self.assertIsNone(result["objects"])
        self.assertEqual(result["analysis_status"], "partial")
        self.assertEqual(result["event_assessments"]["person_equipment_coexistence"], "present")
        self.assertEqual(result["event_assessments"]["path_blocked_suspected"], "unknown")
        self.assertTrue(all(event["evidence"] is None for event in result["ai_events"]))
        self.assertEqual(result["ai_events"][-1]["suggested_action"], "request_operator_review")
        item["people"] = "unknown"
        self.assertEqual(convert_minimal_events(item, True)["event_assessments"]["person_equipment_coexistence"], "unknown")

    def test_failure_is_not_normal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.jpg"; path.write_bytes(b"hash-test-only")
            raw = {"image": str(path), "response": json.dumps(self.observation()),
                   "success": True, "latency_ms": 1}
            passed = attach_semantic_result(copy.deepcopy(raw), profile="minimal")
            self.assertTrue(passed["pipeline_success"])
            self.assertEqual(passed["structured_result"]["schema_version"], "semantic-minimal-dev-0.1")
            for change in ({"success": False}, {"finish_reason": "length"}, {"response": "{}"}):
                result = attach_semantic_result(dict(raw, **change), profile="minimal")
                self.assertFalse(result["pipeline_success"])
                self.assertIsNone(result["structured_result"]["ai_events"])

    def test_review_omits_types_and_does_not_invent_negatives(self):
        item = dict(self.observation(), people="present", equipment="present")
        structured = convert_minimal_events(item)
        reference = {"file": "images/frame.jpg", "image_sha256": "hash",
                     "proposed_events": {key: {"state": value} for key, value in structured["event_assessments"].items()},
                     "objects": [{"category": "person"}, {"category": "forklift"}]}
        prediction = {"image": "frame.jpg", "image_sha256": "hash", "pipeline_success": True,
                      "semantic_success": True, "semantic_profile": "minimal", "success": True,
                      "response": json.dumps(item), "structured_result": structured, "pipeline_latency_ms": 1}
        report = compare_results({"model": "test", "predictions": [prediction]},
                                 {"schema_version": "test", "images": [reference]})
        self.assertEqual(report["missing_required_categories"], [])
        self.assertEqual(report["raw_state_diagnostics"]["counts"]["equipment_presence"]["matched"], 1)
        self.assertTrue(all(row["outcome"] == "omitted_by_minimal_profile"
                            for row in report["rows"] if row["kind"] == "object_category"))
        reference["objects"] = [{"category": "rack"}]
        report = compare_results({"model": "test", "predictions": [prediction]},
                                 {"schema_version": "test", "images": [reference]})
        self.assertEqual(report["raw_state_diagnostics"]["counts"]["equipment_presence"]["unassessed"], 1)

    def test_explicit_equipment_negative_is_scored(self):
        reference = {"file": "frame.jpg", "image_sha256": "hash", "objects": [],
                     "equipment_presence": {"state": "not_observed"}}
        for state, expected in (("not_observed", "matched"), ("present", "mismatched"),
                                ("unknown", "prediction_unknown")):
            item = dict(self.observation(), equipment=state)
            structured = convert_minimal_events(item)
            reference["proposed_events"] = {key: {"state": value}
                                            for key, value in structured["event_assessments"].items()}
            prediction = {"image": "frame.jpg", "image_sha256": "hash", "pipeline_success": True,
                          "semantic_success": True, "semantic_profile": "minimal", "success": True,
                          "response": json.dumps(item), "structured_result": structured, "pipeline_latency_ms": 1}
            report = compare_results({"model": "test", "predictions": [prediction]},
                                     {"schema_version": "test", "images": [reference]})
            counts = report["raw_state_diagnostics"]["counts"]["equipment_presence"]
            self.assertEqual(counts[expected], 1)
            self.assertEqual(counts["unassessed"], 0)

    def test_explicit_unknown_overrides_legacy_positive(self):
        explicit = {"state": "unknown", "evidence": "판정을 보류한 검토용 입력"}
        reference = {"objects": [{"category": "forklift"}], "equipment_presence": explicit}
        self.assertEqual(equipment_reference(reference), explicit)
        del reference["equipment_presence"]
        self.assertEqual(equipment_reference(reference)["state"], "present")
        reference["objects"] = []
        self.assertEqual(equipment_reference(reference)["assessment_status"], "not_assessed")

    def test_invalid_explicit_equipment_reference_is_rejected(self):
        for invalid in (None, [], {}, {"state": "absent"}, {"state": False}):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                equipment_reference({"objects": [], "equipment_presence": invalid})

    def test_representative_and_stress_scopes_do_not_mutate_results(self):
        item = self.observation()
        structured = convert_minimal_events(item)
        references, predictions = [], []
        for name, group, latency in (("main.jpg", "representative", 1000), ("blur.jpg", "stress", 9000)):
            references.append({"file": name, "image_sha256": "hash", "objects": [],
                               "evaluation_group": group,
                               "proposed_events": {key: {"state": value}
                                                   for key, value in structured["event_assessments"].items()}})
            predictions.append({"image": name, "image_sha256": "hash", "pipeline_success": True,
                                "semantic_success": True, "semantic_profile": "minimal", "success": True,
                                "response": json.dumps(item), "structured_result": structured,
                                "pipeline_latency_ms": latency})
        document = {"model": "test", "predictions": predictions}
        annotations = {"schema_version": "test", "images": references}
        original = copy.deepcopy(document)
        self.assertEqual(compare_results(document, annotations)["total_images"], 2)
        for scope, mean in (("representative", 1), ("stress", 9)):
            report = compare_results(document, annotations, evaluation_scope=scope)
            self.assertEqual(report["total_images"], 1)
            self.assertEqual(report["source_total_images"], 2)
            self.assertEqual(report["excluded_by_scope_count"], 1)
            self.assertEqual(report["latency_seconds"]["mean"], mean)
        self.assertEqual(document, original)
        with self.assertRaises(ValueError):
            compare_results(document, annotations, evaluation_scope="invalid")
        references[1]["evaluation_group"] = "representative"
        with self.assertRaises(ValueError):
            compare_results(document, annotations, evaluation_scope="stress")


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch가 있는 환경에서 실행합니다.")
class GGUFGrammarTests(unittest.TestCase):
    """Qwen3.5 호환 처리가 문법을 끄거나 다른 후보의 요청 방식을 바꾸지 않는지 확인한다."""

    def test_profile_grammar_constraints(self):
        from evaluation.run_gguf_benchmark import build_user_grammar
        for profile in ("minimal", "status", "full"):
            for forward in (False, True):
                grammar = build_user_grammar(profile, forward)
                self.assertTrue(grammar.startswith("root ::= observation ws"))
                self.assertNotIn("<think>", grammar)
                self.assertEqual('blocked_suspected' in grammar, forward)
                self.assertIn('not_observed', grammar)
        grammar = build_user_grammar("minimal")
        self.assertNotIn("jsonchar{", grammar)
        self.assertIn('jsonchar{0,120}', build_user_grammar("status"))
        self.assertIn('jsonchar{1,160}', build_user_grammar("full"))
        self.assertIn('{0,5}', build_user_grammar("full"))

    def test_visibility_ablation_cli_and_grammar(self):
        from evaluation.run_gguf_benchmark import parse_args, build_user_grammar
        base = ["gguf", "--model", "qwen3vl2b", "--image", "frame.jpg", "--semantic",
                "--semantic-profile", "minimal", "--semantic-grammar", "--forward-view", "--minified-json"]
        with patch.object(sys, "argv", base + ["--omit-visibility"]):
            args = parse_args()
        self.assertEqual(args.prompt, build_minimal_prompt(True, True))
        self.assertNotIn("visibility", args.user_grammar)
        self.assertIn("blocked_suspected", args.user_grammar)
        self.assertTrue(args.omit_visibility)
        for profile, encoding in (("status", "json"), ("minimal", "codes"), ("minimal", "values")):
            with self.assertRaises(ValueError):
                build_user_grammar(profile, True, encoding, False, True)
        for extra in (["--semantic-profile", "status"], ["--minimal-encoding", "values"]):
            with patch.object(sys, "argv", base + ["--omit-visibility"] + extra), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args()

    def test_compact_options_and_grammar(self):
        from evaluation.run_gguf_benchmark import parse_args, build_user_grammar
        base = ["gguf", "--model", "qwen3vl2b", "--image", "frame.jpg", "--semantic",
                "--semantic-profile", "minimal", "--semantic-grammar"]
        with patch.object(sys, "argv", base):
            args = parse_args()
            self.assertEqual(args.minimal_encoding, "json")
            self.assertEqual(args.repeats, 1)
        with patch.object(sys, "argv", base + ["--minimal-encoding", "codes", "--forward-view", "--repeats", "5"]):
            args = parse_args()
            self.assertEqual(args.grammar_transport, "user_gbnf")
            self.assertEqual(args.user_grammar, 'root ::= [NPU] [NPU] [CLU] [CBXU]\n')
            self.assertEqual(args.prompt, build_compact_prompt(True))
        self.assertIn('"U"', build_user_grammar("minimal", False, "codes"))
        with patch.object(sys, "argv", base + ["--minimal-encoding", "values", "--forward-view"]):
            args = parse_args()
            self.assertEqual(args.prompt, build_values_prompt(True))
            self.assertEqual(args.grammar_transport, "user_gbnf")
            self.assertIn('root ::= people " " equipment " " visibility " " path', args.user_grammar)
            self.assertIn('"blocked_suspected"', args.user_grammar)
        for extra in (["--short-prompt"], ["--repeats", "0"],
                      ["--minimal-encoding", "codes", "--grammar-transport", "response-format"],
                      ["--minimal-encoding", "codes", "--short-prompt", "--prompt", "custom"]):
            with patch.object(sys, "argv", base + extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args()

    def test_minified_json_preserves_prompt_and_schema(self):
        from evaluation.run_gguf_benchmark import parse_args, build_user_grammar
        base = ["gguf", "--model", "qwen3vl2b", "--image", "frame.jpg", "--semantic",
                "--semantic-profile", "minimal", "--semantic-grammar", "--forward-view"]
        with patch.object(sys, "argv", base):
            original = parse_args()
        with patch.object(sys, "argv", base + ["--minified-json"]):
            compact = parse_args()
        self.assertEqual(compact.prompt, original.prompt)
        self.assertEqual(compact.minimal_encoding, "json")
        self.assertEqual(compact.grammar_transport, "user_gbnf")
        self.assertTrue(compact.user_grammar.startswith('root ::= observation ws\nws ::= ""\n'))
        self.assertEqual(compact.user_grammar.splitlines()[2:], build_user_grammar("minimal", True).splitlines()[2:])
        for extra in (["--minified-json", "--minimal-encoding", "codes"],
                      ["--minified-json", "--grammar-transport", "response-format"]):
            with patch.object(sys, "argv", base + extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args()

    def test_repeats_keep_one_server_and_separate_warmup(self):
        from evaluation import run_gguf_benchmark as benchmark
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = [root / "one.jpg", root / "two.jpg"]
            for image in images:
                image.write_bytes(b"source-only")
            argv = ["gguf", "--model", "qwen3vl2b", "--dataset", str(root),
                    "--output-root", str(root / "results"), "--repeats", "2", "--warmup"]
            def infer(args, spec, image, load):
                return {"image": str(image), "model": args.model, "success": True, "response": "test",
                        "latency_ms": 5, "generated_tokens": 1, "finish_reason": "stop"}
            with patch.object(sys, "argv", argv), patch.object(benchmark, "find_images", return_value=images), \
                    patch.object(benchmark, "prepare_weights", return_value=[str(p) for p in images]), \
                    patch.object(benchmark, "start_server", return_value=(object(), 10)) as start, \
                    patch.object(benchmark, "stop_server") as stop, \
                    patch.object(benchmark, "infer_image", side_effect=infer) as prediction:
                benchmark.main()
            self.assertEqual(start.call_count, 1)
            self.assertEqual(stop.call_count, 1)
            self.assertEqual(prediction.call_count, 5)
            document = json.loads((root / "results/qwen3vl2b/predictions.json").read_text())
            self.assertEqual([p["repeat_index"] for p in document["predictions"]], [1, 1, 2, 2])
            self.assertEqual(document["total_images"], 4)
            self.assertEqual(document["unique_images"], 2)
            self.assertTrue(document["warmup_result"])

    def test_transport_options(self):
        from evaluation.run_gguf_benchmark import parse_args
        base = ["gguf", "--image", "test.jpg", "--semantic", "--semantic-profile", "minimal"]
        for model, mode, expected in (("qwen35_08b", "auto", "user_gbnf"),
                                      ("qwen3vl2b", "auto", "response_format"),
                                      ("qwen35_08b", "response-format", "response_format"),
                                      ("lfm25_450m", "user-gbnf", "user_gbnf")):
            with patch.object(sys, "argv", base + ["--model", model, "--semantic-grammar",
                                                   "--grammar-transport", mode]):
                args = parse_args()
            self.assertEqual(args.grammar_transport, expected)
            self.assertEqual(args.user_grammar is not None, expected == "user_gbnf")
        with patch.object(sys, "argv", base + ["--model", "qwen35_08b"]):
            self.assertEqual(parse_args().grammar_transport, "none")
        with patch.object(sys, "argv", base + ["--model", "qwen35_08b", "--grammar-transport", "user-gbnf"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args()

    def test_request_routing(self):
        from evaluation import run_gguf_benchmark as benchmark
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.png"
            Image.new("RGB", (32, 32)).save(str(path))
            reply = {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}
            for mode in ("auto", "response-format"):
                with patch.object(sys, "argv", ["gguf", "--model", "qwen35_08b", "--image", str(path),
                                                "--semantic", "--semantic-profile", "minimal", "--semantic-grammar",
                                                "--grammar-transport", mode]):
                    args = benchmark.parse_args()
                with patch.object(benchmark, "request_json", return_value=reply) as request:
                    benchmark.infer_image(args, benchmark.GGUF_MODELS[args.model], path, 0)
                payload = request.call_args.args[1]
                self.assertEqual("grammar" in payload, mode == "auto")
                self.assertEqual("response_format" in payload, mode != "auto")
                self.assertNotIn("grammar_type", payload)

    def test_f16_selection(self):
        from evaluation.run_gguf_benchmark import parse_args, GGUF_MODELS
        self.assertEqual(set(GGUF_MODELS), {"qwen", "smolvlm500m", "qwen3vl2b", "qwen35_08b",
                                           "lfm25_450m", "cosmos2_2b", "smolvlm2_500m", "internvl35_1b"})
        for model in GGUF_MODELS:
            with patch.object(sys, "argv", ["gguf", "--model", model, "--download-only", "--weight-format", "f16"]):
                self.assertEqual(parse_args().selected_weight_format, "F16")
        with patch.object(sys, "argv", ["gguf", "--model", "qwen35_08b", "--download-only"]):
            self.assertEqual(parse_args().selected_weight_format, "BF16 + F16 projector")

    def test_new_candidate_q8_keeps_fixed_f16_projector(self):
        from evaluation.run_gguf_benchmark import select_weight_spec, GGUF_MODELS
        for name in ("smolvlm2_500m", "internvl35_1b"):
            original = GGUF_MODELS[name]
            quantized = select_weight_spec(name, "q8_0")
            self.assertTrue(quantized["model_file"].endswith("-Q8_0.gguf"))
            self.assertEqual(quantized["mmproj_file"], original["mmproj_file"])
            self.assertEqual(quantized["revision"], original["revision"])
            self.assertEqual(quantized["weight_format"], "Q8_0")
            with self.assertRaises(ValueError):
                select_weight_spec(name, "q4_k_m")

    def test_conversion_preserves_source(self):
        from evaluation import run_gguf_benchmark as benchmark
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, projector, quantizer = root / "source.gguf", root / "projector.gguf", root / "quantizer"
            source.write_bytes(b"bf16-test-only"); projector.write_bytes(b"f16-test-only"); quantizer.touch()
            spec = benchmark.GGUF_MODELS["qwen35_08b"]
            def download(*args, **kwargs):
                return str(source if kwargs["filename"] == spec["model_file"] else projector)
            def convert(command, **kwargs):
                Path(command[2]).write_bytes(b"converted-test-only")
                self.assertEqual(command[3:], ["F16", "4"])
                return SimpleNamespace(returncode=0, stdout="test")
            with patch.object(benchmark, "hf_hub_download", side_effect=download), \
                    patch.object(benchmark.subprocess, "run", side_effect=convert) as conversion:
                paths = benchmark.prepare_weights(spec, root, "f16", quantizer)
                self.assertEqual(benchmark.prepare_weights(spec, root, "f16", quantizer), paths)
                self.assertEqual(conversion.call_count, 1)
                self.assertEqual(source.read_bytes(), b"bf16-test-only")
                Path(paths[0]).write_bytes(b"changed-test-only")
                with self.assertRaises(RuntimeError):
                    benchmark.prepare_weights(spec, root, "f16", quantizer)

    def test_transmitted_hash(self):
        from evaluation.run_gguf_benchmark import encode_image, file_sha256
        from PIL import Image
        import base64
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.png"
            Image.new("RGB", (1600, 900)).save(str(path))
            original = path.read_bytes()
            encoded, _, details = encode_image(path, 512)
            self.assertEqual(details["effective_size"], [512, 288])
            self.assertEqual(details["transmitted_sha256"], hashlib.sha256(base64.b64decode(encoded)).hexdigest())
            self.assertEqual(details["source_sha256"], file_sha256(path))
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(encode_image(path, 512)[2], details)

    def test_common_conditions_fail_closed(self):
        from evaluation.run_comparison import verify_conditions
        from evaluation.run_gguf_benchmark import file_sha256
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "user_grammar.gbnf").write_text("test", encoding="utf-8")
            command = ["server", "--gpu-layers", "all", "--flash-attn", "off", "--ctx-size", "4096",
                       "--parallel", "1", "--threads", "4", "--image-min-tokens", "256", "--image-max-tokens", "768"]
            (root / "server_command.json").write_text(json.dumps(command), encoding="utf-8")
            (root / "server_environment.json").write_text(json.dumps({"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}), encoding="utf-8")
            document = {"dtype": "F16", "runtime": "llama.cpp CUDA", "grammar_transport": "user_gbnf",
                        "grammar_transport_requested": "user-gbnf", "semantic_grammar": True, "warmup_enabled": True,
                        "grammar_sha256": file_sha256(root / "user_grammar.gbnf"), "runtime_commit": "test",
                        "server_binary_sha256": "test", "prompt": "same", "image_max_edge": 512, "context_size": 4096,
                        "image_min_tokens": 256, "image_max_tokens": 768, "threads": 4, "temperature": 0, "seed": 1,
                        "cache_prompt": False, "reasoning_format": "none", "semantic_profile": "minimal",
                        "cublas_compute_type": "f32",
                        "forward_view_assumed": True, "generation": {"max_new_tokens": 128},
                        "predictions": [{"image": "same.jpg", "image_sha256": "test", "inference_success": True,
                                         "image_preprocessing": {"transmitted_sha256": "test", "effective_size": [512, 288]}}]}
            self.assertIsNotNone(verify_conditions([(root, document), (root, copy.deepcopy(document))]))
            for change in ({"seed": 2}, {"grammar_transport": "response_format"}, {"dtype": "BF16"}):
                with self.assertRaises(ValueError):
                    verify_conditions([(root, document), (root, dict(document, **change))])
            changed = copy.deepcopy(document)
            changed["predictions"][0]["image_preprocessing"]["transmitted_sha256"] = "changed"
            with self.assertRaises(ValueError):
                verify_conditions([(root, document), (root, changed)])

    def test_server_cublas_environment(self):
        from evaluation import run_gguf_benchmark as benchmark
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server = root / "server"
            server.touch()
            with patch.object(sys, "argv", ["gguf", "--model", "smolvlm500m", "--image", "test.jpg",
                                            "--server", str(server), "--cublas-compute-type", "f32"]):
                args = benchmark.parse_args()
            with patch.object(benchmark.socket, "socket"), patch.object(benchmark.subprocess, "Popen") as launch, \
                    patch.object(benchmark, "request_json", return_value={"status": "ok"}):
                launch.return_value.poll.return_value = None
                benchmark.start_server(args, ["model", "projector"], root)
            self.assertEqual(launch.call_args.kwargs["env"]["GGML_CUDA_CUBLAS_COMPUTE_TYPE"], "f32")
            self.assertEqual(json.loads((root / "server_environment.json").read_text()),
                             {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"})

    def test_official_quantized_weights_keep_f16_projector(self):
        from evaluation.run_gguf_benchmark import parse_args, select_weight_spec, GGUF_MODELS, prepare_weights
        original = dict(GGUF_MODELS["qwen3vl2b"])
        for weight in ("q8_0", "q4_k_m"):
            spec = select_weight_spec("qwen3vl2b", weight)
            self.assertEqual(spec["mmproj_file"], original["mmproj_file"])
            self.assertEqual(spec["revision"], original["revision"])
            self.assertEqual(spec["model_file"], "Qwen3VL-2B-Instruct-%s.gguf" % weight.upper())
            with patch("evaluation.run_gguf_benchmark.hf_hub_download", side_effect=["model", "projector"]) as download:
                self.assertEqual(prepare_weights(spec, Path("cache"), weight), ["model", "projector"])
            self.assertEqual([c.kwargs["filename"] for c in download.call_args_list],
                             [spec["model_file"], original["mmproj_file"]])
            with patch.object(sys, "argv", ["gguf", "--model", "qwen3vl2b", "--image", "test.jpg",
                                           "--weight-format", weight, "--flash-attention", "on"]):
                args = parse_args()
            self.assertEqual(args.selected_weight_format, weight.upper())
            self.assertEqual(args.flash_attention, "on")
        self.assertEqual(GGUF_MODELS["qwen3vl2b"], original)
        with patch.object(sys, "argv", ["gguf", "--model", "smolvlm500m", "--image", "test.jpg",
                                       "--weight-format", "q4_k_m"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args()

    def test_flash_attention_server_option(self):
        from evaluation import run_gguf_benchmark as benchmark
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server = root / "server"
            server.touch()
            for mode in ("off", "on", "auto"):
                with patch.object(sys, "argv", ["gguf", "--model", "qwen3vl2b", "--image", "test.jpg",
                                               "--server", str(server), "--flash-attention", mode]):
                    args = benchmark.parse_args()
                with patch.object(benchmark.socket, "socket"), patch.object(benchmark.subprocess, "Popen") as launch, \
                        patch.object(benchmark, "request_json", return_value={"status": "ok"}):
                    launch.return_value.poll.return_value = None
                    benchmark.start_server(args, ["model", "projector"], root)
                command = launch.call_args.args[0]
                self.assertEqual(command[command.index("--flash-attn") + 1], mode)

    def test_flash_cpu_fallback_is_rejected(self):
        from evaluation import run_gguf_benchmark as benchmark
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "server.log").write_text("warmup: flash attention is not supported by the current backend; falling back to CPU\n")
            from argparse import Namespace
            with self.assertRaises(benchmark.FlashAttentionUnsupportedError):
                benchmark.check_attention_backend(Namespace(flash_attention="on"), root)
            with self.assertRaises(benchmark.FlashAttentionUnsupportedError):
                benchmark.check_attention_backend(Namespace(flash_attention="auto"), root)
            benchmark.check_attention_backend(Namespace(flash_attention="off"), root)
            (root / "server.log").write_text("flash attention not supported by CUDA; flash attention is disabled\n")
            benchmark.check_attention_backend(Namespace(flash_attention="auto"), root)
            (root / "server.log").write_text("flash_attn = enabled\n")
            benchmark.check_attention_backend(Namespace(flash_attention="on"), root)

    def test_flash_cpu_fallback_skips_remaining_inputs(self):
        from evaluation import run_gguf_benchmark as benchmark
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = [root / "one.jpg", root / "two.jpg"]
            for image in images:
                image.write_bytes(b"source-only")
            output = root / "results"
            def start(args, weights, folder):
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "server.log").write_text("warmup: flash attention is not supported by the current backend; falling back to CPU\n")
                return object(), 10
            def infer(args, spec, image, load):
                return {"image": str(image), "model": args.model, "success": True,
                        "response": "CPU diagnostic raw", "latency_ms": 5, "generated_tokens": 1}
            argv = ["gguf", "--model", "qwen3vl2b", "--dataset", str(root),
                    "--output-root", str(output), "--flash-attention", "on", "--warmup", "--repeats", "2"]
            with patch.object(sys, "argv", argv), patch.object(benchmark, "find_images", return_value=images), \
                    patch.object(benchmark, "prepare_weights", return_value=[str(p) for p in images]), \
                    patch.object(benchmark, "start_server", side_effect=start), \
                    patch.object(benchmark, "stop_server"), patch.object(benchmark, "infer_image", side_effect=infer) as prediction, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                benchmark.main()
            self.assertEqual(prediction.call_count, 1)
            document = json.loads((output / "qwen3vl2b/predictions.json").read_text())
            self.assertFalse(document["runtime_condition_success"])
            self.assertEqual(document["warmup_result"]["response"], "CPU diagnostic raw")
            self.assertFalse(document["warmup_result"]["success"])
            self.assertEqual(len(document["predictions"]), 4)
            self.assertTrue(all(p["inference_not_run"] for p in document["predictions"]))


class PaperExperimentSettingsTests(unittest.TestCase):
    """논문 정렬에서도 상태 정의·시각 인코더·기존 출력 실험을 유지한다."""

    def test_paper_conditions_keep_json_and_change_only_declared_options(self):
        from evaluation.run_speed_experiment import condition_settings, PAPER_CONDITIONS
        for condition, weight, attention in zip(PAPER_CONDITIONS,
                ("f16", "f16", "q8_0", "q4_k_m", "q4_k_m"), ("off", "on", "off", "off", "on")):
            settings = condition_settings(condition)
            self.assertEqual(settings, {"weight_format": weight, "flash_attention": attention,
                "minified_json": True, "encoding": "json", "short_prompt": False})
        with self.assertRaises(ValueError):
            condition_settings("unverified_awq")

    def test_paper_defaults_use_supported_auto_without_forcing_vision_fallback(self):
        from evaluation.run_speed_experiment import condition_settings, PAPER_DEFAULTS
        for name, weight in (("json_minified_f16_flash_auto", "f16"), ("json_minified_q8_flash_auto", "q8_0")):
            self.assertEqual(condition_settings(name), {"weight_format": weight, "flash_attention": "auto",
                "minified_json": True, "encoding": "json", "short_prompt": False})
            self.assertIn(name, PAPER_DEFAULTS)
        self.assertNotIn("json_minified_f16_flash", PAPER_DEFAULTS)
        self.assertNotIn("json_minified_q4_flash", PAPER_DEFAULTS)

    def test_q8_explicit_flash_condition(self):
        from evaluation.run_speed_experiment import condition_settings
        self.assertEqual(condition_settings("json_minified_q8_flash"), {"weight_format": "q8_0",
            "flash_attention": "on", "minified_json": True, "encoding": "json", "short_prompt": False})

    def test_values_quantization_keeps_word_encoding_and_prompt_definitions(self):
        from evaluation.run_speed_experiment import condition_settings, VALUES_CONDITIONS, CONDITIONS
        expected = (("f16", "off"), ("f16", "on"), ("q8_0", "off"),
                    ("q8_0", "on"), ("q4_k_m", "off"), ("q4_k_m", "on"))
        self.assertEqual(len(VALUES_CONDITIONS), len(expected))
        self.assertEqual(len(CONDITIONS), len(set(CONDITIONS)))
        for condition, (weight, attention) in zip(VALUES_CONDITIONS, expected):
            with self.subTest(condition=condition):
                self.assertIn(condition, CONDITIONS)
                self.assertEqual(condition_settings(condition), {"weight_format": weight,
                    "flash_attention": attention, "minified_json": False,
                    "encoding": "values", "short_prompt": False})

    def test_values_additions_preserve_existing_defaults(self):
        from evaluation.run_speed_experiment import OUTPUT_CONDITIONS, PAPER_DEFAULTS, VALUES_CONDITIONS
        self.assertEqual(OUTPUT_CONDITIONS[:3], ("json_auto", "codes_auto", "codes_short_auto"))
        self.assertTrue(set(PAPER_DEFAULTS).isdisjoint(VALUES_CONDITIONS))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch가 있는 환경에서 실행합니다.")
class BenchmarkOptionsTests(unittest.TestCase):
    """새 비교 옵션이 모델 재로딩·워밍업 혼입·원본 변경을 만들지 않는지 확인한다."""

    def test_warmup_and_defaults(self):
        from evaluation import run_benchmark as benchmark
        for warmup in (False, True):
            with self.subTest(warmup=warmup), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                paths = [root / "one.jpg", root / "two.jpg"]
                for path in paths:
                    path.write_bytes(b"hash-test-only")
                output = root / "results"
                argv = ["benchmark", "--model", "qwen", "--dataset", str(root),
                        "--output-root", str(output), "--image-max-edge", "512"]
                if warmup:
                    argv.append("--warmup")

                def fake_inference(*args):
                    return {"image": str(args[4]), "response": "test", "success": True,
                            "latency_ms": 5, "generated_tokens": 1}

                with patch.object(sys, "argv", argv), patch.object(benchmark, "find_images", return_value=paths), \
                        patch.object(benchmark, "load_model", return_value=(object(), object(), "test-model", 10)) as load, \
                        patch.object(benchmark, "run_inference", side_effect=fake_inference) as infer:
                    benchmark.main()
                self.assertEqual(load.call_count, 1)
                self.assertEqual(infer.call_count, 3 if warmup else 2)
                self.assertTrue(all(call.args[-1] == 512 for call in infer.call_args_list))
                result = json.loads((output / "qwen/predictions.json").read_text())
                self.assertEqual(result["total_images"], 2)
                self.assertEqual([Path(item["image"]).name for item in result["predictions"]], ["one.jpg", "two.jpg"])
                self.assertEqual(result["warmup_enabled"], warmup)
                self.assertEqual(result["warmup_result"] is not None, warmup)
                self.assertFalse(result["semantic_grammar"])

    def test_resize_preserves_source_and_default(self):
        import torch
        from types import SimpleNamespace
        from PIL import Image
        from src.inference import run_inference

        class Processor:
            def apply_chat_template(self, *args, **kwargs):
                return "test"

            def __call__(self, **kwargs):
                self.size = kwargs["images"][0].size
                return {"input_ids": torch.tensor([[1, 2]])}

            def batch_decode(self, *args, **kwargs):
                return ["test"]

        class Model:
            generation_config = SimpleNamespace(eos_token_id=3)

            def generate(self, **kwargs):
                return torch.tensor([[1, 2, 3]])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "original.png"
            Image.new("RGB", (1600, 900)).save(str(path))
            original = path.read_bytes()
            for edge, expected in ((0, (1600, 900)), (512, (512, 288))):
                processor = Processor()
                result = run_inference("test", "test", processor, Model(), path, "test", 128, 0, "cpu", edge)
                self.assertEqual(processor.size, expected)
                self.assertEqual(result["image_preprocessing"]["effective_size"], list(expected))
                self.assertEqual(path.read_bytes(), original)
                self.assertEqual(result["finish_reason"], "stop")
                self.assertEqual(result["prompt_tokens"], 2)


class PromptExperimentTests(unittest.TestCase):
    """Prompt 후보가 출력·경로 의미와 개발/검증 선택 경계를 바꾸지 않는지 확인한다."""

    def test_candidates_keep_fixed_header_and_path(self):
        from evaluation.run_prompt_experiment import load_candidates, ROOT
        candidates = load_candidates(ROOT / "results/prompt_optimization_20261008/candidates.json")
        original = build_minimal_prompt(True)
        heading = original.split("\n", 1)[0]
        path = original[original.index("For this development test only,"):]
        self.assertEqual(candidates[0]["prompt"], original)
        self.assertEqual(len(candidates), 4)
        for candidate in candidates:
            self.assertTrue(candidate["prompt"].startswith(heading + "\n"))
            self.assertTrue(candidate["prompt"].endswith(path))

    def test_candidates_reject_duplicates_and_path_edits(self):
        from evaluation.run_prompt_experiment import load_candidates
        definition = "people: present\nequipment: unknown\nvisibility: clear"
        for entries in ([{"id": "baseline", "definition": definition}],
                        [{"id": "../outside", "definition": definition}],
                        [{"id": "edited", "definition": definition + " path: clear"}]):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "candidates.json"
                path.write_text(json.dumps({"generator": "unit_test", "candidates": entries}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_candidates(path)

    @staticmethod
    def example_result(name="baseline"):
        from evaluation.run_prompt_experiment import FIELDS
        counts = {"matched": 5, "mismatched": 1, "prediction_unknown": 0,
                  "unknown_reference_definite_predictions": 1}
        return {"id": name, "all_success": True, "counts_by_field": {f: dict(counts) for f in FIELDS},
                "conditional_path": {"path_blocked_suspected": {"matched": 1, "mismatched": 0}},
                "state_counts": {"matched": 15, "mismatched": 3, "prediction_unknown": 0},
                "latency_ms": {"mean": 3000}}

    def test_gate_rejects_hidden_regression(self):
        from evaluation.run_prompt_experiment import passes_gate
        baseline = self.example_result()
        for field, key in (("equipment_presence", "mismatched"),
                           ("person_presence", "unknown_reference_definite_predictions"),
                           ("visibility_degraded", "prediction_unknown")):
            candidate = self.example_result("candidate")
            candidate["counts_by_field"][field][key] += 1
            self.assertFalse(passes_gate(candidate, baseline))
        candidate = self.example_result("candidate")
        candidate["conditional_path"]["path_blocked_suspected"]["matched"] = 0
        self.assertFalse(passes_gate(candidate, baseline))

    def test_selection_prefers_non_regressing_candidate(self):
        from evaluation.run_prompt_experiment import select_candidate
        baseline = self.example_result()
        unsafe = self.example_result("unsafe")
        unsafe["state_counts"]["matched"] = 17
        unsafe["counts_by_field"]["person_presence"]["unknown_reference_definite_predictions"] = 2
        safe = self.example_result("safe")
        self.assertEqual(select_candidate([baseline, unsafe, safe])["candidate_for_validation"], "safe")
        rejected = select_candidate([baseline, unsafe])
        self.assertFalse(rejected["development_gate_passed"])
        self.assertFalse(rejected["default_prompt_changed"])


class EdgeLLMOutputTests(unittest.TestCase):
    """GPU 없이 출력 표현 변경과 기존 JSON 기본값 보존을 확인한다."""

    def test_scene_path_changes_only_path_definition(self):
        from scripts.test_edgellm import output_settings
        for encoding in ("json", "values", "keyed", "keyed_codes"):
            old, _ = output_settings(False, encoding, encoding == "json", encoding == "json")
            new, _ = output_settings(False, encoding, encoding == "json", encoding == "json", "visible_scene")
            self.assertEqual(old.split("No driving view or path region", 1)[0],
                             new.split("path: assess whether", 1)[0])
            self.assertNotIn("path must be unknown", new)
            self.assertIn("presence alone does not imply blockage", new)
            self.assertIn("not physical traversability, safety or a motion command", new)
        with self.assertRaises(ValueError):
            output_settings(path_assessment="invalid")

    def test_scene_path_all_states_are_allowed_without_answer_injection(self):
        from scripts.test_edgellm import output_settings
        from src.semantic import parse_keyed_response, parse_keyed_codes_response
        from itertools import product
        import re
        options = ("json", "values", "keyed", "keyed_codes")
        for encoding in options:
            _, guide = output_settings(False, encoding, encoding == "json", encoding == "json", "visible_scene")
            for values in product(*(tuple(codes.values()) for codes in COMPACT_STATE_CODES.values())):
                state = dict(zip(COMPACT_STATE_CODES, values))
                if encoding == "json":
                    raw = json.dumps(state, separators=(",", ":"))
                    parsed = parse_minimal_response(raw, True)
                elif encoding == "values":
                    raw = " ".join(values)
                    parsed = parse_values_response(raw, True)
                elif encoding == "keyed":
                    raw = ";".join(k + "=" + v for k, v in zip("pevr", values))
                    parsed = parse_keyed_response(raw, True)
                else:
                    codes = [next(k for k, v in COMPACT_STATE_CODES[f].items() if v == state[f]) for f in state]
                    raw = ";".join(k + "=" + v for k, v in zip("pevr", codes))
                    parsed = parse_keyed_codes_response(raw, True)
                self.assertIsNotNone(re.fullmatch(guide[1], raw), (encoding, raw))
                self.assertEqual(parsed, state)

    def test_scene_experiment_keeps_old_benchmark_reproducible(self):
        from evaluation.run_edgellm_experiment import command_for
        old = command_for("fp16", "json", Path("results/unit_test"))
        new = command_for("fp16", "json", Path("results/unit_test"), "visible_scene")
        self.assertEqual(old[-2:], ["--constrain-json", "--minified-json"])
        self.assertEqual(old[old.index("--path-assessment") + 1], "legacy")
        self.assertEqual(new[new.index("--path-assessment") + 1], "visible_scene")
        self.assertEqual([v for v in old if v != "legacy"], [v for v in new if v != "visible_scene"])

    def test_output_formats_keep_definitions_and_states(self):
        from scripts.test_edgellm import output_settings
        baseline, json_guide = output_settings(False, "json", True, True)
        values, values_guide = output_settings(False, "values")
        self.assertEqual(baseline, build_minimal_prompt(False) + "\nUse minified JSON without spaces.")
        self.assertEqual(baseline.split("\n", 1)[1].removesuffix("\nUse minified JSON without spaces."),
                         values.split("\n", 1)[1])
        import re
        raw = "present not_observed clear unknown"
        self.assertIsNotNone(re.fullmatch(values_guide[1], raw))
        self.assertIsNone(re.fullmatch(values_guide[1], "present not_observed clear clear"))
        self.assertIsNotNone(re.fullmatch(json_guide[1],
            '{"people":"present","equipment":"not_observed","visibility":"clear","path":"unknown"}'))
        self.assertEqual(parse_values_response(raw), parse_minimal_response(
            '{"people":"present","equipment":"not_observed","visibility":"clear","path":"unknown"}'))

    def test_stage_wrapper_preserves_return_and_failure(self):
        from scripts.test_edgellm import attach_stage_timers

        class Dummy:
            def _make_generation_request(self, value):
                return value

            def _handle_request(self, value):
                raise RuntimeError(value)

        model = Dummy()
        timings = attach_stage_timers(model)
        self.assertEqual(model._make_generation_request(3), 3)
        with self.assertRaisesRegex(RuntimeError, "실패"):
            model._handle_request("실패")
        self.assertGreaterEqual(timings["request_prepare_ms"], 0)
        self.assertGreaterEqual(timings["native_request_ms"], 0)

    def test_keyed_output_keeps_definitions_and_semantics(self):
        from src.semantic import parse_keyed_response
        from scripts.test_edgellm import output_settings
        import re
        prompt, guide = output_settings(False, "keyed")
        self.assertEqual(prompt.split("\n", 1)[1], build_minimal_prompt(False).split("\n", 1)[1])
        response = "p=present;e=not_observed;v=clear;r=unknown"
        self.assertIsNotNone(re.fullmatch(guide[1], response))
        expected = {"people": "present", "equipment": "not_observed", "visibility": "clear", "path": "unknown"}
        self.assertEqual(parse_keyed_response(response), expected)
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "sample.jpg"
            image.write_bytes(b"test")
            common = {"image": str(image), "success": True, "finish_reason": "stop", "latency_ms": 1}
            keyed = attach_semantic_result(dict(common, response=response, response_encoding="keyed"), profile="minimal")
            original = attach_semantic_result(dict(common, response=json.dumps(expected)), profile="minimal")
            self.assertTrue(keyed["pipeline_success"])
            self.assertEqual(keyed["structured_result"], original["structured_result"])

    def test_keyed_parser_rejects_ambiguous_or_extra_fields(self):
        from src.semantic import parse_keyed_response
        for response in ("e=present;p=present;v=clear;r=unknown", "p=present;e=present;v=clear;p=unknown",
                         "p=present;e=present;v=clear;r=unknown;", "p=present; e=present;v=clear;r=unknown",
                         "p=P;e=P;v=C;r=U", "p=present;e=present;v=clear;r=clear", None):
            with self.subTest(response=response), self.assertRaises(SemanticValidationError):
                parse_keyed_response(response)
        self.assertEqual(parse_keyed_response("p=present;e=present;v=clear;r=blocked_suspected", True)["path"],
                         "blocked_suspected")

    def test_keyed_diagnostic_uses_same_grading(self):
        from evaluation.evaluate_results import diagnose_raw_states
        reference = json.loads((Path(__file__).resolve().parents[1] / "data/representative_annotations.json")
                               .read_text(encoding="utf-8"))["images"][0]
        expected = {"people": "present", "equipment": "present", "visibility": "clear", "path": "unknown"}
        common = {"image": reference["file"], "image_sha256": reference["image_sha256"], "success": True,
                  "finish_reason": "stop", "semantic_profile": "minimal", "semantic_forward_view_assumed": False}
        references = {Path(reference["file"]).name: reference}
        original = diagnose_raw_states([dict(common, response=json.dumps(expected))], references)
        keyed = diagnose_raw_states([dict(common, response="p=present;e=present;v=clear;r=unknown",
                                          response_encoding="keyed")], references)
        self.assertEqual(original, keyed)

    def test_keyed_codes_keep_definitions_and_allowed_states(self):
        from src.semantic import parse_keyed_codes_response, COMPACT_STATE_CODES, MINIMAL_FIELD_KEYS
        from scripts.test_edgellm import output_settings
        import itertools
        import re
        for forward in (False, True):
            prompt, guide = output_settings(forward, "keyed_codes")
            self.assertEqual(prompt.split("\n", 1)[1], build_minimal_prompt(forward).split("\n", 1)[1])
            schema = minimal_json_schema(forward)
            options = [[(code, state) for code, state in COMPACT_STATE_CODES[field].items()
                        if state in schema["properties"][field]["enum"]]
                       for field in MINIMAL_FIELD_KEYS.values()]
            for combination in itertools.product(*options):
                response = ";".join(short + "=" + item[0] for short, item in zip(MINIMAL_FIELD_KEYS, combination))
                self.assertIsNotNone(re.fullmatch(guide[1], response))
                self.assertEqual(parse_keyed_codes_response(response, forward),
                                 dict(zip(MINIMAL_FIELD_KEYS.values(), [item[1] for item in combination])))

    def test_keyed_codes_reject_wrong_codes_and_preserve_unknown(self):
        from src.semantic import parse_keyed_codes_response
        from scripts.test_edgellm import output_settings
        import re
        _, guide = output_settings(False, "keyed_codes")
        for response in ("p=P;e=P;v=C;r=C", "p=P;e=P;v=N;r=U", "p=P;e=P;v=C;p=U",
                         "p=present;e=P;v=C;r=U", "p=P; e=P;v=C;r=U", "p=P;e=P;v=C;r=U;", None):
            with self.subTest(response=response), self.assertRaises(SemanticValidationError):
                parse_keyed_codes_response(response)
            if isinstance(response, str):
                self.assertIsNone(re.fullmatch(guide[1], response))
        self.assertEqual(parse_keyed_codes_response("p=U;e=N;v=U;r=U"),
                         {"people": "unknown", "equipment": "not_observed", "visibility": "unknown", "path": "unknown"})

    def test_keyed_codes_event_and_grading_match_original(self):
        from evaluation.evaluate_results import diagnose_raw_states
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "sample.jpg"
            image.write_bytes(b"test")
            common = {"image": str(image), "success": True, "finish_reason": "stop", "latency_ms": 1}
            expected = {"people": "present", "equipment": "present", "visibility": "clear", "path": "unknown"}
            coded = attach_semantic_result(dict(common, response="p=P;e=P;v=C;r=U", response_encoding="keyed_codes"), profile="minimal")
            original = attach_semantic_result(dict(common, response=json.dumps(expected)), profile="minimal")
            self.assertTrue(coded["pipeline_success"])
            self.assertEqual(coded["structured_result"], original["structured_result"])
        reference = json.loads((Path(__file__).resolve().parents[1] / "data/representative_annotations.json")
                               .read_text(encoding="utf-8"))["images"][0]
        common = {"image": reference["file"], "image_sha256": reference["image_sha256"], "success": True,
                  "finish_reason": "stop", "semantic_profile": "minimal", "semantic_forward_view_assumed": False}
        references = {Path(reference["file"]).name: reference}
        self.assertEqual(diagnose_raw_states([dict(common, response=json.dumps(expected))], references),
                         diagnose_raw_states([dict(common, response="p=P;e=P;v=C;r=U", response_encoding="keyed_codes")], references))


class EdgeLLMVisibilityOmissionTests(unittest.TestCase):
    """시야만 생략하고 공통 상태·허용 경로·엄격 검증을 보존하는지 확인한다."""

    def test_only_visibility_is_removed_for_json_and_keyed(self):
        from scripts.test_edgellm import output_settings
        from src.semantic import parse_keyed_response
        import re
        for encoding in ("json", "keyed"):
            original, _ = output_settings(True, encoding, encoding == "json", encoding == "json", "visible_scene")
            reduced, guide = output_settings(True, encoding, encoding == "json", encoding == "json", "visible_scene", "original", True)
            self.assertNotIn("visibility", reduced)
            self.assertEqual(original.split("people:", 1)[1].split("\n", 1)[0], reduced.split("people:", 1)[1].split("\n", 1)[0])
            self.assertEqual(original.split("equipment:", 1)[1].split("\n", 1)[0], reduced.split("equipment:", 1)[1].split("\n", 1)[0])
            self.assertEqual(original.split("path:", 1)[1], reduced.split("path:", 1)[1])
            for path in ("clear", "blocked_suspected", "unavailable", "unknown"):
                data = {"people": "unknown", "equipment": "not_observed", "path": path}
                response = json.dumps(data, separators=(",", ":")) if encoding == "json" else "p=unknown;e=not_observed;r=" + path
                self.assertIsNotNone(re.fullmatch(guide[1], response))
                parse = parse_minimal_response if encoding == "json" else parse_keyed_response
                self.assertEqual(parse(response, True, omit_visibility=True), data)

    def test_keyed_attachment_has_no_visibility_or_visibility_event(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "frame.jpg"
            image.write_bytes(b"test-only")
            result = {"image": str(image), "success": True, "finish_reason": "stop", "latency_ms": 1,
                      "response_encoding": "keyed", "response": "p=present;e=unknown;r=unavailable"}
            attach_semantic_result(result, True, "minimal", True)
            self.assertTrue(result["pipeline_success"])
            structured = result["structured_result"]
            self.assertNotIn("visibility", structured)
            self.assertNotIn("visibility_degraded", structured["event_assessments"])
            self.assertFalse(structured["context"]["visibility_assessed"])

    def test_three_keyed_fields_are_strict(self):
        from src.semantic import parse_keyed_response
        for response in ("p=present;e=present;v=clear;r=clear", "e=present;p=present;r=clear", "p=present;e=present", "p=present;e=present;r=wrong"):
            with self.assertRaises(SemanticValidationError):
                parse_keyed_response(response, True, omit_visibility=True)
        from scripts.test_edgellm import output_settings
        with self.assertRaises(ValueError):
            output_settings(True, "keyed_codes", path_assessment="visible_scene", omit_visibility=True)

    def test_scoring_uses_common_fields_and_does_not_count_omission(self):
        from evaluation.evaluate_results import compare_state_references
        annotations, document = ReviewedStateReferenceTests().sample()
        common = ("people", "equipment", "path")
        original = compare_state_references(document, annotations, common)
        document["omit_visibility"] = True
        document["predictions"][0]["structured_result"].pop("visibility")
        reduced = compare_state_references(document, annotations)
        self.assertEqual(original["field_counts"], reduced["field_counts"])
        self.assertEqual(reduced["scored_fields"], list(common))
        self.assertEqual(reduced["omitted_fields"], ["visibility"])
        document["predictions"][0]["structured_result"]["visibility"] = "clear"
        self.assertTrue(all(c["prediction_failed"] == 1 for c in compare_state_references(document, annotations)["field_counts"].values()))


class SinglePathTokenDiagnosticTests(unittest.TestCase):
    """속도 하한 진단이 전체 상태·이벤트 출력으로 오인되지 않는지 확인한다."""

    labels = {"C": 34, "B": 33, "X": 55, "U": 52}

    def test_prompt_preserves_all_common_definitions_and_all_path_states(self):
        from scripts.test_edgellm import output_settings
        import re
        original, _ = output_settings(True, "json", True, True, "visible_scene", "original", True)
        single, guide = output_settings(True, "single_token", False, False, "visible_scene", "original", True)
        self.assertEqual(original.split("\n", 1)[1].removesuffix("\nUse minified JSON without spaces."), single.split("\n", 1)[1])
        self.assertEqual(guide, ("regex", "[CBXU]"))
        for code in "CBXU":
            self.assertIsNotNone(re.fullmatch(guide[1], code))
        for response in ("CC", "clear", " C", "C\n", "N", ""):
            self.assertIsNone(re.fullmatch(guide[1], response))

    def test_single_token_attachment_has_no_fake_states_or_events(self):
        from scripts.test_edgellm import attach_single_token_result
        for code, state in COMPACT_STATE_CODES["path"].items():
            result = {"response": code, "finish_reason": "stop", "generated_tokens": 2,
                      "generated_token_ids": [self.labels[code], 999]}
            attach_single_token_result(result, self.labels, [999])
            self.assertTrue(result["classification_success"])
            self.assertTrue(result["single_token_verified"])
            self.assertEqual(result["classification_tokens"], 1)
            self.assertEqual(result["termination_tokens"], 1)
            self.assertEqual(result["generated_tokens"], 2)
            self.assertEqual(result["classification_result"], {"path": state})
            self.assertNotIn("structured_result", result)
            self.assertNotIn("pipeline_success", result)

    def test_extra_tokens_or_truncation_are_not_accepted(self):
        from scripts.test_edgellm import attach_single_token_result
        for response, ids, reason in (("C", [34, 34], "stop"), ("C", [34], "length"),
                                      (" C", [34], "stop"), (None, [34], "stop"),
                                      ("C", [999, 34], "stop"), ("C", [33, 999], "stop")):
            with self.assertRaises(ValueError):
                attach_single_token_result({"response": response, "finish_reason": reason, "generated_tokens": len(ids),
                                            "generated_token_ids": ids}, self.labels, [999])

    def test_token_validation_uses_engine_config_without_recounting_sdk_tokens(self):
        from scripts.test_edgellm import single_token_validation_settings
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tokenizer.json").write_text(json.dumps({"model": {"vocab": self.labels}}), encoding="utf-8")
            (root / "config.json").write_text(json.dumps({"eos_token_id": [999, 998]}), encoding="utf-8")
            self.assertEqual(single_token_validation_settings(root), (self.labels, [999, 998]))
            (root / "config.json").write_text(json.dumps({"eos_token_id": 34}), encoding="utf-8")
            with self.assertRaises(ValueError):
                single_token_validation_settings(root)

    def test_diagnostic_command_keeps_generation_and_image_limits(self):
        from evaluation.run_edgellm_experiment import command_for
        command = command_for("int4_awq", "single_token", "results/new", "visible_scene", "data/evaluation50/manifest.json", "original", True)
        self.assertEqual(command[command.index("--max-new-tokens") + 1], "128")
        self.assertEqual(command[command.index("--max-image-tokens") + 1], "768")
        self.assertIn("--omit-visibility", command)
        self.assertNotIn("--minified-json", command)
        from scripts.test_edgellm import output_settings
        with self.assertRaises(ValueError):
            output_settings(True, "single_token", path_assessment="visible_scene")

    def test_diagnostic_summary_keeps_path_scoring_separate(self):
        from evaluation.run_edgellm_experiment import summarize_single_token, save_json
        from scripts.test_edgellm import output_settings
        prompt, guide = output_settings(True, "single_token", path_assessment="visible_scene", omit_visibility=True)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = {"source": "hash"}
            for name in ("sources_before.json", "sources_after.json"):
                save_json(root / name, source)
            for name in ("environment_before.json", "environment_after.json"):
                save_json(root / name, {"nvpmodel": "40W"})
            (root / "fp16_single_token_1").mkdir()
            prediction = {"image": "/data/a.jpg", "image_sha256": "digest", "response": "B", "classification_success": True,
                          "single_token_verified": True, "classification_result": {"path": "blocked_suspected"},
                          "latency_seconds": .5, "inference_latency_seconds": .49, "generated_tokens": 1,
                          "classification_tokens": 1, "termination_tokens": 0, "prompt_tokens": 900, "encoder_cache_possible": False}
            save_json(root / "fp16_single_token_1/predictions.json", {"precision": "fp16", "bundle_dir": "same-engine", "prompt": prompt,
                      "guided_decoding": list(guide), "predictions": [prediction]})
            annotations = {"images": [{"number": 1, "file": "a.jpg", "image_sha256": "digest", "expected_states": {"path": "blocked_suspected"}}]}
            with contextlib.redirect_stdout(io.StringIO()):
                summarize_single_token(root, 1, (("fp16_single_token", "fp16", "single_token"),), annotations, None)
            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["conditions"]["fp16_single_token"]["per_pass_path_scores"][0]["matched"], 1)
            self.assertNotIn("pipeline_success", summary["conditions"]["fp16_single_token"])
            prediction["pipeline_success"] = True
            save_json(root / "fp16_single_token_1/predictions.json", {"precision": "fp16", "bundle_dir": "same-engine", "prompt": prompt,
                      "guided_decoding": list(guide), "predictions": [prediction]})
            with self.assertRaises(ValueError), contextlib.redirect_stdout(io.StringIO()):
                summarize_single_token(root, 1, (("fp16_single_token", "fp16", "single_token"),), annotations, None)


class PathWordDiagnosticTests(unittest.TestCase):
    """판정 정의를 보존하고 원래 경로 단어와 코드의 표현 차이만 비교한다."""

    def test_path_word_keeps_single_code_definitions_and_all_states(self):
        import re
        from scripts.test_edgellm import output_settings
        code, _ = output_settings(True, "single_token", path_assessment="visible_scene", omit_visibility=True)
        word, guide = output_settings(True, "path_word", path_assessment="visible_scene", omit_visibility=True)
        self.assertEqual(code.split("\n", 1)[1], word.split("\n", 1)[1])
        for state in COMPACT_STATE_CODES["path"].values():
            self.assertIsNotNone(re.fullmatch(guide[1], state))
        for response in ("C", " clear", "clear\n", '"clear"', "blocked", "clear unknown"):
            self.assertIsNone(re.fullmatch(guide[1], response))
        measured = Path(__file__).resolve().parents[1] / "results/edgellm_single_token_verified_20261013/matrix/fp16_single_token_1/predictions.json"
        if measured.exists():
            self.assertEqual(code, json.loads(measured.read_text(encoding="utf-8"))["prompt"])

    def test_word_attachment_preserves_multiple_content_tokens_and_no_events(self):
        from scripts.test_edgellm import attach_path_word_result
        for state in COMPACT_STATE_CODES["path"].values():
            result = {"response": state, "finish_reason": "stop", "generated_tokens": 4,
                      "generated_token_ids": [1, 2, 3, 999]}
            attach_path_word_result(result, [999])
            self.assertEqual(result["classification_result"], {"path": state})
            self.assertEqual(result["classification_tokens"], 3)
            self.assertEqual(result["termination_tokens"], 1)
            self.assertEqual(result["generated_tokens"], 4)
            self.assertFalse(result["single_token_verified"])
            self.assertTrue(result["classification_success"])
            self.assertNotIn("structured_result", result)
            self.assertNotIn("pipeline_success", result)

    def test_word_failure_is_not_repaired(self):
        from scripts.test_edgellm import attach_path_word_result
        for response, ids, reason in (("clear ", [1, 999], "stop"), ("clear", [1, 999], "length"),
                                      ("clear", [999, 1], "stop"), ("clear", [999], "stop"),
                                      (None, [1], "stop"), ("C", [1, 999], "stop")):
            with self.assertRaises(ValueError):
                attach_path_word_result({"response": response, "finish_reason": reason,
                                        "generated_tokens": len(ids), "generated_token_ids": ids}, [999])

    def test_word_command_preserves_limits_and_awq_checkpoint(self):
        from evaluation.run_edgellm_experiment import command_for
        command = command_for("int4_awq", "path_word", "results/new", "visible_scene", "data/evaluation50/manifest.json", "original", True)
        self.assertEqual(command[command.index("--max-new-tokens") + 1], "128")
        self.assertEqual(command[command.index("--max-image-tokens") + 1], "768")
        self.assertIn("models/qwen3vl2b_int4_awq_128", command)
        self.assertNotIn("--constrain-json", command)

    def test_word_summary_compares_code_baseline_and_multitoken_counts(self):
        from evaluation.run_edgellm_experiment import summarize_single_token, save_json, distribution
        from scripts.test_edgellm import output_settings
        word, word_guide = output_settings(True, "path_word", path_assessment="visible_scene", omit_visibility=True)
        code, code_guide = output_settings(True, "single_token", path_assessment="visible_scene", omit_visibility=True)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "new"; baseline = Path(folder) / "before"
            root.mkdir(); baseline.mkdir()
            for name in ("sources_before.json", "sources_after.json"):
                save_json(root / name, {"source": "same"})
            for name in ("environment_before.json", "environment_after.json"):
                save_json(root / name, {"nvpmodel": "40W"})
            save_json(baseline / "environment_before.json", {"nvpmodel": "40W"})
            prediction = {"image": "/data/a.jpg", "image_sha256": "digest", "response": "blocked_suspected",
                          "classification_success": True, "classification_result": {"path": "blocked_suspected"},
                          "single_token_verified": False, "classification_tokens": 3, "termination_tokens": 1,
                          "generated_tokens": 4, "prompt_tokens": 900, "latency_seconds": .6,
                          "inference_latency_seconds": .59, "encoder_cache_possible": False}
            common = {"precision": "fp16", "bundle_dir": "same-engine", "predictions": [prediction]}
            (root / "fp16_path_word_1").mkdir(); (baseline / "fp16_single_token_1").mkdir()
            save_json(root / "fp16_path_word_1/predictions.json", dict(common, prompt=word, guided_decoding=list(word_guide)))
            save_json(baseline / "fp16_single_token_1/predictions.json", dict(common, prompt=code, guided_decoding=list(code_guide)))
            old = {"latency_seconds": distribution([.5]), "within_1s": 1, "generated_tokens": distribution([2]),
                   "classification_tokens": distribution([1]), "prompt_tokens": distribution([900]),
                   "host_stage_means_ms": {"postprocess_latency_ms": .01},
                   "per_pass_path_scores": [{"matched": 1, "total": 1, "confusion": {"blocked_suspected": {"blocked_suspected": 1}}}]}
            save_json(baseline / "summary.json", {"conditions": {"fp16_single_token": old}})
            annotations = {"images": [{"number": 1, "file": "a.jpg", "image_sha256": "digest", "expected_states": {"path": "blocked_suspected"}}]}
            with contextlib.redirect_stdout(io.StringIO()):
                summarize_single_token(root, 1, (("fp16_path_word", "fp16", "path_word"),), annotations, baseline)
            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["conditions"]["fp16_path_word"]["classification_tokens"]["mean"], 3)
            self.assertIn("fp16_single_token", summary["baseline_comparison"]["verification"])
            self.assertNotIn("all_requests_exactly_one_token", summary["verification"])
            self.assertTrue(summary["verification"]["classification_token_counts_verified"])


class PathOnlyPromptRevisionTests(unittest.TestCase):
    """출력·사람·장비 정의를 고정하고 경로 문구만 수정하는지 확인한다."""

    def test_no_aux_only_removes_people_equipment_lines_from_original(self):
        from scripts.test_edgellm import output_settings
        old, guide = output_settings(True, "path_word", path_assessment="visible_scene", omit_visibility=True)
        new, new_guide = output_settings(True, "path_word", path_assessment="visible_scene", omit_visibility=True,
                                         prompt_variant="path_no_aux_v1")
        self.assertEqual(new, old.split("\n", 1)[0] + "\npath:" + old.split("\npath:", 1)[1])
        self.assertEqual(guide, new_guide)
        self.assertNotIn("people:", new)
        self.assertNotIn("equipment:", new)
        self.assertNotIn("lower 50%", new)
        measured = Path(__file__).resolve().parents[1] / "results/edgellm_path_word_20261013/matrix/fp16_path_word_1/predictions.json"
        if measured.exists():
            self.assertEqual(old, json.loads(measured.read_text(encoding="utf-8"))["prompt"])

    def test_no_aux_rejects_other_output_and_legacy_path(self):
        from scripts.test_edgellm import output_settings
        for encoding in ("json", "keyed", "single_token", "scene_description"):
            with self.assertRaises(ValueError):
                output_settings(True, encoding, path_assessment="visible_scene", omit_visibility=True,
                                prompt_variant="path_no_aux_v1")
        with self.assertRaises(ValueError):
            output_settings(True, "path_word", omit_visibility=True, prompt_variant="path_no_aux_v1")

    def test_lower50_adds_one_sentence_to_measured_previous_prompt(self):
        from scripts.test_edgellm import output_settings
        from src.semantic import PATH_LOWER50_FOCUS_INSTRUCTION
        old, guide = output_settings(True, "path_word", path_assessment="visible_scene", omit_visibility=True,
                                     prompt_variant="path_only_v1")
        new, new_guide = output_settings(True, "path_word", path_assessment="visible_scene", omit_visibility=True,
                                         prompt_variant="path_lower50_v1")
        self.assertEqual(new, old + PATH_LOWER50_FOCUS_INSTRUCTION)
        self.assertEqual(new_guide, guide)
        measured = Path(__file__).resolve().parents[1] / "results/edgellm_path_prompt_v1_20261013/matrix/fp16_path_word_1/predictions.json"
        if measured.exists():
            self.assertEqual(old, json.loads(measured.read_text(encoding="utf-8"))["prompt"])

    def test_lower50_rejects_other_output_and_legacy_path(self):
        from scripts.test_edgellm import output_settings
        for encoding in ("json", "keyed", "single_token", "scene_description"):
            with self.assertRaises(ValueError):
                output_settings(True, encoding, path_assessment="visible_scene", omit_visibility=True,
                                prompt_variant="path_lower50_v1")
        with self.assertRaises(ValueError):
            build_minimal_prompt(prompt_variant="path_lower50_v1")

    def test_only_path_definition_changes_and_original_is_preserved(self):
        from scripts.test_edgellm import output_settings
        old, old_guide = output_settings(True, "path_word", path_assessment="visible_scene", omit_visibility=True)
        new, new_guide = output_settings(True, "path_word", path_assessment="visible_scene", omit_visibility=True,
                                         prompt_variant="path_only_v1")
        self.assertEqual(old_guide, new_guide)
        self.assertEqual(old.split("path:", 1)[0], new.split("path:", 1)[0])
        self.assertNotEqual(old.split("path:", 1)[1], new.split("path:", 1)[1])
        self.assertIn("not the presence of objects", new)
        self.assertIn("wall behind an open floor area", new)
        measured = Path(__file__).resolve().parents[1] / "results/edgellm_path_word_20261013/matrix/fp16_path_word_1/predictions.json"
        if measured.exists():
            self.assertEqual(old, json.loads(measured.read_text(encoding="utf-8"))["prompt"])

    def test_revision_keeps_all_states_and_rejects_other_output_changes(self):
        import re
        from scripts.test_edgellm import output_settings
        _, guide = output_settings(True, "path_word", path_assessment="visible_scene", omit_visibility=True,
                                   prompt_variant="path_only_v1")
        for state in COMPACT_STATE_CODES["path"].values():
            self.assertIsNotNone(re.fullmatch(guide[1], state))
        for encoding in ("json", "keyed", "single_token"):
            with self.assertRaises(ValueError):
                output_settings(True, encoding, path_assessment="visible_scene", omit_visibility=True,
                                prompt_variant="path_only_v1")
        with self.assertRaises(ValueError):
            build_minimal_prompt(prompt_variant="path_only_v1")

    def test_revision_summary_uses_same_word_baseline_and_checks_grammar(self):
        from evaluation.run_edgellm_experiment import summarize_single_token, save_json, distribution
        from scripts.test_edgellm import output_settings
        old, guide = output_settings(True, "path_word", path_assessment="visible_scene", omit_visibility=True)
        new, _ = output_settings(True, "path_word", path_assessment="visible_scene", omit_visibility=True,
                                 prompt_variant="path_only_v1")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "new"; baseline = Path(folder) / "before"
            root.mkdir(); baseline.mkdir()
            for name in ("sources_before.json", "sources_after.json"):
                save_json(root / name, {"source": "same"})
            for name in ("environment_before.json", "environment_after.json"):
                save_json(root / name, {"nvpmodel": "40W"})
            save_json(baseline / "environment_before.json", {"nvpmodel": "40W"})
            prediction = {"image": "/data/a.jpg", "image_sha256": "digest", "response": "blocked_suspected",
                          "classification_success": True, "classification_result": {"path": "blocked_suspected"},
                          "single_token_verified": False, "classification_tokens": 4, "termination_tokens": 1,
                          "generated_tokens": 5, "prompt_tokens": 900, "latency_seconds": .6,
                          "inference_latency_seconds": .59, "encoder_cache_possible": False}
            common = {"precision": "fp16", "bundle_dir": "same-engine", "response_encoding": "path_word",
                      "semantic_profile": "single_path_diagnostic", "predictions": [prediction], "guided_decoding": list(guide)}
            (root / "fp16_path_word_1").mkdir(); (baseline / "fp16_path_word_1").mkdir()
            save_json(root / "fp16_path_word_1/predictions.json", dict(common, prompt=new, prompt_variant="path_only_v1"))
            save_json(baseline / "fp16_path_word_1/predictions.json", dict(common, prompt=old, prompt_variant="original"))
            score = {"latency_seconds": distribution([.5]), "within_1s": 1, "generated_tokens": distribution([2]),
                     "classification_tokens": distribution([1]), "prompt_tokens": distribution([900]),
                     "host_stage_means_ms": {"postprocess_latency_ms": .01},
                     "per_pass_path_scores": [{"matched": 0, "total": 1, "confusion": {"blocked_suspected": {"clear": 1}}}]}
            save_json(baseline / "summary.json", {"conditions": {"fp16_path_word": score}})
            annotations = {"images": [{"number": 1, "file": "a.jpg", "image_sha256": "digest", "expected_states": {"path": "blocked_suspected"}}]}
            with contextlib.redirect_stdout(io.StringIO()):
                summarize_single_token(root, 1, (("fp16_path_word", "fp16", "path_word"),), annotations, baseline)
            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            check = summary["baseline_comparison"]["verification"]["fp16_path_word"]
            self.assertTrue(check["only_path_definition_changed"])
            self.assertTrue(check["same_output_encoding_and_grammar"])
            self.assertEqual(summary["scope"], "single_path_prompt_revision_not_full_semantic_or_events")
            changed = dict(common, prompt=new, prompt_variant="path_only_v1", guided_decoding=["regex", "clear"])
            save_json(root / "fp16_path_word_1/predictions.json", changed)
            with self.assertRaises(ValueError), contextlib.redirect_stdout(io.StringIO()):
                summarize_single_token(root, 1, (("fp16_path_word", "fp16", "path_word"),), annotations, baseline)

            # 하단 주시 실험은 직전 수정본을 기준으로 문장 하나만 추가됐는지 검사한다.
            from src.semantic import PATH_LOWER50_FOCUS_INSTRUCTION
            lower50 = dict(common, prompt=new + PATH_LOWER50_FOCUS_INSTRUCTION, prompt_variant="path_lower50_v1")
            save_json(baseline / "fp16_path_word_1/predictions.json", dict(common, prompt=new, prompt_variant="path_only_v1"))
            save_json(root / "fp16_path_word_1/predictions.json", lower50)
            with contextlib.redirect_stdout(io.StringIO()):
                summarize_single_token(root, 1, (("fp16_path_word", "fp16", "path_word"),), annotations, baseline)
            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["baseline_comparison"]["verification"]["fp16_path_word"]["only_lower50_sentence_added"])
            lower50["prompt"] += " Extra instruction."
            save_json(root / "fp16_path_word_1/predictions.json", lower50)
            with self.assertRaises(ValueError), contextlib.redirect_stdout(io.StringIO()):
                summarize_single_token(root, 1, (("fp16_path_word", "fp16", "path_word"),), annotations, baseline)

            reduced, _ = output_settings(True, "path_word", path_assessment="visible_scene", omit_visibility=True,
                                         prompt_variant="path_no_aux_v1")
            save_json(baseline / "fp16_path_word_1/predictions.json", dict(common, prompt=old, prompt_variant="original"))
            no_aux = dict(common, prompt=reduced, prompt_variant="path_no_aux_v1")
            save_json(root / "fp16_path_word_1/predictions.json", no_aux)
            with contextlib.redirect_stdout(io.StringIO()):
                summarize_single_token(root, 1, (("fp16_path_word", "fp16", "path_word"),), annotations, baseline)
            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["baseline_comparison"]["verification"]["fp16_path_word"]["only_people_equipment_definitions_removed"])
            self.assertEqual(summary["scope"], "single_path_aux_definition_ablation_not_full_semantic_or_events")
            no_aux["prompt"] += " Extra instruction."
            save_json(root / "fp16_path_word_1/predictions.json", no_aux)
            with self.assertRaises(ValueError), contextlib.redirect_stdout(io.StringIO()):
                summarize_single_token(root, 1, (("fp16_path_word", "fp16", "path_word"),), annotations, baseline)


class SceneDescriptionDiagnosticTests(unittest.TestCase):
    """설명 진단이 기존 상태·이벤트 평가를 바꾸거나 정답을 입력하지 않는지 확인한다."""

    def test_floor_question_is_free_text_and_diagnostic_only(self):
        from scripts.test_edgellm import output_settings
        prompt, guide = output_settings(output_format="scene_description", diagnostic_question="floor")
        self.assertIsNone(guide)
        self.assertIn("In one sentence", prompt)
        self.assertNotIn("JSON", prompt)
        self.assertNotIn("blocked_suspected", prompt)
        with self.assertRaises(ValueError):
            output_settings(diagnostic_question="floor")
        with self.assertRaises(ValueError):
            output_settings(output_format="scene_description", diagnostic_question="invalid")

    def test_free_description_has_no_output_grammar_or_forced_state(self):
        from scripts.test_edgellm import output_settings
        prompt, guide = output_settings(True, "scene_description", path_assessment="visible_scene")
        self.assertIsNone(guide)
        self.assertIn("visible floor areas", prompt)
        self.assertNotIn("blocked_suspected", prompt)
        self.assertNotIn("equipment:", prompt)
        with self.assertRaises(ValueError):
            output_settings(True, "scene_description", constrain_json=True)
        with self.assertRaises(ValueError):
            output_settings(True, "scene_description", prompt_variant="path_only_v1")

    def test_manifest_subset_preserves_order_without_modifying_entries(self):
        from scripts.test_edgellm import select_manifest_entries
        entries = [{"number": n, "file": f"images/{n}.jpg"} for n in (3, 4, 20, 32, 42)]
        original = copy.deepcopy(entries)
        selected = select_manifest_entries(entries, [42, 3, 20])
        self.assertEqual([r["number"] for r in selected], [3, 20, 42])
        self.assertEqual(entries, original)
        self.assertIs(select_manifest_entries(entries), entries)
        for numbers in ([3, 3], [99], []):
            with self.assertRaises(ValueError):
                select_manifest_entries(entries, numbers)
        with self.assertRaises(ValueError):
            select_manifest_entries([{"file": "a.jpg"}], [1])

    def test_description_validation_does_not_claim_semantic_correctness(self):
        from scripts.test_edgellm import attach_scene_description_result
        result = {"response": "A box beside a rack.", "finish_reason": "stop"}
        attach_scene_description_result(result)
        self.assertTrue(result["diagnostic_success"])
        self.assertEqual(result["response"], "A box beside a rack.")
        self.assertNotIn("structured_result", result)
        self.assertNotIn("pipeline_success", result)
        self.assertNotIn("classification_result", result)
        long_result = {"response": " ".join(["word"] * 61), "finish_reason": "stop"}
        attach_scene_description_result(long_result)
        self.assertFalse(long_result["word_budget_met"])
        for response, reason in (("", "stop"), ("partial text", "length")):
            with self.assertRaises(ValueError):
                attach_scene_description_result({"response": response, "finish_reason": reason})


class EquipmentPathPromptRevisionTests(unittest.TestCase):
    """원본을 보존하고 허용 상태·사람·시야 정의를 변경하지 않는지 확인한다."""

    def test_original_matches_measured_prompt(self):
        path = Path(__file__).resolve().parents[1] / "results/edgellm_eval50_20261013/matrix/fp16_json_1/predictions.json"
        if not path.exists():
            self.skipTest("원본 실측 파일을 보유한 환경에서 확인합니다.")
        from scripts.test_edgellm import output_settings
        measured = json.loads(path.read_text(encoding="utf-8"))
        prompt, guide = output_settings(True, "json", True, True, "visible_scene")
        self.assertEqual(prompt, measured["prompt"])
        self.assertEqual(list(guide), measured["guided_decoding"])

    def test_only_equipment_and_path_definitions_change(self):
        from scripts.test_edgellm import output_settings
        for encoding in ("json", "keyed"):
            old, guide_old = output_settings(True, encoding, encoding == "json", encoding == "json", "visible_scene")
            new, guide_new = output_settings(True, encoding, encoding == "json", encoding == "json", "visible_scene", "equipment_path_v1")
            self.assertEqual(guide_old, guide_new)
            self.assertEqual(old.split("equipment:", 1)[0], new.split("equipment:", 1)[0])
            self.assertEqual(old.split("visibility:", 1)[1].split("path:", 1)[0], new.split("visibility:", 1)[1].split("path:", 1)[0])
            self.assertNotEqual(old, new)
            self.assertIn("Do not invent a carrier beneath cargo", new)
            self.assertIn("Do not turn an unassessable region into clear", new)

    def test_variant_definitions_are_shared_without_changing_legacy(self):
        from src.semantic import build_keyed_prompt
        new = build_minimal_prompt(True, scene_path=True, prompt_variant="equipment_path_v1")
        keyed = build_keyed_prompt(True, True, "equipment_path_v1")
        self.assertEqual(new.split("\n", 1)[1], keyed.split("\n", 1)[1])
        self.assertIn("path must be unknown", build_minimal_prompt())
        with self.assertRaises(ValueError):
            build_minimal_prompt(prompt_variant="equipment_path_v1")


class ReviewedStateReferenceTests(unittest.TestCase):
    """승인·파일 동일성·미판정 분리가 50장 채점에서도 유지되는지 확인한다."""

    def sample(self):
        states = {"people": "present", "equipment": "not_observed", "visibility": "clear", "path": "clear"}
        reference = {"number": 1, "file": "images/a.jpg", "image_sha256": "digest",
                     "review_status": "approved_for_development", "use_for_final_metrics": True,
                     "expected_states": states}
        annotations = {"schema_version": "test", "approved_for_evaluation": True,
                       "approved_for_development_state_comparison": True, "images": [reference]}
        prediction = {"image": "/jetson/images/a.jpg", "image_sha256": "digest", "success": True,
                      "pipeline_success": True, "semantic_success": True, "finish_reason": "stop",
                      "structured_result": dict(states)}
        document = {"model": "test", "semantic_profile": "minimal", "path_assessment": "visible_scene",
                    "predictions": [prediction]}
        return annotations, document

    def test_exact_and_multiclass_path(self):
        annotations, document = self.sample()
        self.assertEqual(compare_results(document, annotations)["exact_images"], 1)
        document["predictions"][0]["structured_result"]["path"] = "blocked_suspected"
        result = compare_results(document, annotations)
        self.assertEqual(result["field_counts"]["path"]["mismatched"], 1)
        self.assertEqual(result["confusion"]["path"]["clear"]["blocked_suspected"], 1)

    def test_unknown_is_not_absence_or_alternative_answer(self):
        annotations, document = self.sample()
        annotations["images"][0]["alternative_states"] = {"people": ["present", "unknown"]}
        document["predictions"][0]["structured_result"]["people"] = "unknown"
        self.assertEqual(compare_results(document, annotations)["field_counts"]["people"]["prediction_unknown"], 1)
        annotations["images"][0]["expected_states"]["people"] = "unknown"
        result = compare_results(document, annotations)
        self.assertEqual(result["unknown_reference"]["people"]["matched"], 1)
        self.assertEqual(sum(result["known_reference_field_counts"]["people"].values()), 0)

    def test_unapproved_and_missing_images_are_rejected(self):
        annotations, document = self.sample()
        annotations["approved_for_development_state_comparison"] = False
        with self.assertRaises(ValueError):
            compare_results(document, annotations)
        annotations["approved_for_development_state_comparison"] = True
        document["predictions"] = []
        with self.assertRaises(ValueError):
            compare_results(document, annotations)

    def test_identity_and_failure_do_not_become_matches(self):
        annotations, document = self.sample()
        document["predictions"][0]["image_sha256"] = "other"
        result = compare_results(document, annotations)
        self.assertTrue(all(c["identity_unverified"] == 1 for c in result["field_counts"].values()))
        document["predictions"][0]["pipeline_success"] = False
        result = compare_results(document, annotations)
        self.assertTrue(all(c["prediction_failed"] == 1 for c in result["field_counts"].values()))

    def test_manifest_override_preserves_old_default(self):
        from evaluation.run_edgellm_experiment import command_for
        old = command_for("fp16", "json", "results/sample")
        new = command_for("fp16", "json", "results/sample", "visible_scene", "data/evaluation50/manifest.json")
        self.assertIn("data/representative_images.json", old)
        self.assertIn("data/evaluation50/manifest.json", new)
        self.assertIn("--minified-json", new)


if __name__ == "__main__":
    unittest.main()
