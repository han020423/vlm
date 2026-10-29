"""주석의 한계를 유지하며 시멘틱 실행 결과를 개발용 기준과 비교한다.

이 파일만 정답 주석을 읽는다. 비교 결과를 추론 Prompt나 이벤트 생성에 넘기지 않는다.
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.semantic import (CATEGORIES, EVENT_NAMES, TRANSPORT_CATEGORIES, load_observation_json,
                          SemanticValidationError, parse_compact_response, parse_values_response,
                          parse_keyed_response, parse_keyed_codes_response)


CATEGORY_ALIASES = {
    "storage_rack": "rack", "shelf": "rack", "storage_container": "container",
    "roll_container": "container", "stored_cargo": "cargo", "cylindrical_cargo": "cargo",
    "palletized_cargo": "cargo", "doorway": "door", "illuminated_sign": "sign",
}


def image_name(path):
    """Windows와 Linux 결과에서 같은 이미지 이름을 사용한다."""
    return str(path).replace("\\", "/").rsplit("/", 1)[-1]


def equipment_reference(reference):
    """명시한 장비 정답을 우선하고 기존 비포괄 주석의 미기재는 음성으로 만들지 않는다."""
    if "equipment_presence" in reference:
        explicit = reference["equipment_presence"]
        if not isinstance(explicit, dict) or explicit.get("state") not in ("present", "not_observed", "unknown"):
            raise ValueError("명시한 장비 정답의 상태가 잘못되었습니다.")
        return explicit
    categories = {CATEGORY_ALIASES.get(item["category"], item["category"])
                  for item in reference["objects"]}
    categories.update(reference.get("confirmed_scene_equipment_types", {}).get("categories", []))
    return {"state": "present"} if categories & TRANSPORT_CATEGORIES else {
        "state": "unknown", "assessment_status": "not_assessed"}


def diagnose_raw_states(predictions, references, include_conditional=False):
    """근거 길이·객체 관계 오류와 원본 상태 판단 오류를 분리한다.

    파싱 가능한 원본의 개별 상태만 비교하며 검증 실패 응답을 정상 이벤트로 복구하지
    않는다. 이 결과는 전체 구조화 성공률·실서비스 정확도의 대체 지표가 아니다.
    """
    fields = ("person_presence", "visibility_degraded", "path_blocked_suspected", "path_visibility_unavailable", "equipment_presence")
    counts = {field: {key: 0 for key in (
        "matched", "mismatched", "prediction_unknown", "prediction_failed", "identity_unverified",
        "reference_unknown", "unknown_reference_agreements", "unknown_reference_definite_predictions",
        "unknown_reference_failed_or_unverified",
        "unassessed", "conditional_excluded", "omitted_by_profile",
    )} for field in fields}
    rows = []
    for prediction in predictions:
        name = image_name(prediction["image"]); reference = references[name]
        states = {}
        try:
            if prediction.get("success") and prediction.get("finish_reason") != "length":
                encoding = prediction.get("response_encoding", "json")
                raw = ({"codes": parse_compact_response, "values": parse_values_response,
                        "keyed": parse_keyed_response, "keyed_codes": parse_keyed_codes_response}[encoding](
                    prediction["response"], prediction.get("semantic_forward_view_assumed", False))
                       if prediction.get("semantic_profile") == "minimal" and encoding in ("codes", "values", "keyed", "keyed_codes")
                       else load_observation_json(prediction["response"]))
                if isinstance(raw, dict):
                    equipment = raw.get("equipment")
                    if prediction.get("semantic_profile") == "minimal":
                        if isinstance(equipment, str) and equipment in ("present", "not_observed", "unknown"):
                            states["equipment_presence"] = equipment
                    elif isinstance(equipment, list) and all(isinstance(item, str) for item in equipment):
                        if equipment == ["unknown"]:
                            states["equipment_presence"] = "unknown"
                        elif len(equipment) == len(set(equipment)) and set(equipment) <= TRANSPORT_CATEGORIES:
                            states["equipment_presence"] = "present" if equipment else "not_observed"
                    elif isinstance(raw.get("objects"), list):
                        objects = raw["objects"]
                        if all(isinstance(item, dict) and item.get("category") in CATEGORIES for item in objects):
                            categories = {item["category"] for item in objects}
                            states["equipment_presence"] = "present" if categories & TRANSPORT_CATEGORIES else (
                                "unknown" if "unknown" in categories else "not_observed")
                    people = raw.get("people")
                    if isinstance(people, str) and people in ("present", "not_observed", "unknown"):
                        states["person_presence"] = people
                    visibility = raw.get("visibility")
                    visibility = visibility.get("status") if isinstance(visibility, dict) else visibility
                    if isinstance(visibility, str) and visibility in ("clear", "limited", "unknown"):
                        states["visibility_degraded"] = {"clear": "not_observed", "limited": "present", "unknown": "unknown"}[visibility]
                    path = raw.get("path")
                    path = path.get("status") if isinstance(path, dict) else path
                    if isinstance(path, str) and path in ("clear", "blocked_suspected", "unavailable", "unknown"):
                        if prediction.get("semantic_forward_view_assumed"):
                            states["path_blocked_suspected"] = {"clear": "not_observed", "blocked_suspected": "present", "unavailable": "unknown", "unknown": "unknown"}[path]
                            states["path_visibility_unavailable"] = {"clear": "not_observed", "blocked_suspected": "not_observed", "unavailable": "present", "unknown": "unknown"}[path]
                        else:
                            states.update(path_blocked_suspected="unknown", path_visibility_unavailable="unknown")
        except SemanticValidationError:
            # 잘린 JSON·중복 키 등을 추측으로 읽어 내용 일치율을 높이지 않는다.
            pass
        for field in fields:
            expected = equipment_reference(reference) if field == "equipment_presence" else reference["proposed_events"][field]
            counter = counts[field]
            state = states.get(field, "failed")
            if field == "visibility_degraded" and prediction.get("omit_visibility"):
                state, outcome = "not_requested", "omitted_by_profile"
            elif expected.get("assessment_status") == "not_assessed":
                outcome = "unassessed"
            elif expected.get("assessment_status") == "conditional_reference" and not (
                include_conditional and prediction.get("semantic_forward_view_assumed")
            ):
                outcome = "conditional_excluded"
            elif expected["state"] == "unknown":
                outcome = "reference_unknown"
                if state == "failed" or prediction.get("image_sha256") != reference["image_sha256"]:
                    counter["unknown_reference_failed_or_unverified"] += 1
                else:
                    counter["unknown_reference_agreements" if state == "unknown" else "unknown_reference_definite_predictions"] += 1
            elif state == "failed":
                outcome = "prediction_failed"
            elif prediction.get("image_sha256") != reference["image_sha256"]:
                outcome = "identity_unverified"
            elif state == "unknown":
                outcome = "prediction_unknown"
            else:
                outcome = "matched" if state == expected["state"] else "mismatched"
            counter[outcome] += 1
            rows.append({"image": name, "kind": "raw_state_diagnostic", "item": field,
                         "expected": expected["state"], "predicted": state, "outcome": outcome})
    return {"scope": "raw_field_diagnostic_not_validated_output_accuracy", "counts": counts, "rows": rows}


def compare_results(document, annotations, include_conditional=False, evaluation_scope="all"):
    """형식 실패·미판정·미주석을 음성으로 합치지 않고 별도로 집계한다."""
    if annotations.get("images") and "expected_states" in annotations["images"][0]:
        if evaluation_scope != "all":
            raise ValueError("네 상태 정답은 전체 목록으로 비교하며 기존 12장 그룹을 적용하지 않습니다.")
        return compare_state_references(document, annotations)
    references = {image_name(item["file"]): item for item in annotations["images"]}
    if len(references) != len(annotations["images"]):
        raise ValueError("주석에 같은 이미지 이름이 중복되었습니다.")
    predictions = document["predictions"]
    if not predictions or any("pipeline_success" not in item or "semantic_success" not in item for item in predictions):
        raise ValueError("비어 있지 않은 시멘틱 실행 결과가 필요합니다.")
    names = [image_name(item["image"]) for item in predictions]
    if len(names) != len(set(names)):
        raise ValueError("결과에 같은 이미지 이름이 중복되었습니다.")
    if evaluation_scope not in ("all", "representative", "stress"):
        raise ValueError("평가 범위가 잘못되었습니다.")
    for name in names:
        if name not in references:
            raise ValueError("주석에 없는 이미지입니다: " + name)
        if references[name].get("evaluation_group", "representative") not in ("representative", "stress"):
            raise ValueError("주석의 평가 그룹이 잘못되었습니다: " + name)
    source_count = len(predictions)
    if evaluation_scope != "all":
        # 원본 응답·Latency를 변경하지 않고 승인한 현장 대표/스트레스 범위만 분리 채점한다.
        predictions = [item for item in predictions
                       if references[image_name(item["image"])].get("evaluation_group", "representative") == evaluation_scope]
        if not predictions:
            raise ValueError("선택한 평가 범위에 결과가 없습니다.")
    counters = {event: {key: 0 for key in (
        "tp", "fp", "fn", "tn", "prediction_unknown", "prediction_failed",
        "reference_unknown", "unassessed", "conditional_excluded", "identity_unverified", "omitted_by_profile",
        "unknown_reference_agreements", "unknown_reference_definite_predictions",
    )} for event in EVENT_NAMES}
    rows = []
    for prediction in predictions:
        name = image_name(prediction["image"])
        if name not in references:
            raise ValueError("주석에 없는 이미지입니다: " + name)
        reference = references[name]
        valid = bool(prediction.get("pipeline_success"))
        identity = prediction.get("image_sha256") == reference["image_sha256"]
        structured = prediction.get("structured_result") or {}
        assessments = structured.get("event_assessments") or {}
        minimal = prediction.get("semantic_profile") == "minimal"
        status_only = prediction.get("semantic_profile") == "status"
        categories = set() if minimal else (set(structured.get("equipment") or []) - {"unknown"}) if status_only else {
            item["category"] for item in structured.get("objects") or []}
        for event, counter in counters.items():
            expected = reference["proposed_events"][event]
            state = assessments.get(event) if valid else "failed"
            status = expected.get("assessment_status")
            if event == "visibility_degraded" and prediction.get("omit_visibility"):
                state, outcome = "not_requested", "omitted_by_profile"
            elif status == "not_assessed":
                outcome = "unassessed"
            elif status == "conditional_reference" and not (
                include_conditional and prediction.get("semantic_forward_view_assumed")
            ):
                outcome = "conditional_excluded"
            elif not identity and valid:
                outcome = "identity_unverified"
            elif expected["state"] == "unknown":
                outcome = "reference_unknown"
                if valid:
                    key = "unknown_reference_agreements" if state == "unknown" else "unknown_reference_definite_predictions"
                    counter[key] += 1
            elif not valid:
                outcome = "prediction_failed"
            elif state == "unknown":
                outcome = "prediction_unknown"
            elif state not in ("present", "not_observed"):
                raise ValueError("결과 이벤트 상태가 잘못되었습니다: " + name)
            else:
                positive = expected["state"] == "present"
                outcome = ("tp" if positive else "fp") if state == "present" else ("fn" if positive else "tn")
            counter[outcome] += 1
            rows.append({"image": name, "kind": "event", "item": event,
                         "expected": expected["state"], "predicted": state, "outcome": outcome})
        required, skipped = set(), set()
        for item in reference["objects"]:
            category = CATEGORY_ALIASES.get(item["category"], item["category"])
            (required if category in CATEGORIES else skipped).add(category)
        required.update(reference.get("confirmed_scene_equipment_types", {}).get("categories", []))
        if minimal:
            # 존재 상태만 요청한 결과에 장비 세부 종류·객체 누락 점수를 붙이지 않는다.
            for category in sorted(required):
                rows.append({"image": name, "kind": "object_category", "item": category,
                             "expected": "required_presence", "predicted": "not_requested",
                             "outcome": "omitted_by_minimal_profile"})
            required.clear()
        if status_only:
            # 생략한 객체 위치·관계를 누락 오류로 채점하지 않는다. 운반장비 범주만 비교한다.
            for category in sorted(required - TRANSPORT_CATEGORIES):
                rows.append({"image": name, "kind": "object_category", "item": category,
                             "expected": "required_presence", "predicted": "not_requested",
                             "outcome": "omitted_by_status_profile"})
            required &= TRANSPORT_CATEGORIES
        for category in sorted(required):
            matched = category in categories or (
                category == "material_handling_equipment" and bool(categories & TRANSPORT_CATEGORIES)
            )
            outcome = "identity_unverified" if not identity and valid else (
                "prediction_failed" if not valid else
                "prediction_unknown" if status_only and structured.get("equipment") == ["unknown"] else
                "matched" if matched else "missing_required_category"
            )
            rows.append({"image": name, "kind": "object_category", "item": category,
                         "expected": "required_presence", "predicted": category if matched else "not_listed", "outcome": outcome})
        allowed = set(required)
        if "material_handling_equipment" in required:
            allowed.update(TRANSPORT_CATEGORIES)
        for category in sorted(categories - allowed):
            rows.append({"image": name, "kind": "object_category", "item": category,
                         "expected": "non_exhaustive_annotation", "predicted": category,
                         "outcome": "needs_manual_review_not_automatic_fp"})
        for category in sorted(skipped):
            rows.append({"image": name, "kind": "object_category", "item": category,
                         "expected": "outside_output_taxonomy", "predicted": "not_scored", "outcome": "skipped_category"})
    latencies = [item["pipeline_latency_ms"] / 1000 for item in predictions
                 if isinstance(item.get("pipeline_latency_ms"), (int, float))]
    report = {
        "model": document["model"], "scope": "development_reference_not_final_accuracy",
        "annotation_version": annotations["schema_version"],
        "approved_for_final_metrics": annotations.get("approved_for_evaluation", False),
        "include_conditional": include_conditional,
        "evaluation_scope": evaluation_scope,
        "source_total_images": source_count,
        "excluded_by_scope_count": source_count - len(predictions),
        "semantic_profile": document.get("semantic_profile", "full"),
        "total_images": len(predictions),
        "semantic_success_count": sum(bool(item.get("semantic_success")) for item in predictions),
        "identity_verified_count": sum(item.get("image_sha256") == references[image_name(item["image"])]["image_sha256"] for item in predictions),
        "latency_seconds": {"count": len(latencies), "mean": statistics.mean(latencies),
                            "median": statistics.median(latencies), "min": min(latencies), "max": max(latencies)} if latencies else None,
        "event_counts": counters,
        "raw_state_diagnostics": diagnose_raw_states(predictions, references, include_conditional),
        "missing_required_categories": [row for row in rows if row["outcome"] == "missing_required_category"],
        "limitations": [
            "대표 주석의 개발용 참고 비교이며 최종 정확도·안전 성능을 뜻하지 않습니다.",
            "미주석 이동경로 항목은 채점하지 않습니다. 조건부 항목만 명시적 가정에서 선택적으로 비교합니다.",
            "객체 주석은 비포괄적이며 개수·위치·관계·요약의 정확도는 자동 채점하지 않습니다.",
            "palletized_cargo는 cargo로 단순화합니다. 운반장비 종류 교정은 장면 수준으로 비교합니다.",
            "주석에 없는 예측은 오탐으로 확정하지 않고 직접 확인 대상으로 남깁니다.",
            "미판정·형식 실패는 TN에 포함하지 않습니다. 정답 unknown은 이진 혼동행렬에서 제외합니다.",
            "Latency는 모델 로딩과 결과 파일 저장을 제외한 실측 처리 시간입니다.",
            "status 프로필은 사람·운반장비·시야·이동경로 상태만 평가하며 객체 ID·위치·관계·요약을 요청하지 않습니다.",
            "raw_state_diagnostics는 검증 실패 응답의 파싱 가능한 개별 상태도 분리 진단하며 정상 출력·이벤트로 복구하지 않습니다.",
            "minimal 프로필은 4개 고정 상태만 요청합니다. 장비는 명시된 존재·미관찰 정답을 비교하며 기존 비포괄 주석의 미기재는 음성으로 채점하지 않습니다.",
            "representative/stress는 주석의 평가 그룹으로 분리합니다. 기존 12장 측정을 재채점한 것이며 새로운 추론이나 독립 검증 이미지 시험이 아닙니다.",
        ],
        "rows": rows,
    }
    return report


def compare_state_references(document, annotations, scoring_fields=None):
    """사용자가 검토한 네 상태를 파일 해시로 연결하고 실패·미판정을 분리한다.

    정답 unknown의 일치는 별도 집계한다. 대안·검토 이력은 정답으로 사용하지
    않으며 객체 종류·실제 통과 가능·외부 ACS 인터페이스는 채점하지 않는다.
    """
    from src.semantic import parse_minimal_response
    if not annotations.get("approved_for_development_state_comparison") or not annotations.get("approved_for_evaluation"):
        raise ValueError("사용자 검토가 완료된 개발용 상태 정답이 필요합니다.")
    references = {image_name(r["file"]): r for r in annotations["images"]}
    predictions = document["predictions"]
    names = [image_name(p["image"]) for p in predictions]
    if not predictions or len(references) != len(annotations["images"]) or len(names) != len(set(names)) or set(names) != set(references):
        raise ValueError("추론과 정답 목록은 중복 없이 동일한 이미지 전체를 포함해야 합니다.")
    if document.get("path_assessment") != "visible_scene" or document.get("semantic_profile") != "minimal":
        raise ValueError("네 상태 채점은 visible_scene 경로 평가와 minimal 출력에만 적용합니다.")
    omitted = bool(document.get("omit_visibility", False))
    available_fields = ("people", "equipment", "path") if omitted else ("people", "equipment", "visibility", "path")
    fields = tuple(scoring_fields) if scoring_fields is not None else available_fields
    if not fields or len(fields) != len(set(fields)) or not set(fields).issubset(available_fields):
        raise ValueError("채점 필드는 실제 요청한 상태의 중복 없는 부분집합이어야 합니다.")
    outcomes = ("matched", "mismatched", "prediction_unknown", "prediction_failed", "identity_unverified")
    counts = {f: {k: 0 for k in outcomes} for f in fields}
    known_counts = {f: {k: 0 for k in outcomes} for f in fields}
    confusion = {f: {} for f in fields}
    unknown_reference = {f: {"total": 0, "matched": 0, "definite_prediction": 0, "failed_or_unverified": 0} for f in fields}
    rows, exact_images = [], 0
    for p in predictions:
        name = image_name(p["image"])
        reference = references[name]
        if reference.get("review_status") != "approved_for_development" or not reference.get("use_for_final_metrics"):
            raise ValueError("미승인 이미지가 포함되었습니다: " + name)
        expected = parse_minimal_response(json.dumps(reference["expected_states"]), True)
        valid = bool(p.get("success") and p.get("pipeline_success") and p.get("semantic_success") and p.get("finish_reason") != "length")
        states = None
        if valid:
            try:
                if omitted and "visibility" in p["structured_result"]:
                    raise KeyError("생략한 시야를 임의로 채운 결과입니다.")
                states = parse_minimal_response(json.dumps({f: p["structured_result"][f] for f in available_fields}), True, omitted)
            except (KeyError, SemanticValidationError):
                valid = False
        verified = p.get("image_sha256") == reference["image_sha256"]
        exact = True
        for field in fields:
            actual = states[field] if valid else "failed"
            if not valid:
                outcome = "prediction_failed"
            elif not verified:
                outcome = "identity_unverified"
            elif actual == expected[field]:
                outcome = "matched"
            elif actual == "unknown":
                outcome = "prediction_unknown"
            else:
                outcome = "mismatched"
            counts[field][outcome] += 1
            if expected[field] != "unknown":
                known_counts[field][outcome] += 1
            else:
                entry = unknown_reference[field]
                entry["total"] += 1
                entry["matched" if outcome == "matched" else "failed_or_unverified" if outcome in (
                    "prediction_failed", "identity_unverified") else "definite_prediction"] += 1
            predicted = actual if verified or not valid else "identity_unverified"
            matrix = confusion[field].setdefault(expected[field], {})
            matrix[predicted] = matrix.get(predicted, 0) + 1
            rows.append({"image": name, "kind": "state", "item": field,
                         "expected": expected[field], "predicted": actual, "outcome": outcome})
            exact = exact and outcome == "matched"
        exact_images += int(exact)
    return {"model": document["model"], "scope": "user_reviewed_development_states_not_safety_accuracy",
            "annotation_version": annotations["schema_version"], "total_images": len(predictions),
            "scored_fields": list(fields), "omitted_fields": ["visibility"] if omitted else [],
            "identity_verified_count": sum(p.get("image_sha256") == references[image_name(p["image"])]["image_sha256"] for p in predictions),
            "pipeline_success_count": sum(bool(p.get("pipeline_success")) for p in predictions),
            "exact_images": exact_images, "field_counts": counts, "known_reference_field_counts": known_counts,
            "unknown_reference": unknown_reference, "confusion": confusion,
            "boundary_images": [20, 31], "rows": rows,
            "limitations": ["요청한 개발용 영상상 상태 비교이며 RAG·실제 카메라·물리적 통과·주행 안전 검증은 포함하지 않습니다.",
                            "정답 unknown은 별도로 집계하며 이력의 대안을 복수 정답으로 인정하지 않습니다."]}


def main():
    """비교용 JSON·CSV를 추론 결과와 별도 파일로 저장한다."""
    parser = argparse.ArgumentParser(description="시멘틱 개발용 정답 비교")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=Path("data/representative_annotations.json"))
    parser.add_argument("--include-conditional", action="store_true")
    parser.add_argument("--evaluation-scope", choices=("all", "representative", "stress"), default="all",
                        help="all은 기존 동작을 유지하며 representative/stress는 주석의 평가 그룹만 채점합니다.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    document = json.loads(args.predictions.read_text(encoding="utf-8-sig"))
    annotations = json.loads(args.annotations.read_text(encoding="utf-8-sig"))
    report = compare_results(document, annotations, args.include_conditional, args.evaluation_scope)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report["source_predictions"] = str(args.predictions)
    report["source_annotations"] = str(args.annotations)
    (args.output_dir / "review.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "review.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image", "kind", "item", "expected", "predicted", "outcome"])
        writer.writeheader(); writer.writerows(report["rows"])
        writer.writerows(report.get("raw_state_diagnostics", {}).get("rows", []))
    print(json.dumps({key: value for key, value in report.items() if key not in (
        "rows", "missing_required_categories", "limitations", "raw_state_diagnostics")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
