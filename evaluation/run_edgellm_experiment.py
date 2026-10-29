"""기존 Edge-LLM 엔진의 출력·정밀도 조건을 반복 비교하고 별도 GPU 추적을 집계한다."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import sqlite3
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.evaluate_results import compare_results, compare_state_references

CONDITIONS = (("fp16_json", "fp16", "json"), ("fp16_values", "fp16", "values"),
              ("awq_json", "int4_awq", "json"), ("awq_values", "int4_awq", "values"))
KEYED_CONDITIONS = (("fp16_json", "fp16", "json"), ("fp16_keyed", "fp16", "keyed"),
                    ("awq_json", "int4_awq", "json"), ("awq_keyed", "int4_awq", "keyed"))
KEYED_CODE_CONDITIONS = (("fp16_json", "fp16", "json"), ("fp16_keyed", "fp16", "keyed"),
                        ("fp16_keyed_codes", "fp16", "keyed_codes"), ("awq_json", "int4_awq", "json"),
                        ("awq_keyed", "int4_awq", "keyed"), ("awq_keyed_codes", "int4_awq", "keyed_codes"))
FOCUSED_CONDITIONS = (("fp16_json", "fp16", "json"), ("awq_json", "int4_awq", "json"),
                      ("awq_keyed", "int4_awq", "keyed"))
SINGLE_TOKEN_CONDITIONS = (("fp16_single_token", "fp16", "single_token"),
                           ("awq_single_token", "int4_awq", "single_token"))
PATH_WORD_CONDITIONS = (("fp16_path_word", "fp16", "path_word"),
                        ("awq_path_word", "int4_awq", "path_word"))


def save_json(path, document):
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def distribution(values):
    values = sorted(values)
    return {"count": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "p95": values[math.ceil(len(values) * .95) - 1], "min": values[0], "max": values[-1]}


def command_for(precision, encoding, folder, path_assessment="legacy", image_manifest="data/representative_images.json", prompt_variant="original", omit_visibility=False):
    """출력 표현을 제외한 엔진·입력·샘플링 설정은 선택한 조건들에서 고정한다."""
    command = [sys.executable, "scripts/test_edgellm.py", "--image-manifest", str(image_manifest),
               "--precision", precision, "--output-format", encoding, "--profile-stages",
               "--max-image-tokens", "768", "--max-new-tokens", "128", "--output-dir", str(folder),
               "--path-assessment", path_assessment, "--prompt-variant", prompt_variant]
    if precision == "int4_awq":
        command += ["--checkpoint", "models/qwen3vl2b_int4_awq_128"]
    if encoding == "json":
        command += ["--constrain-json", "--minified-json"]
    if omit_visibility:
        command += ["--omit-visibility"]
    return command


def profile_stages(path, predictions):
    """CUDA launch 상관 ID로 GPU 구간을 연결하고 초기 엔진 준비 작업은 제외한다.

    GPU span은 최초 커널 시작~마지막 커널 종료이며 decode의 CPU 대기도 섞인다.
    병렬 커널 시간을 합산하거나 이를 전체 wall-clock 분해라고 주장하지 않는다.
    """
    with sqlite3.connect(path) as db:
        nvtx = db.execute("SELECT n.start,n.end,n.globalTid,coalesce(n.text,s.value) "
                          "FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId "
                          "WHERE n.end IS NOT NULL ORDER BY n.start").fetchall()
        enqueues = [row for row in nvtx if row[3] == "ExecutionContext::enqueueV3"]
        classified = []
        for start, end, thread, _ in enqueues:
            children = [text for a, b, tid, text in nvtx
                        if tid == thread and start <= a <= b <= end and text]
            kind = "vision" if any("vit_attention" in text for text in children) else (
                "prefill" if any(text.startswith("attention_") for text in children) else "unclassified")
            classified.append((start, end, thread, kind))
        vision = [row for row in classified if row[3] == "vision"]
        if len(vision) != len(predictions):
            raise ValueError(f"시각 인코더 구간 {len(vision)}개와 요청 {len(predictions)}개가 다릅니다.")
        kernels = db.execute("SELECT k.start,k.end,r.start,r.globalTid,s.value "
                             "FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                             "JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON k.correlationId=r.correlationId "
                             "JOIN StringIds s ON s.id=r.nameId").fetchall()
        rows = []
        for index, (start, end, thread, _) in enumerate(vision):
            boundary = vision[index + 1][0] if index + 1 < len(vision) else 2**63 - 1
            prefill = [row for row in classified if row[3] == "prefill" and end <= row[0] < boundary]
            if len(prefill) != 1:
                raise ValueError("단일 요청의 prefill 구간을 유일하게 연결할 수 없습니다.")
            pstart, pend, pthread, _ = prefill[0]
            row = {"image": predictions[index]["image"], "generated_tokens": predictions[index]["generated_tokens"]}
            selected = {
                "vision": [(a, b) for a, b, host, tid, _ in kernels if tid == thread and start <= host <= end],
                "prefill": [(a, b) for a, b, host, tid, _ in kernels if tid == pthread and pstart <= host <= pend],
                "decode": [(a, b) for a, b, host, tid, name in kernels
                           if tid == thread and pend <= host < boundary and name.startswith("cudaGraphLaunch")],
            }
            for stage, intervals in selected.items():
                if not intervals:
                    raise ValueError(f"{stage}의 GPU 커널을 연결할 수 없습니다.")
                row[stage + "_gpu_span_ms"] = (max(b for _, b in intervals) - min(a for a, _ in intervals)) / 1e6
            rows.append(row)
    return rows


def summarize(output, passes, conditions=CONDITIONS, baseline_root=None, annotations_path=None):
    """독립 프로세스 회차별로 채점하고 동일 이미지 캐시 반복을 속도에 넣지 않는다."""
    annotations = json.loads((annotations_path or ROOT / "data/representative_annotations.json").read_text(encoding="utf-8"))
    if all(c[2] in ("single_token", "path_word") for c in conditions):
        return summarize_single_token(output, passes, conditions, annotations, baseline_root)
    if annotations.get("images") and "expected_states" in annotations["images"][0]:
        return summarize_state_references(output, passes, conditions, annotations, baseline_root)
    reports, csv_rows, documents = {}, [], []
    for name, _, _ in conditions:
        representative, all_predictions, scores, path_scores = [], [], [], []
        for index in range(1, passes + 1):
            folder = output / f"{name}_{index}"
            document = json.loads((folder / "predictions.json").read_text(encoding="utf-8"))
            documents.append(document)
            review = compare_results(document, annotations, evaluation_scope="representative",
                                     include_conditional=document.get("path_assessment") == "visible_scene")
            save_json(folder / "review.json", review)
            all_predictions.extend(document["predictions"])
            chosen = {row["image"] for row in review["raw_state_diagnostics"]["rows"]}
            representative.extend(item for item in document["predictions"] if Path(item["image"]).name in chosen)
            counts = review["raw_state_diagnostics"]["counts"]
            fields = ("person_presence", "equipment_presence", "visibility_degraded")
            scores.append({key: sum(counts[field][key] for field in fields)
                           for key in ("matched", "mismatched", "prediction_unknown", "prediction_failed", "identity_unverified")})
            path_scores.append({field: counts[field] for field in (
                "path_blocked_suspected", "path_visibility_unavailable")})
        report = {
            "latency_seconds": distribution([p["latency_seconds"] for p in representative]),
            "within_1s": sum(p["latency_seconds"] <= 1 for p in representative),
            "generated_tokens": distribution([p["generated_tokens"] for p in representative]),
            "prompt_tokens": distribution([p["prompt_tokens"] for p in representative]),
            "per_pass_scores": scores, "pipeline_success": sum(p["pipeline_success"] for p in all_predictions),
            "per_pass_path_scores": path_scores,
            "path_response_counts": dict(Counter(p["structured_result"]["path"] for p in representative
                                                  if p["pipeline_success"])),
            "total_requests": len(all_predictions),
            "cached_image_requests": sum(p["encoder_cache_possible"] for p in all_predictions),
            "host_stage_means_ms": {field: statistics.mean(p[field] for p in representative)
                                    for field in ("input_prepare_ms", "request_prepare_ms", "native_request_ms",
                                                  "response_finalize_ms", "postprocess_latency_ms")},
        }
        for index, p in enumerate(all_predictions):
            state_json = json.dumps({key: p["structured_result"][key]
                                     for key in ("people", "equipment", "visibility", "path")},
                                    separators=(",", ":")) if p["pipeline_success"] else None
            csv_rows.append({"condition": name, "pass": index // 12 + 1, "image": Path(p["image"]).name,
                             "response": p["response"], "program_state_json": state_json,
                             "latency_seconds": p["latency_seconds"],
                             "generated_tokens": p["generated_tokens"], "pipeline_success": p["pipeline_success"]})
        reports[name] = report
        print(name, json.dumps(report, ensure_ascii=False), flush=True)
    definitions = {d["prompt"].split("\n", 1)[1].removesuffix("\nUse minified JSON without spaces.")
                   for d in documents}
    by_image = {}
    by_condition = {}
    for document in documents:
        key = (document["precision"], document["response_encoding"])
        by_condition.setdefault(key, []).append([p["response"] for p in document["predictions"]])
        for prediction in document["predictions"]:
            by_image.setdefault(Path(prediction["image"]).name, set()).add(prediction["image_sha256"])
    before = json.loads((output / "sources_before.json").read_text(encoding="utf-8"))
    after = json.loads((output / "sources_after.json").read_text(encoding="utf-8"))
    checks = {"same_state_definitions": len(definitions) == 1,
              "same_image_hashes": all(len(v) == 1 for v in by_image.values()),
              "sources_unchanged": before == after,
              "same_engine_per_precision": all(len({d["bundle_dir"] for d in documents
                                                     if d["precision"] == precision}) == 1
                                               for precision in ("fp16", "int4_awq")),
              "stable_responses_per_condition": all(all(v == rows[0] for v in rows) for rows in by_condition.values())}
    gpu_means = None
    if (output / "gpu_profiles.json").is_file():
        profiles = json.loads((output / "gpu_profiles.json").read_text(encoding="utf-8"))
        representative_names = {Path(p["file"]).name for p in annotations["images"]
                                if p.get("evaluation_group", "representative") == "representative"}
        gpu_means = {name: {key: statistics.mean(row[key] for row in rows
                                               if Path(row["image"]).name in representative_names)
                            for key in ("vision_gpu_span_ms", "prefill_gpu_span_ms", "decode_gpu_span_ms")}
                     for name, rows in profiles.items()}
    baseline_comparison = None
    if baseline_root is not None:
        # 과거 실측을 재실행한 값처럼 표시하지 않고 비교 출처와 조건 검사를 남긴다.
        baseline = json.loads((baseline_root / "summary.json").read_text(encoding="utf-8"))
        baseline_comparison = {"baseline_root": str(baseline_root), "baseline_rerun": False,
                               "conditions": {}, "verification": {}}
        for name, _, _ in conditions:
            old = baseline["conditions"][name]
            new = reports[name]
            before_doc = json.loads((baseline_root / f"{name}_1/predictions.json").read_text(encoding="utf-8"))
            after_doc = json.loads((output / f"{name}_1/predictions.json").read_text(encoding="utf-8"))
            unchanged = ("model_id", "revision", "runtime", "precision", "quant_config", "max_image_tokens",
                         "max_new_tokens", "response_encoding", "constrain_json", "minified_json", "bundle_dir")
            before_def = before_doc["prompt"].split("\n", 1)[1].split("No driving view or path region", 1)[0]
            after_def = after_doc["prompt"].split("\n", 1)[1].split("path: assess whether", 1)[0]
            baseline_checks = {"same_model_engine_and_generation_limits": all(before_doc.get(k) == after_doc.get(k) for k in unchanged),
                      "same_nonpath_definitions": before_def.strip() == after_def.strip(),
                      "same_images_and_order": [(Path(p["image"]).name, p["image_sha256"]) for p in before_doc["predictions"]]
                                               == [(Path(p["image"]).name, p["image_sha256"]) for p in after_doc["predictions"]]}
            baseline_comparison["verification"][name] = baseline_checks
            baseline_comparison["conditions"][name] = {
                "before_mean_seconds": old["latency_seconds"]["mean"],
                "after_mean_seconds": new["latency_seconds"]["mean"],
                "mean_change_seconds": new["latency_seconds"]["mean"] - old["latency_seconds"]["mean"],
                "before_p95_seconds": old["latency_seconds"]["p95"],
                "after_p95_seconds": new["latency_seconds"]["p95"],
                "before_scores": old["per_pass_scores"], "after_scores": new["per_pass_scores"],
            }
    save_json(output / "summary.json", {"scope": "development_reference_not_final_accuracy",
              "rag_enabled": False, "forward_view": documents[0]["forward_view"],
              "path_assessment": sorted({d.get("path_assessment", "legacy") for d in documents}),
              "conditions": reports, "baseline_comparison": baseline_comparison,
              "verification": checks, "separate_nsight_gpu_means_ms": gpu_means,
              "gpu_timing_note": "별도 추적의 GPU 최초 커널~마지막 커널 span. decode CPU 대기 포함. 일반 지연과 합산하지 않음.",
              "timing_note": "모델 준비·저장·RAG 제외. 첫 고유 이미지의 문법 컴파일 포함. Nsight는 별도 실행."})
    with (output / "all_responses.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)


def summarize_state_references(output, passes, conditions, annotations, baseline_root=None):
    """이미지 수를 고정하지 않고 사용자 확인 정답을 독립 프로세스 실측과 비교한다."""
    reports, csv_rows, documents = {}, [], []
    fields = ("people", "equipment", "visibility", "path")
    references = {Path(r["file"]).name: r for r in annotations["images"]}
    for name, _, _ in conditions:
        predictions, pass_scores = [], []
        for index in range(1, passes + 1):
            folder = output / f"{name}_{index}"
            document = json.loads((folder / "predictions.json").read_text(encoding="utf-8"))
            fields = ("people", "equipment", "path") if document.get("omit_visibility", False) else ("people", "equipment", "visibility", "path")
            review = compare_results(document, annotations)
            save_json(folder / "review.json", review)
            with (folder / "review.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(review["rows"][0]))
                writer.writeheader()
                writer.writerows(review["rows"])
            documents.append(document)
            predictions.extend(document["predictions"])
            pass_scores.append({key: review[key] for key in ("field_counts", "known_reference_field_counts",
                               "unknown_reference", "confusion", "exact_images", "pipeline_success_count", "identity_verified_count")})
            for p in document["predictions"]:
                reference = references[Path(p["image"]).name]
                states = {f: p["structured_result"][f] for f in fields} if p.get("pipeline_success") else None
                csv_rows.append({"condition": name, "pass": index, "number": reference["number"],
                                 "image": Path(p["image"]).name, "response": p["response"],
                                 "expected_state_json": json.dumps({f: reference["expected_states"][f] for f in fields}, separators=(",", ":")),
                                 "program_state_json": json.dumps(states, separators=(",", ":")) if states else None,
                                 "latency_seconds": p["latency_seconds"], "generated_tokens": p.get("generated_tokens"),
                                 "pipeline_success": p.get("pipeline_success", False)})
        successful = [p for p in predictions if p.get("pipeline_success")]
        reports[name] = {"total_requests": len(predictions), "pipeline_success": len(successful),
                         "latency_seconds": distribution([p["latency_seconds"] for p in predictions]),
                         "within_1s": sum(p["latency_seconds"] <= 1 and p.get("pipeline_success", False) for p in predictions),
                         "cached_image_requests": sum(p["encoder_cache_possible"] for p in predictions),
                         "per_pass_scores": pass_scores,
                         "generated_tokens": distribution([p["generated_tokens"] for p in successful]) if successful else None,
                         "prompt_tokens": distribution([p["prompt_tokens"] for p in successful]) if successful else None,
                         "path_response_counts": dict(Counter(p["structured_result"]["path"] for p in successful)),
                         "host_stage_means_ms": {f: statistics.mean(p[f] for p in successful if f in p)
                            for f in ("input_prepare_ms", "request_prepare_ms", "native_request_ms",
                                      "response_finalize_ms", "postprocess_latency_ms") if any(f in p for p in successful)}}
        print(name, json.dumps({k: v for k, v in reports[name].items() if k != "per_pass_scores"}), flush=True)
    before = json.loads((output / "sources_before.json").read_text(encoding="utf-8"))
    after = json.loads((output / "sources_after.json").read_text(encoding="utf-8"))
    expected = [(Path(r["file"]).name, r["image_sha256"]) for r in annotations["images"]]
    state_definitions = {d["prompt"].split("\n", 1)[1].removesuffix("\nUse minified JSON without spaces.") for d in documents}
    stable = {}
    for name, precision, encoding in conditions:
        responses = [[p["response"] for p in d["predictions"]] for d in documents
                     if d["precision"] == precision and d["response_encoding"] == encoding]
        stable[name] = all(r == responses[0] for r in responses)
    settings = ("model_id", "revision", "runtime", "max_image_tokens", "max_new_tokens", "path_assessment", "profile_stages", "forward_view", "prompt_variant", "omit_visibility")
    verification = {"same_state_definitions": len(state_definitions) == 1,
                    "same_common_settings": all(all(d.get(k) == documents[0].get(k) for k in settings) for d in documents),
                    "same_images_hashes_and_order": all([(Path(p["image"]).name, p.get("image_sha256")) for p in d["predictions"]] == expected for d in documents),
                    "sources_and_annotations_unchanged": before == after,
                    "no_repeated_media_cache": all(not p["encoder_cache_possible"] for d in documents for p in d["predictions"]),
                    "same_engine_per_precision": all(len({d["bundle_dir"] for d in documents if d["precision"] == precision}) == 1 for precision in {c[1] for c in conditions})}
    baseline_comparison = None
    if baseline_root is not None:
        # 직전 원본 실측을 재사용하며 원본을 다시 실행한 것처럼 표시하지 않는다.
        baseline = json.loads((baseline_root / "summary.json").read_text(encoding="utf-8"))
        baseline_sources = json.loads((baseline_root / "sources_before.json").read_text(encoding="utf-8"))
        baseline_comparison = {"baseline_root": str(baseline_root), "baseline_rerun": False,
                               "verification": {}, "conditions": {}}
        for name, precision, encoding in conditions:
            old = baseline["conditions"][name]
            previous = json.loads((baseline_root / f"{name}_1/predictions.json").read_text(encoding="utf-8"))
            current = next(d for d in documents if d["precision"] == precision and d["response_encoding"] == encoding)
            omitted = bool(current.get("omit_visibility", False))
            keys = ("model_id", "revision", "runtime", "precision", "quant_config", "max_image_tokens", "max_new_tokens",
                    "response_encoding", "guided_decoding", "constrain_json", "minified_json", "bundle_dir",
                    "path_assessment", "forward_view", "requested_forward_view", "profile_stages", "rag_enabled")
            unchanged_prompt_parts = lambda text: (text.split("equipment:", 1)[0],
                text.split("visibility:", 1)[1].split("path:", 1)[0])
            baseline_comparison["verification"][name] = {
                "same_nonprompt_settings_and_engine": all(previous.get(k) == current.get(k) for k in keys),
                "same_people_visibility_and_output_header": not omitted and unchanged_prompt_parts(previous["prompt"]) == unchanged_prompt_parts(current["prompt"]),
                "same_images_hashes_and_order": [(Path(p["image"]).name, p["image_sha256"]) for p in previous["predictions"]] == expected,
                "same_annotations_and_manifest": all(before.get(k) == v for k, v in baseline_sources.items()
                    if k in ("data/evaluation50/annotations_draft.json", "data/evaluation50/manifest.json")),
                "same_number_of_passes": len(old["per_pass_scores"]) == passes}
            common_scores = None
            if omitted:
                # 생략한 시야의 기존 점수까지 합치면 서로 다른 분모를 비교하게 된다.
                common_fields = ("people", "equipment", "path")
                common_scores = []
                for index in range(1, passes + 1):
                    previous_pass = json.loads((baseline_root / f"{name}_{index}/predictions.json").read_text(encoding="utf-8"))
                    common = compare_state_references(previous_pass, annotations, common_fields)
                    common_scores.append({key: common[key] for key in (
                        "field_counts", "known_reference_field_counts", "unknown_reference", "confusion", "exact_images")})
                from scripts.test_edgellm import output_settings
                def common_definitions(text):
                    return (text.split("people:", 1)[1].split("\n", 1)[0],
                            text.split("equipment:", 1)[1].split("\n", 1)[0],
                            text.split("path:", 1)[1].removesuffix("\nUse minified JSON without spaces."))
                expected_prompt, expected_guide = output_settings(current["forward_view"], encoding,
                    current["constrain_json"], current["minified_json"], current["path_assessment"],
                    current.get("prompt_variant", "original"), True)
                checks = baseline_comparison["verification"][name]
                checks.pop("same_people_visibility_and_output_header")
                checks["same_nonprompt_settings_and_engine"] = all(previous.get(k) == current.get(k) for k in keys if k != "guided_decoding")
                checks["same_common_field_definitions"] = common_definitions(previous["prompt"]) == common_definitions(current["prompt"])
                checks["expected_three_field_prompt_and_grammar"] = current["prompt"] == expected_prompt and current["guided_decoding"] == list(expected_guide)
                checks["only_visibility_omitted"] = not previous.get("omit_visibility", False) and "visibility:" not in current["prompt"]
            baseline_comparison["conditions"][name] = {
                "before_mean_seconds": old["latency_seconds"]["mean"], "after_mean_seconds": reports[name]["latency_seconds"]["mean"],
                "mean_change_seconds": reports[name]["latency_seconds"]["mean"] - old["latency_seconds"]["mean"],
                "before_p95_seconds": old["latency_seconds"]["p95"], "after_p95_seconds": reports[name]["latency_seconds"]["p95"],
                "before_per_pass_scores": old["per_pass_scores"], "before_within_1s": old["within_1s"],
                "before_prompt_variant": previous.get("prompt_variant", "original"), "after_prompt_variant": current.get("prompt_variant", "original")}
            if common_scores is not None:
                baseline_comparison["conditions"][name]["before_common_field_per_pass_scores"] = common_scores
    save_json(output / "summary.json", {"scope": "user_reviewed_development_states_not_safety_accuracy",
              "rag_enabled": False, "conditions": reports, "verification": verification,
              "stable_responses_per_condition": stable,
              "baseline_comparison": baseline_comparison,
              "scored_fields": list(fields), "omit_visibility": bool(documents[0].get("omit_visibility", False)),
              "timing_note": "이미지 읽기·인코딩·GPU 추론·파싱·내부 이벤트 변환 포함. 모델 준비·저장·RAG·IPC/ACS 제외. 첫 요청 포함.",
              "scoring_note": f"회차당 {len(annotations['images'])}장×{len(fields)}상태. 정답 unknown은 별도 집계. 같은 이미지를 {passes}회 반복한 것이며 독립 촬영 장면 수를 늘린 것이 아님."})
    with (output / "all_responses.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)


def summarize_single_token(output, passes, conditions, annotations, baseline_root):
    """단일 경로 진단을 기존 세 상태 출력과 비교하되 전체 시멘틱 정확도로 채점하지 않는다."""
    reports, documents, rows = {}, [], []
    word_output = all(c[2] == "path_word" for c in conditions)
    first_document = json.loads((output / f"{conditions[0][0]}_1/predictions.json").read_text(encoding="utf-8"))
    path_only_revision = word_output and first_document.get("prompt_variant") in ("path_only_v1", "path_lower50_v1")
    lower50_revision = path_only_revision and first_document.get("prompt_variant") == "path_lower50_v1"
    aux_removed_revision = word_output and first_document.get("prompt_variant") == "path_no_aux_v1"
    expected = [(Path(r["file"]).name, r["image_sha256"]) for r in annotations["images"]]
    references = {Path(r["file"]).name: r for r in annotations["images"]}
    baseline = json.loads((baseline_root / "summary.json").read_text(encoding="utf-8")) if baseline_root else None
    comparison, checks = {}, {}
    settings = ("model_id", "revision", "runtime", "precision", "quant_config", "max_image_tokens",
                "max_new_tokens", "bundle_dir", "path_assessment", "forward_view", "requested_forward_view",
                "profile_stages", "prompt_variant", "omit_visibility", "rag_enabled")
    for name, precision, _ in conditions:
        predictions, scores, responses = [], [], []
        for index in range(1, passes + 1):
            document = json.loads((output / f"{name}_{index}/predictions.json").read_text(encoding="utf-8"))
            if document.get("setup_error") or len(document["predictions"]) != len(expected):
                raise ValueError("단일 경로 진단이 전체 이미지 실행을 완료하지 못했습니다.")
            if [(Path(p["image"]).name, p.get("image_sha256")) for p in document["predictions"]] != expected:
                raise ValueError("단일 경로 진단의 이미지 순서 또는 해시가 다릅니다.")
            documents.append(document)
            predictions.extend(document["predictions"])
            responses.append([p["response"] for p in document["predictions"]])
            confusion, matched = {}, 0
            for p in document["predictions"]:
                reference = references[Path(p["image"]).name]
                truth = reference["expected_states"]["path"]
                predicted = p.get("classification_result", {}).get("path", "failed")
                confusion.setdefault(truth, {}).setdefault(predicted, 0)
                confusion[truth][predicted] += 1
                matched += truth == predicted and p.get("classification_success", False)
                rows.append({"condition": name, "pass": index, "number": reference["number"],
                             "image": Path(p["image"]).name, "response": p["response"],
                             "expected_path": truth, "predicted_path": predicted,
                             "classification_success": p.get("classification_success", False),
                             "latency_seconds": p["latency_seconds"],
                             "inference_latency_seconds": p.get("inference_latency_seconds"),
                             "generated_tokens": p.get("generated_tokens"), "classification_tokens": p.get("classification_tokens"),
                             "termination_tokens": p.get("termination_tokens"), "prompt_tokens": p.get("prompt_tokens")})
            scores.append({"matched": matched, "total": len(expected), "confusion": confusion})
        successful = [p for p in predictions if p.get("classification_success")]
        reports[name] = {"total_requests": len(predictions), "classification_success": len(successful),
                         "latency_seconds": distribution([p["latency_seconds"] for p in predictions]),
                         "inference_latency_seconds": distribution([p["inference_latency_seconds"] for p in successful]) if successful else None,
                         "within_1s": sum(p["latency_seconds"] <= 1 for p in successful),
                         "single_token_verified": sum(p.get("single_token_verified", False) for p in predictions),
                         "generated_tokens": distribution([p["generated_tokens"] for p in successful]) if successful else None,
                         "classification_tokens": distribution([p["classification_tokens"] for p in successful]) if successful else None,
                         "termination_tokens": distribution([p["termination_tokens"] for p in successful]) if successful else None,
                         "prompt_tokens": distribution([p["prompt_tokens"] for p in successful]) if successful else None,
                         "cached_image_requests": sum(p["encoder_cache_possible"] for p in predictions),
                         "response_counts": dict(Counter(p["response"] for p in predictions)),
                         "per_pass_path_scores": scores,
                         "stable_responses": all(r == responses[0] for r in responses),
                         "host_stage_means_ms": {f: statistics.mean(p[f] for p in successful if f in p)
                            for f in ("input_prepare_ms", "request_prepare_ms", "native_request_ms",
                                      "response_finalize_ms", "postprocess_latency_ms") if any(f in p for p in successful)}}
        comparison[name] = {}
        if baseline:
            baseline_names = (name,) if path_only_revision or aux_removed_revision else (("fp16_single_token",) if precision == "fp16" else ("awq_single_token",)) if word_output else (
                ("fp16_json",) if precision == "fp16" else ("awq_json", "awq_keyed"))
            for old_name in baseline_names:
                previous = json.loads((baseline_root / f"{old_name}_1/predictions.json").read_text(encoding="utf-8"))
                current_documents = [d for d in documents if d["precision"] == precision]
                old = baseline["conditions"][old_name]
                old_scores = old["per_pass_path_scores"] if word_output else old["per_pass_scores"]
                same = {
                    "same_nonoutput_settings_and_engine": all(all(previous.get(k) == d.get(k) for k in settings) for d in current_documents),
                    "same_common_definitions": all(previous["prompt"].split("\n", 1)[1].removesuffix("\nUse minified JSON without spaces.") == d["prompt"].split("\n", 1)[1] for d in current_documents),
                    "same_images_hashes_and_order": [(Path(p["image"]).name, p["image_sha256"]) for p in previous["predictions"]] == expected,
                    "same_number_of_passes": len(old_scores) == passes,
                }
                if word_output:
                    same["same_power_profile_as_baseline"] = json.loads((baseline_root / "environment_before.json").read_text(encoding="utf-8")) == json.loads((output / "environment_before.json").read_text(encoding="utf-8"))
                if path_only_revision or aux_removed_revision:
                    # 버전별 허용 입력 차이 외에는 출력 지시·문법·실행 조건이 같아야 한다.
                    same.pop("same_common_definitions")
                    same["same_nonoutput_settings_and_engine"] = all(all(previous.get(k) == d.get(k) for k in settings if k != "prompt_variant") for d in current_documents)
                    same["same_output_encoding_and_grammar"] = all(all(previous.get(k) == d.get(k) for k in (
                        "response_encoding", "guided_decoding", "constrain_json", "minified_json", "semantic_profile")) for d in current_documents)
                    if aux_removed_revision:
                        # 경로·출력 헤더는 바꾸지 않고 사람·장비 정의 두 줄만 제거해야 한다.
                        expected_reduced_prompt = previous["prompt"].split("\n", 1)[0] + "\npath:" + previous["prompt"].split("\npath:", 1)[1]
                        same["only_people_equipment_definitions_removed"] = previous.get("prompt_variant") == "original" and all(
                            d["prompt"] == expected_reduced_prompt for d in current_documents)
                    else:
                        same["only_path_definition_changed"] = previous.get("prompt_variant") == ("path_only_v1" if lower50_revision else "original") and all(
                            previous["prompt"].split("path:", 1)[0] == d["prompt"].split("path:", 1)[0] and
                            previous["prompt"].split("path:", 1)[1] != d["prompt"].split("path:", 1)[1]
                            for d in current_documents)
                    if lower50_revision:
                        from src.semantic import PATH_LOWER50_FOCUS_INSTRUCTION
                        same["only_lower50_sentence_added"] = all(
                            d["prompt"] == previous["prompt"] + PATH_LOWER50_FOCUS_INSTRUCTION
                            for d in current_documents)
                checks[old_name] = same
                new = reports[name]
                comparison[name][old_name] = {
                    "before_latency_seconds": old["latency_seconds"],
                    "after_latency_seconds": new["latency_seconds"],
                    "mean_reduction_percent": 100 * (1 - new["latency_seconds"]["mean"] / old["latency_seconds"]["mean"]),
                    "before_within_1s": old["within_1s"], "after_within_1s": new["within_1s"],
                    "before_generated_tokens": old["generated_tokens"],
                    "before_prompt_tokens": old["prompt_tokens"],
                    "before_postprocess_mean_ms": old["host_stage_means_ms"]["postprocess_latency_ms"],
                    "before_path_scores": [s["confusion"] if word_output else s["confusion"]["path"] for s in old_scores]}
                if word_output:
                    comparison[name][old_name]["before_classification_tokens"] = old["classification_tokens"]
                if path_only_revision or aux_removed_revision:
                    comparison[name][old_name].update(before_prompt_variant=previous.get("prompt_variant"), after_prompt_variant=first_document["prompt_variant"])
        print(name, json.dumps({k: v for k, v in reports[name].items() if k != "per_pass_path_scores"}), flush=True)
    before = json.loads((output / "sources_before.json").read_text(encoding="utf-8"))
    after = json.loads((output / "sources_after.json").read_text(encoding="utf-8"))
    power_before = json.loads((output / "environment_before.json").read_text(encoding="utf-8"))
    power_after = json.loads((output / "environment_after.json").read_text(encoding="utf-8"))
    verification = {
        "sources_and_annotations_unchanged": before == after,
        "same_power_profile": power_before == power_after,
        "same_engine_per_precision": all(len({d["bundle_dir"] for d in documents if d["precision"] == c[1]}) == 1 for c in conditions),
        "no_repeated_media_cache": all(not p["encoder_cache_possible"] for d in documents for p in d["predictions"]),
        "only_single_path_output_no_semantic_or_events": all("structured_result" not in p and "semantic_success" not in p and "pipeline_success" not in p for d in documents for p in d["predictions"]),
        "all_requests_exactly_one_token": all(p.get("single_token_verified", False) for d in documents for p in d["predictions"]),
        "same_classification_prompt_and_grammar": all(d["prompt"] == documents[0]["prompt"] and d["guided_decoding"] == ["regex", "[CBXU]"] for d in documents)}
    if word_output:
        from scripts.test_edgellm import output_settings
        expected_prompt, expected_guide = output_settings(True, "path_word", path_assessment="visible_scene",
            prompt_variant=first_document.get("prompt_variant", "original"), omit_visibility=True)
        verification.pop("all_requests_exactly_one_token")
        verification["classification_token_counts_verified"] = all(
            p.get("classification_tokens", 0) > 0 and p.get("termination_tokens", 0) in (0, 1) and
            p["classification_tokens"] + p["termination_tokens"] == p["generated_tokens"]
            for d in documents for p in d["predictions"])
        verification["same_classification_prompt_and_grammar"] = all(d["prompt"] == expected_prompt and d["guided_decoding"] == list(expected_guide) for d in documents)
    if not all(verification.values()) or any(not all(c.values()) for c in checks.values()):
        raise ValueError("단일 경로 진단의 조건 동일성 검사가 실패했습니다.")
    save_json(output / "summary.json", {"scope": "single_path_aux_definition_ablation_not_full_semantic_or_events" if aux_removed_revision else "single_path_prompt_revision_not_full_semantic_or_events" if path_only_revision else "single_path_word_vs_code_not_full_semantic_or_events" if word_output else "single_path_token_speed_diagnostic_not_full_semantic_or_events",
              "rag_enabled": False, "conditions": reports, "verification": verification,
              "baseline_comparison": {"baseline_root": str(baseline_root) if baseline_root else None,
                                      "baseline_rerun": False, "verification": checks, "conditions": comparison},
              "timing_note": "이미지 읽기·입력 구성·GPU 추론·단일 경로 출력 검증 포함. AI Event·RAG·IPC·모델 준비·저장 제외. 첫 요청 포함.",
              "comparison_note": "원본 경로 단어 프롬프트에서 사람·장비 정의 두 줄만 제거. 경로 본문·출력 헤더·문법·파서 불변. 기존 결과는 과거 실측 재사용." if aux_removed_revision else "경로 판정 본문만 수정하고 출력 헤더·문법·파서·사람/장비 정의를 유지. 기존 결과는 과거 실측 재사용." if path_only_revision else "판정 본문은 유지하되 출력 헤더·문법·파서를 변경. 입력 토큰 차이도 포함하며 순수 decode만의 효과가 아님. 기존 결과는 과거 실측 재사용."})
    with (output / "all_responses.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--phase", choices=("run", "profile", "summarize"), default="run")
    parser.add_argument("--comparison", choices=("values", "keyed", "keyed_codes", "focused", "single_token", "path_word"), default="values",
                        help="JSON과 비교할 출력 표현. 기존 네 상태값 비교가 기본값입니다.")
    parser.add_argument("--nsys", default="/opt/nvidia/nsight-systems/2026.3.1/target-linux-sbsa-armv8/nsys")
    parser.add_argument("--path-assessment", choices=("legacy", "visible_scene"), default="legacy",
                        help="기존 비교 재현은 legacy, 영상상 경로 평가 비교는 visible_scene을 명시합니다.")
    parser.add_argument("--baseline-root", type=Path,
                        help="같은 출력·정밀도 조건의 기존 matrix 경로. 재실행하지 않고 실제 과거값과 비교합니다.")
    parser.add_argument("--image-manifest", type=Path, default=ROOT / "data/representative_images.json")
    parser.add_argument("--annotations", type=Path, default=ROOT / "data/representative_annotations.json")
    parser.add_argument("--prompt-variant", choices=("original", "equipment_path_v1", "path_only_v1", "path_lower50_v1", "path_no_aux_v1"), default="original")
    parser.add_argument("--omit-visibility", action="store_true")
    args = parser.parse_args()
    conditions = {"values": CONDITIONS, "keyed": KEYED_CONDITIONS,
                  "keyed_codes": KEYED_CODE_CONDITIONS, "focused": FOCUSED_CONDITIONS,
                  "single_token": SINGLE_TOKEN_CONDITIONS, "path_word": PATH_WORD_CONDITIONS}[args.comparison]
    if args.comparison in ("single_token", "path_word") and (not args.omit_visibility or args.path_assessment != "visible_scene" or
            args.prompt_variant not in (("original", "path_only_v1", "path_lower50_v1", "path_no_aux_v1") if args.comparison == "path_word" else ("original",))):
        parser.error("단일 경로 진단의 비교 방식·버전·visible_scene·--omit-visibility를 확인하세요.")
    if args.prompt_variant in ("path_only_v1", "path_lower50_v1", "path_no_aux_v1") and args.comparison != "path_word":
        parser.error("경로 단독 문구 수정은 --comparison path_word를 유지하세요.")
    if args.comparison in ("single_token", "path_word") and args.phase == "profile":
        parser.error("단일 토큰의 decode 구간은 기존 Nsight 집계와 달라 일반 측정만 지원합니다.")
    if args.omit_visibility and any(c[2] not in ("json", "keyed", "single_token", "path_word") for c in conditions):
        parser.error("시야 생략 비교는 focused 또는 keyed 조건을 사용하세요.")
    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    manifest = json.loads(args.image_manifest.read_text(encoding="utf-8"))
    if annotations.get("images") and "expected_states" in annotations["images"][0]:
        if not annotations.get("approved_for_development_state_comparison") or not annotations.get("approved_for_evaluation"):
            parser.error("새 상태 정답은 사용자 검토 완료 후 실행하세요.")
        if args.path_assessment != "visible_scene":
            parser.error("새 상태 비교는 visible_scene을 사용하세요.")
        if args.baseline_root:
            previous = json.loads((args.baseline_root / "sources_before.json").read_text(encoding="utf-8"))
            for source in (args.annotations.resolve(), args.image_manifest.resolve()):
                key = source.relative_to(ROOT).as_posix()
                if previous.get(key) != hashlib.sha256(source.read_bytes()).hexdigest():
                    parser.error("비교 baseline의 승인 정답·이미지 목록 해시가 현재와 다릅니다.")
        actual = [(Path(r["file"]).name, hashlib.sha256((args.image_manifest.parent / r["file"]).read_bytes()).hexdigest()) for r in manifest["images"]]
        if actual != [(Path(r["file"]).name, r["image_sha256"]) for r in annotations["images"]]:
            parser.error("이미지 목록·순서·파일 해시가 정답과 일치해야 합니다.")
    output = args.output_root.resolve()
    baseline_root = args.baseline_root.resolve() if args.baseline_root else None
    if baseline_root and (not baseline_root.is_relative_to(ROOT / "results") or not (baseline_root / "summary.json").is_file()):
        parser.error("기존 비교는 프로젝트 results 아래의 완료된 matrix를 지정하세요.")
    if not output.is_relative_to(ROOT / "results") or args.passes < 1:
        parser.error("결과는 프로젝트 results 하위에 저장하고 반복 수는 양수여야 합니다.")
    sources = (ROOT / "scripts/test_edgellm.py", ROOT / "src/semantic.py", ROOT / "evaluation/evaluate_results.py",
               ROOT / "evaluation/run_edgellm_experiment.py", ROOT / "evaluation/test_semantic.py", args.annotations.resolve(), args.image_manifest.resolve())
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    if args.phase == "run":
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "sources_before.json", hashes)
        if args.comparison in ("single_token", "path_word"):
            save_json(output / "environment_before.json", {"nvpmodel": subprocess.check_output(["/usr/sbin/nvpmodel", "-q"], text=True).strip()})
        # 회차마다 조건 순서를 회전한다. 이미지 캐시는 새 프로세스에서 매번 비어 있다.
        for index in range(args.passes):
            order = conditions[index % len(conditions):] + conditions[:index % len(conditions)]
            for name, precision, encoding in order:
                command = command_for(precision, encoding, output / f"{name}_{index + 1}", args.path_assessment, args.image_manifest, args.prompt_variant, args.omit_visibility)
                print("실행:", " ".join(command), flush=True)
                with (output / f"{name}_{index + 1}.log").open("w", encoding="utf-8") as log:
                    subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        save_json(output / "sources_after.json", {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
        if args.comparison in ("single_token", "path_word"):
            save_json(output / "environment_after.json", {"nvpmodel": subprocess.check_output(["/usr/sbin/nvpmodel", "-q"], text=True).strip()})
        summarize(output, args.passes, conditions, baseline_root, args.annotations)
    elif args.phase == "summarize":
        summarize(output, args.passes, conditions, baseline_root, args.annotations)
    else:
        profiles = {}
        for name, precision, encoding in conditions:
            trace = output / (name + "_trace")
            command = [args.nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                       "--cuda-graph-trace=node", "--output=" + str(trace)]
            command += command_for(precision, encoding, output / (name + "_profile"), args.path_assessment, args.image_manifest, args.prompt_variant, args.omit_visibility)
            with (output / (name + "_profile.log")).open("w", encoding="utf-8") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run([args.nsys, "export", "--type=sqlite", "--output=" + str(trace) + ".sqlite",
                                str(trace) + ".nsys-rep"], stdout=log, stderr=subprocess.STDOUT, check=True)
            predictions = json.loads((output / (name + "_profile/predictions.json")).read_text(encoding="utf-8"))["predictions"]
            profiles[name] = profile_stages(str(trace) + ".sqlite", predictions)
            save_json(output / "gpu_profiles.json", profiles)
            print("별도 GPU 추적 완료:", name, flush=True)


if __name__ == "__main__":
    main()
