"""Q8+FA·JSON을 고정하고 정의 문구 후보를 개발/분리 검증한다.

후보는 외부 JSON에서 읽고 기존 추론·파서·평가기만 재사용한다. 8B 자동 최적화나
Fine-tuning은 아니다. 정답은 채점에만 쓰며 기본 Prompt를 자동 교체하지 않는다.
"""

import argparse
import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.semantic import build_minimal_prompt
from evaluation.evaluate_results import compare_results, image_name
from evaluation.run_speed_experiment import (
    FIELDS, OUTCOMES, digest, distribution, environment, verify_history, write_csv, write_json,
)

LOGGER = logging.getLogger("vlm.prompt")


def load_candidates(path):
    """지시·출력 형식·개발용 경로 정의는 고정하고 세 상태의 정의 문구만 받는다."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    baseline = build_minimal_prompt(True)
    heading, definitions = baseline.split("\n", 1)
    path_instruction = definitions[definitions.index("For this development test only,"):]
    candidates = [{"id": "baseline", "prompt": baseline, "origin": "existing_default"}]
    for item in data["candidates"]:
        name, definition = item["id"], item["definition"]
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name) or name in {c["id"] for c in candidates}:
            raise ValueError("후보 이름이 잘못되었거나 중복됩니다.")
        if not isinstance(definition, str) or len(definition) > 6000:
            raise ValueError("정의는 6000자 이하 문자열이어야 합니다.")
        if not definition.startswith("people:") or "\nequipment:" not in definition or "\nvisibility:" not in definition:
            raise ValueError("people/equipment/visibility 정의가 필요합니다.")
        if "path:" in definition or "For this development test only," in definition:
            raise ValueError("이동경로 정의는 후보 파일에서 변경하지 않습니다.")
        candidates.append({"id": name, "prompt": heading + "\n" + definition.strip() + " " + path_instruction,
                           "origin": data["generator"]})
    if len(candidates) < 2:
        raise ValueError("기본값 외에 비교 후보가 필요합니다.")
    return candidates


def visibility_candidates():
    """시야 지시·출력만 제거하고 사람·장비·경로 정의는 그대로 유지한다."""
    return [{"id": "baseline", "prompt": build_minimal_prompt(True), "origin": "existing_default",
             "omit_visibility": False},
            {"id": "no_visibility", "prompt": build_minimal_prompt(True, True),
             "origin": "visibility_ablation", "omit_visibility": True}]


def passes_gate(candidate, baseline):
    """일치 건수 증가만으로 미판정·사람·경로의 퇴행을 숨기지 않는다."""
    def fields_ok(c, b):
        return all(c[f]["matched"] >= b[f]["matched"] and
                   c[f]["mismatched"] <= b[f]["mismatched"] and
                   c[f]["prediction_unknown"] <= b[f]["prediction_unknown"] and
                   c[f]["unknown_reference_definite_predictions"] <= b[f]["unknown_reference_definite_predictions"]
                   for f in baseline["counts_by_field"])
    if not candidate["all_success"] or not fields_ok(candidate["counts_by_field"], baseline["counts_by_field"]):
        return False
    for field, base in baseline["conditional_path"].items():
        current = candidate["conditional_path"][field]
        if (current["matched"] < base["matched"] or current["mismatched"] > base["mismatched"] or
                current.get("prediction_unknown", 0) > base.get("prediction_unknown", 0)):
            return False
    return True


def select_candidate(results):
    """개발 결과로 한 후보만 고른 뒤 분리 검증 결과로 재선택하지 않는다."""
    baseline = next(r for r in results if r["id"] == "baseline")
    choices = [r for r in results if r["id"] != "baseline" and r["all_success"]]
    if not choices:
        raise RuntimeError("검증할 정상 실행 후보가 없습니다.")
    def rank(result):
        count = result["state_counts"]
        return (-count["matched"], count["mismatched"], count["prediction_unknown"],
                result["latency_ms"]["mean"], result["id"])
    eligible = [r for r in choices if passes_gate(r, baseline)]
    chosen = sorted(eligible or choices, key=rank)[0]
    return {"candidate_for_validation": chosen["id"], "development_gate_passed": bool(eligible),
            "selection_rule": "필드별 일치·오류·미판정·unknown 정답의 단정·조건부 경로 비퇴행 우선; 일치/오류/미판정/평균 지연 순",
            "default_prompt_changed": False}


def summarize(document, annotations, folder, repeats, fields=FIELDS):
    """대표/스트레스·정답 unknown·미주석 경로를 분리하고 원본 응답을 보존한다."""
    folder.mkdir()
    details, representative, raw_rows = [], [], []
    names = {image_name(a["file"]): a for a in annotations["images"]}
    for repeat in range(1, repeats + 1):
        part = dict(document, predictions=[p for p in document["predictions"] if p["repeat_index"] == repeat])
        report = compare_results(part, annotations, include_conditional=True, evaluation_scope="representative")
        report["inference_rerun"] = True
        report["limitations"] = [s for s in report["limitations"] if "새로운 추론" not in s]
        if document.get("omit_visibility"):
            report["limitations"] = [s for s in report["limitations"] if "4개 고정" not in s]
            report["limitations"].append("시야는 요청하지 않았으며 오류·미판정·정상 시야로 채점하지 않습니다.")
        write_json(folder / ("repeat_%02d_representative.json" % repeat), report)
        counts = report["raw_state_diagnostics"]["counts"]
        total = {key: sum(counts[field][key] for field in fields) for key in OUTCOMES}
        selected = [p for p in part["predictions"] if names[image_name(p["image"])].get("evaluation_group", "representative") == "representative"]
        row = {"repeat_index": repeat, "state_counts": total, "counts_by_field": {f: counts[f] for f in fields},
               "conditional_path": {f: counts[f] for f in ("path_blocked_suspected", "path_visibility_unavailable")},
               "latency_ms": distribution([p.get("pipeline_latency_ms") for p in selected])}
        representative.extend(selected)
        details.append(row)
        raw_rows.extend(dict(r, repeat_index=repeat) for r in report["raw_state_diagnostics"]["rows"])
        if any(a.get("evaluation_group") == "stress" for a in annotations["images"]):
            write_json(folder / ("repeat_%02d_stress.json" % repeat),
                       compare_results(part, annotations, evaluation_scope="stress"))
    result = {"repeats": repeats, "unique_images": len(names), "total_requests": len(document["predictions"]),
              "all_success": document.get("runtime_condition_success") is True and
                             all(p.get("pipeline_success") for p in document["predictions"]),
              "repeat_details": details, "latency_ms": distribution([p.get("pipeline_latency_ms") for p in representative]),
              "timings": {key: distribution([p.get(key) for p in representative]) for key in
                          ("prompt_eval_latency_ms", "generation_latency_ms", "postprocess_latency_ms", "generated_tokens", "prompt_tokens")},
              "state_counts": {key: sum(r["state_counts"][key] for r in details) for key in OUTCOMES},
              "counts_by_field": {f: {k: sum(r["counts_by_field"][f][k] for r in details) for k in details[0]["counts_by_field"][f]} for f in fields},
              "conditional_path": {f: {k: sum(r["conditional_path"][f][k] for r in details) for k in details[0]["conditional_path"][f]} for f in details[0]["conditional_path"]}}
    write_csv(folder / "states.csv", raw_rows)
    write_json(folder / "summary.json", result)
    return result


def main():
    """후보를 먼저 동결하고 개발→선택→검증 순서로 기존 GPU 추론을 실행한다."""
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="판정 정의 Prompt 후보의 개발/분리 검증")
    parser.add_argument("--phase", choices=("develop", "validate", "confirm"), required=True)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--visibility-ablation", action="store_true",
                        help="문구 후보 대신 기존 4항목과 시야를 제거한 3항목을 비교합니다.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--image-manifest", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--development-summary", type=Path)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or (args.phase != "develop" and args.development_summary is None):
        parser.error("양수 반복 수와 검증/확인용 개발 결과 경로가 필요합니다.")
    if args.visibility_ablation == (args.candidates is not None):
        parser.error("--visibility-ablation 또는 --candidates 중 하나만 지정합니다.")
    candidates = visibility_candidates() if args.visibility_ablation else load_candidates(args.candidates)
    candidates_hash = (hashlib.sha256(json.dumps(candidates, sort_keys=True).encode()).hexdigest()
                       if args.visibility_ablation else digest(args.candidates))
    score_fields = ("person_presence", "equipment_presence") if args.visibility_ablation else FIELDS
    output = args.output_dir.resolve()
    output.relative_to((ROOT / "results").resolve())
    # 모델 의존성은 실제 실행 시에만 읽어 순수 조건/선택 테스트가 GPU 없이 가능하게 한다.
    from evaluation.run_gguf_benchmark import encode_image, build_user_grammar
    from evaluation.run_benchmark import find_images
    images = find_images(args.dataset, args.image_manifest)
    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    references = {image_name(a["file"]): a for a in annotations["images"]}
    if set(references) != {p.name for p in images} or len(references) != len(images):
        raise ValueError("이미지/주석 목록의 누락·중복이 있습니다.")
    inputs = {}
    for path in images:
        _, _, info = encode_image(path, 512)
        if info["source_sha256"] != references[path.name]["image_sha256"]:
            raise ValueError("주석과 이미지 해시가 다릅니다: " + path.name)
        inputs[path.name] = info
    input_hashes = {i["source_sha256"] for i in inputs.values()}
    if args.phase != "develop":
        development = json.loads(args.development_summary.read_text(encoding="utf-8"))
        if development["candidates_sha256"] != candidates_hash:
            raise ValueError("선택 이후 후보 정의가 변경됐습니다.")
        previous = {i["source_sha256"] for i in development["inputs"].values()}
        if (args.phase == "validate" and input_hashes & previous) or (args.phase == "confirm" and input_hashes != previous):
            raise ValueError("분리 검증은 개발 이미지와 바이트 중복 없이, 확인은 같은 개발 이미지로 실행합니다.")
        chosen = development["selection"]["candidate_for_validation"]
        candidates = [c for c in candidates if c["id"] in ("baseline", chosen)]
    output.mkdir(parents=True, exist_ok=False)
    frozen_files = (ROOT / "src/semantic.py", ROOT / "evaluation/run_gguf_benchmark.py",
                    ROOT / "evaluation/run_prompt_experiment.py", ROOT / "evaluation/evaluate_results.py",
                    ROOT / "evaluation/test_semantic.py", ROOT / "README.md",
                    args.annotations.resolve(), args.image_manifest.resolve())
    if args.candidates is not None:
        frozen_files += (args.candidates.resolve(),)
    frozen = {str(p): digest(p) for p in frozen_files}
    history_before = verify_history()
    summary = {"phase": args.phase, "candidates_sha256": candidates_hash, "inputs": inputs,
               "generator": "visibility_ablation" if args.visibility_ablation else "Codex_definition_candidates",
               "score_fields": score_fields, "visibility_ablation": args.visibility_ablation,
               "paper_8b_automatic_optimization_reproduced": False, "default_prompt_changed": False,
               "annotation_status": {k: v for k, v in annotations.items() if k != "images"},
               "limitations": ["최종 현장 정확도·안전 성능이 아닌 소규모 개발 비교입니다.",
                               "분리 검증 이미지는 이전 실험에 쓰였고 주석이 미검수입니다.",
                               "모델 로딩·워밍업·파일 저장·RAG·IPC·ACS는 지연에서 제외합니다."],
               "candidates": candidates, "results": []}
    write_json(output / "frozen_candidates.json", candidates)
    write_json(output / "inputs.json", inputs)
    fingerprints = []
    for candidate in candidates:
        folder = output / candidate["id"]
        folder.mkdir()
        write_json(folder / "environment_before.json", environment())
        command = [sys.executable, str(ROOT / "evaluation/run_gguf_benchmark.py"),
                   "--model", "qwen3vl2b", "--dataset", str(args.dataset), "--image-manifest", str(args.image_manifest),
                   "--semantic", "--semantic-profile", "minimal", "--forward-view", "--semantic-grammar",
                   "--grammar-transport", "user-gbnf", "--minified-json", "--weight-format", "q8_0",
                   "--flash-attention", "on", "--cublas-compute-type", "auto", "--image-max-edge", "512",
                   "--image-min-tokens", "256", "--image-max-tokens", "768", "--context-size", "4096", "--threads", "4",
                   "--max-new-tokens", "128", "--warmup", "--repeats", str(args.repeats),
                   "--server", str(args.server), "--output-root", str(folder / "models"), "--prompt", candidate["prompt"]]
        if candidate.get("omit_visibility"):
            command.append("--omit-visibility")
        write_json(folder / "command.json", command)
        LOGGER.info("Prompt 후보 실행: %s", candidate["id"])
        with (folder / "inference.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=str(ROOT), env=dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1"),
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
            try:
                for line in process.stdout:
                    log.write(line); log.flush()
                    print(line, end="", flush=True)
                code = process.wait()
            except BaseException:
                process.send_signal(signal.SIGINT)
                process.wait(timeout=30)
                raise
        write_json(folder / "environment_after.json", environment())
        document = json.loads((folder / "models/qwen3vl2b/predictions.json").read_text(encoding="utf-8"))
        pairs = [(p["repeat_index"], image_name(p["image"])) for p in document["predictions"]]
        target = {(r, name) for r in range(1, args.repeats + 1) for name in inputs}
        if len(pairs) != len(target) or set(pairs) != target:
            raise RuntimeError("추론 입력·반복에 누락 또는 중복이 있습니다.")
        for p in document["predictions"]:
            info = inputs[image_name(p["image"])]
            if p.get("success") and (p.get("image_sha256") != info["source_sha256"] or
                    p.get("image_preprocessing", {}).get("transmitted_sha256") != info["transmitted_sha256"]):
                raise RuntimeError("후보별 전송 이미지가 다릅니다.")
        fingerprint = {k: document.get(k) for k in ("server_binary_sha256", "runtime_library_sha256", "runtime_commit",
                       "selected_weights", "dtype", "context_size", "threads", "temperature", "seed",
                       "cache_prompt", "reasoning_format", "image_min_tokens", "image_max_tokens", "image_max_edge")}
        if document.get("prompt") != candidate["prompt"] or document.get("flash_attention_requested") != "on" or document.get("dtype") != "Q8_0":
            raise RuntimeError("요청한 Prompt/실행 조건과 기록이 다릅니다.")
        expected_grammar = build_user_grammar("minimal", True, "json", True, candidate.get("omit_visibility", False))
        if (document.get("grammar_sha256") != hashlib.sha256(expected_grammar.encode()).hexdigest() or
                bool(document.get("omit_visibility")) != candidate.get("omit_visibility", False)):
            raise RuntimeError("요청한 시야 포함 여부와 실제 문법·파서 설정이 다릅니다.")
        if not args.visibility_ablation:
            fingerprint["grammar_sha256"] = document["grammar_sha256"]
        fingerprints.append(fingerprint)
        result = summarize(document, annotations, folder / "evaluation", args.repeats, score_fields)
        result.update(id=candidate["id"], returncode=code)
        summary["results"].append(result)
        write_json(output / "summary.json", summary)
        LOGGER.info("후보 완료: %s, 점수=%s, 평균=%s", candidate["id"], result["state_counts"], result["latency_ms"])
    fixed_key = "runtime_weights_fixed" if args.visibility_ablation else "runtime_weights_grammar_fixed"
    verification = {"source_sha256": frozen, "sources_unchanged": all(digest(p) == h for p, h in frozen.items()),
                    "history_before": history_before, "history_after": verify_history(),
                    fixed_key: all(f == fingerprints[0] for f in fingerprints),
                    "grammar_variation_expected": args.visibility_ablation,
                    "candidate_grammar_verified": True,
                    "fingerprints": fingerprints, "all_success": all(r["all_success"] and not r["returncode"] for r in summary["results"])}
    write_json(output / "verification.json", verification)
    if not all(verification[k] for k in ("sources_unchanged", fixed_key, "candidate_grammar_verified", "all_success")):
        raise RuntimeError("비교 조건 검증 실패: verification.json 확인")
    if args.phase == "develop":
        summary["selection"] = select_candidate(summary["results"])
    else:
        baseline, candidate = summary["results"]
        summary["selection"] = development["selection"]
        summary["candidate_passes_non_regression_gate"] = passes_gate(candidate, baseline)
    write_json(output / "summary.json", summary)
    write_csv(output / "summary.csv", [dict(id=r["id"], **r["state_counts"], mean_ms=r["latency_ms"]["mean"],
                                             p95_ms=r["latency_ms"]["p95"], all_success=r["all_success"]) for r in summary["results"]])


if __name__ == "__main__":
    main()
