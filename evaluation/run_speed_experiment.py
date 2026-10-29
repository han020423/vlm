"""동일 입력으로 출력 형식 또는 실행·양자화 조건의 지연과 상태 일치를 측정한다.

정답은 추론 종료 후 평가기에만 전달한다. 논문 정렬 조건도 시각 인코더·입력·
판정 정의는 유지한다. 결과 폴더가 이미 있으면 덮어쓰지 않는다.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.evaluate_results import compare_results, image_name

FIELDS = ("person_presence", "equipment_presence", "visibility_degraded")
OUTCOMES = ("matched", "mismatched", "prediction_unknown", "prediction_failed", "identity_unverified")
OUTPUT_CONDITIONS = ("json_auto", "codes_auto", "codes_short_auto", "values_auto", "json_minified_auto")
PAPER_CONDITIONS = ("json_minified_auto", "json_minified_f16_flash", "json_minified_q8",
                    "json_minified_q4", "json_minified_q4_flash",
                    "json_minified_f16_flash_auto", "json_minified_q8_flash_auto", "json_minified_q8_flash")
PAPER_DEFAULTS = ("json_minified_auto", "json_minified_f16_flash_auto", "json_minified_q8",
                  "json_minified_q8_flash_auto", "json_minified_q4")
VALUES_CONDITIONS = ("values_auto", "values_f16_flash", "values_q8", "values_q8_flash",
                     "values_q4", "values_q4_flash")
CONDITIONS = OUTPUT_CONDITIONS + PAPER_CONDITIONS[1:] + VALUES_CONDITIONS[1:]


def condition_settings(condition):
    """동일 조건에서 출력 형식·본체 정밀도·Attention만 명시적으로 선택한다."""
    if condition not in CONDITIONS:
        raise ValueError("알 수 없는 실험 조건: " + condition)
    return {"weight_format": "q8_0" if condition in ("json_minified_q8", "json_minified_q8_flash_auto", "json_minified_q8_flash",
                                                   "values_q8", "values_q8_flash") else
            "q4_k_m" if condition in ("json_minified_q4", "json_minified_q4_flash", "values_q4", "values_q4_flash") else "f16",
            "flash_attention": "auto" if condition.endswith("_flash_auto") else
            "on" if condition.endswith("_flash") else "off",
            "minified_json": condition.startswith("json_minified"),
            "encoding": "values" if condition in VALUES_CONDITIONS else
            "codes" if condition in ("codes_auto", "codes_short_auto") else "json",
            "short_prompt": condition == "codes_short_auto"}


def digest(path):
    """소스·입력·기존 결과가 바뀌지 않았는지 확인한다."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    """실측 기록을 UTF-8 JSON으로 저장한다."""
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    """기존 결과 파일과 별도로 이번 실험의 상세 CSV를 저장한다."""
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def distribution(values):
    """p95는 정렬한 표본의 ceil(0.95*n)번째 값이며 미측정 값은 생성하지 않는다."""
    values = sorted(v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool))
    if not values:
        return None
    return {"count": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "p95": values[math.ceil(len(values) * 0.95) - 1], "min": values[0], "max": values[-1]}


def verify_history():
    """이전 추론·재채점 기록을 수정하지 않았는지 고정 해시로 확인한다."""
    records = {}
    for folder in ("results/unified_gguf_20261007", "results/label_review_20261007/rescore",
                   "results/label_review_20261007/rescore_confirmed"):
        base = ROOT / folder
        hashes = json.loads((base / "sha256.json").read_text(encoding="utf-8"))
        for name, expected in hashes.items():
            if digest(base / name) != expected:
                raise RuntimeError("기존 결과 해시 불일치: " + str(base / name))
        records[folder] = len(hashes)
    return records


def environment():
    """권한 없는 읽기 실패도 기록하고 전력·클럭 설정은 변경하지 않는다."""
    record = {"timestamp": datetime.now().astimezone().isoformat()}
    for name, command in (("power_mode", ["nvpmodel", "-q"]), ("memory", ["free", "-h"]),
                          ("kernel", ["uname", "-a"]), ("processes", ["pgrep", "-af", "llama-server"])):
        try:
            reply = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            record[name] = {"returncode": reply.returncode, "output": reply.stdout}
        except OSError as error:
            record[name] = {"error": str(error)}
    for name in ("/etc/nv_tegra_release", "/proc/device-tree/model"):
        try:
            record[name] = Path(name).read_text().replace("\x00", "").strip()
        except OSError as error:
            record[name] = {"error": str(error)}
    return record


def analyze_condition(document, annotations, output_dir, expected_inputs, repeats):
    """반복을 별도 채점하고 대표 11장과 인위적 블러 1장을 섞지 않는다."""
    output_dir.mkdir()
    predictions = document["predictions"]
    expected_names = set(expected_inputs)
    actual_pairs = [(p.get("repeat_index"), image_name(p["image"])) for p in predictions]
    target_pairs = {(i, name) for i in range(1, repeats + 1) for name in expected_names}
    if len(actual_pairs) != len(set(actual_pairs)) or set(actual_pairs) != target_pairs:
        raise RuntimeError("반복별 입력 목록에 누락·중복이 있습니다.")
    input_checks = []
    for p in predictions:
        name = image_name(p["image"])
        if p.get("success"):
            previous = expected_inputs[name]
            same = (p.get("image_sha256") == previous["source_sha256"] and
                    p.get("image_preprocessing", {}).get("transmitted_sha256") == previous["transmitted_sha256"])
            input_checks.append(same)
            if not same:
                raise RuntimeError("기존 비교와 입력 바이트가 다릅니다: " + name)
    summaries, detailed, state_rows = [], [], []
    references = {image_name(a["file"]): a for a in annotations["images"]}
    for repeat in range(1, repeats + 1):
        part = dict(document, predictions=[p for p in predictions if p["repeat_index"] == repeat])
        for scope, conditional in (("representative", False), ("stress", False), ("conditional_path", True)):
            report = compare_results(part, annotations, include_conditional=conditional,
                                     evaluation_scope="representative" if conditional else scope)
            # 비교기의 기존 재채점 설명은 이번 새 추론 실험에는 해당하지 않는다.
            report["inference_rerun"] = True
            report["repeat_index"] = repeat
            report["limitations"] = [s for s in report["limitations"] if "새로운 추론" not in s]
            prefix = output_dir / ("repeat_%02d_%s" % (repeat, scope))
            write_json(prefix.with_suffix(".json"), report)
            write_csv(prefix.with_suffix(".csv"), report["raw_state_diagnostics"]["rows"])
            if conditional:
                continue
            counts = report["raw_state_diagnostics"]["counts"]
            totals = {key: sum(counts[field][key] for field in FIELDS) for key in OUTCOMES}
            selected = [p for p in part["predictions"] if references[image_name(p["image"])].get("evaluation_group", "representative") == scope]
            summaries.append({"repeat_index": repeat, "scope": scope, "images": len(selected),
                              "eligible_state_judgments": sum(totals.values()), "state_counts": totals,
                              "counts_by_field": {f: counts[f] for f in FIELDS},
                              "latency_ms": distribution([p.get("pipeline_latency_ms") for p in selected])})
            state_rows.extend(dict(row, repeat_index=repeat, scope=scope) for row in report["raw_state_diagnostics"]["rows"])
    for p in predictions:
        decoded = p.get("structured_result") or {}
        timings = p.get("server_response", {}).get("timings", {})
        prompt_ms, decode_ms = timings.get("prompt_ms"), timings.get("predicted_ms")
        # 잔여 시간에는 서버 시각 인코더·큐·통신 등이 섞인다. 이미지 인코더 단독 시간으로 부르지 않는다.
        residual = (p["vlm_latency_ms"] - prompt_ms - decode_ms
                    if isinstance(p.get("vlm_latency_ms"), (int, float)) and
                    isinstance(prompt_ms, (int, float)) and isinstance(decode_ms, (int, float)) else None)
        detailed.append({"image": image_name(p["image"]), "repeat_index": p["repeat_index"],
                         "scope": references[image_name(p["image"])].get("evaluation_group", "representative"),
                         "inference_success": p.get("success"), "pipeline_success": p.get("pipeline_success"),
                         "raw_response": p.get("response"), "people": decoded.get("people"),
                         "equipment": decoded.get("equipment"), "visibility": decoded.get("visibility"),
                         "path": decoded.get("path"), "pipeline_latency_ms": p.get("pipeline_latency_ms"),
                         "vlm_latency_ms": p.get("vlm_latency_ms"), "prompt_eval_latency_ms": prompt_ms,
                         "generation_latency_ms": decode_ms, "residual_latency_ms": residual,
                         "image_preprocessing_latency_ms": p.get("image_preprocessing_latency_ms"),
                         "postprocess_latency_ms": p.get("postprocess_latency_ms"),
                         "generated_tokens": p.get("generated_tokens"), "prompt_tokens": p.get("prompt_tokens"),
                         "finish_reason": p.get("finish_reason"), "error": p.get("error") or p.get("semantic_error")})
    aggregate = {"model": document["model"], "response_encoding": document["response_encoding"],
                 "short_prompt": document["short_prompt"], "repeats": repeats,
                 "minified_json": document.get("minified_json", False),
                 "runtime_condition_success": document.get("runtime_condition_success"),
                 "runtime_condition_error": document.get("runtime_condition_error"),
                 "flash_attention_requested": document.get("flash_attention_requested"),
                 "weight_format": document.get("dtype"),
                 "total_requests": len(predictions), "pipeline_success_count": sum(bool(p.get("pipeline_success")) for p in predictions),
                 "input_hash_verified_count": len(input_checks), "repeats_detail": summaries, "groups": {}}
    for scope in ("representative", "stress"):
        group = [p for p in detailed if p["scope"] == scope]
        scores = [s for s in summaries if s["scope"] == scope]
        aggregate["groups"][scope] = {
            "unique_images": len({p["image"] for p in group}), "requests": len(group),
            "state_judgments_repeated": sum(s["eligible_state_judgments"] for s in scores),
            "state_counts_repeated": {key: sum(s["state_counts"][key] for s in scores) for key in OUTCOMES},
            "timings": {key: distribution([p[key] for p in group]) for key in (
                "pipeline_latency_ms", "vlm_latency_ms", "prompt_eval_latency_ms", "generation_latency_ms",
                "residual_latency_ms", "image_preprocessing_latency_ms", "postprocess_latency_ms",
                "generated_tokens", "prompt_tokens")},
        }
    aggregate["limitations"] = [
        "같은 11장을 반복한 개발용 비교이며 반복 판정 건수는 독립 검증 이미지 수가 아닙니다.",
        "사람 9·장비 11·시야 11=31건/회. 정답 unknown·미주석 이동경로는 합계에서 제외합니다.",
        "03번 이동경로는 전방 영상이라는 조건부 개발 가정으로만 별도 채점합니다.",
        "모델 로딩·워밍업·JSON/CSV 저장은 pipeline 지연에서 제외. RAG·IPC·ACS는 미포함입니다.",
        "prompt_eval은 서버 입력 평가이며 시각 인코더 단독 시간이 아닙니다. prompt_tokens는 이미지/템플릿도 포함합니다.",
        "조건을 순차 실행한 작은 실험입니다. 장기 현장 주기·최악 지연·안전 성능 보장이 아닙니다.",
    ]
    write_json(output_dir / "summary.json", aggregate)
    write_csv(output_dir / "requests.csv", detailed)
    write_csv(output_dir / "states.csv", state_rows)
    return aggregate


def main():
    """지정 조건을 각각 한 번 로드하고 같은 이미지 목록을 지정 횟수 반복한다."""
    parser = argparse.ArgumentParser(description="Qwen3-VL 출력·Prompt 속도 실험")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--preset", choices=("output", "paper-aligned"), default="output",
                        help="paper-aligned는 공백 없는 JSON과 F16/FA/Q8/Q4 비교를 구성합니다. 논문 재현은 아닙니다.")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS)
    parser.add_argument("--prepare-weights", action="store_true",
                        help="측정 전에 필요한 공식 가중치를 다운로드합니다. 모델 준비 시간은 추론 지연에서 제외합니다.")
    parser.add_argument("--server", type=Path,
                        help="별도 CUDA 빌드 비교용 실행 파일입니다. 기존 실행 파일을 덮어쓰지 않습니다.")
    args = parser.parse_args()
    if args.conditions is None:
        args.conditions = list(PAPER_DEFAULTS if args.preset == "paper-aligned" else OUTPUT_CONDITIONS[:3])
    if args.repeats < 1 or len(args.conditions) != len(set(args.conditions)):
        parser.error("반복 수는 양수이며 조건은 중복 지정할 수 없습니다.")
    output = args.output_dir.resolve()
    output.relative_to((ROOT / "results").resolve())
    output.mkdir(parents=True, exist_ok=False)
    history_before = verify_history()
    sources = ["src/semantic.py", "evaluation/run_gguf_benchmark.py", "evaluation/evaluate_results.py",
               "evaluation/test_semantic.py", "evaluation/run_speed_experiment.py", "README.md",
               "data/representative_images.json", "data/representative_annotations.json"]
    source_hashes = {name: digest(ROOT / name) for name in sources}
    expected_inputs = {image_name(i["source_file"]): i for i in json.loads(
        (ROOT / "results/label_review_20261007/input_manifest.json").read_text(encoding="utf-8"))["images"]}
    annotations = json.loads((ROOT / "data/representative_annotations.json").read_text(encoding="utf-8"))
    all_summaries, records, fingerprints = [], [], []
    if args.prepare_weights:
        for weight in sorted({condition_settings(c)["weight_format"] for c in args.conditions}):
            command = [sys.executable, str(ROOT / "evaluation/run_gguf_benchmark.py"),
                       "--model", "qwen3vl2b", "--download-only", "--weight-format", weight]
            with (output / ("prepare_" + weight + ".log")).open("w", encoding="utf-8") as log:
                reply = subprocess.run(command, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
            if reply.returncode:
                write_json(output / "prepare_failure.json", {"weight_format": weight, "returncode": reply.returncode})
                raise SystemExit("가중치 준비 실패: prepare 로그를 확인하세요.")
    for condition in args.conditions:
        print("조건 시작: " + condition, flush=True)
        folder = output / condition
        folder.mkdir()
        write_json(folder / "environment_before.json", environment())
        settings = condition_settings(condition)
        command = [sys.executable, str(ROOT / "evaluation/run_gguf_benchmark.py"), "--model", "qwen3vl2b",
                   "--dataset", str(ROOT / "data/images"), "--image-manifest", str(ROOT / "data/representative_images.json"),
                   "--output-root", str(folder / "models"), "--semantic", "--semantic-profile", "minimal",
                   "--forward-view", "--semantic-grammar", "--grammar-transport", "user-gbnf",
                   "--image-max-edge", "512", "--weight-format", settings["weight_format"],
                   "--flash-attention", settings["flash_attention"], "--cublas-compute-type", "auto",
                   "--warmup", "--repeats", str(args.repeats), "--max-new-tokens", "128"]
        if args.server is not None:
            command += ["--server", str(args.server)]
        if settings["encoding"] != "json":
            command += ["--minimal-encoding", settings["encoding"]]
        if settings["minified_json"]:
            command += ["--minified-json"]
        if settings["short_prompt"]:
            command += ["--short-prompt"]
        write_json(folder / "command.json", command)
        sampler = None
        with (folder / "tegrastats.log").open("w") as stats:
            try:
                sampler = subprocess.Popen(["tegrastats", "--interval", "1000"], stdout=stats, stderr=subprocess.STDOUT)
            except OSError as error:
                stats.write(str(error))
            try:
                env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
                with (folder / "inference.log").open("w", encoding="utf-8") as log:
                    process = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                                               stderr=subprocess.STDOUT, text=True)
                    try:
                        for line in process.stdout:
                            log.write(line); log.flush()
                            print(line, end="", flush=True)
                        code = process.wait()
                    except BaseException:
                        # 기본 SIGTERM은 하위 서버 정리를 생략할 수 있어 Python의 finally를 실행한다.
                        import signal
                        process.send_signal(signal.SIGINT)
                        process.wait(timeout=30)
                        raise
            finally:
                if sampler is not None and sampler.poll() is None:
                    sampler.terminate(); sampler.wait(timeout=10)
        write_json(folder / "environment_after.json", environment())
        records.append({"condition": condition, "returncode": code})
        path = folder / "models/qwen3vl2b/predictions.json"
        if not path.is_file():
            write_json(folder / "failure.json", {"returncode": code, "error": "결과 파일 없음. inference.log 확인"})
            continue
        document = json.loads(path.read_text(encoding="utf-8"))
        fingerprints.append({"server_binary_sha256": document["server_binary_sha256"],
                             "runtime_library_sha256": document.get("runtime_library_sha256"),
                             "runtime_commit": document["runtime_commit"], "weights": document.get("selected_weights"),
                             "prompt_sha256": hashlib.sha256(document["prompt"].encode()).hexdigest(),
                             "grammar_sha256": document.get("grammar_sha256"),
                             "condition": condition, "settings": settings,
                             "recorded_weight_format": document.get("weight_format_requested"),
                             "recorded_flash_attention": document.get("flash_attention_requested")})
        result = analyze_condition(document, annotations, folder / "evaluation", expected_inputs, args.repeats)
        result["condition"] = condition
        all_summaries.append(result)
        write_json(output / "summary.json", {"conditions": all_summaries, "runs": records})
        print("조건 완료: " + condition + ", 대표 평균(ms)=" + str(
            result["groups"]["representative"]["timings"]["pipeline_latency_ms"]), flush=True)
    same_runtime = bool(fingerprints) and all(
        (f["server_binary_sha256"], f["runtime_commit"], f["runtime_library_sha256"]) ==
        (fingerprints[0]["server_binary_sha256"], fingerprints[0]["runtime_commit"],
         fingerprints[0]["runtime_library_sha256"]) for f in fingerprints)
    same_weights = bool(fingerprints) and all(f["weights"] == fingerprints[0]["weights"] for f in fingerprints)
    same_projector = bool(fingerprints) and all(f["weights"] and len(f["weights"]) == 2 and
        f["weights"][1] == fingerprints[0]["weights"][1] for f in fingerprints)
    settings_verified = all(f["settings"]["weight_format"] == f["recorded_weight_format"] and
        f["settings"]["flash_attention"] == f["recorded_flash_attention"] for f in fingerprints)
    # 같은 출력 형식의 양자화 비교에서는 Prompt/문법도 고정한다. 형식 간 비교와 구분한다.
    same_format_required = (all(c in PAPER_CONDITIONS for c in args.conditions) or
                            all(c in VALUES_CONDITIONS for c in args.conditions))
    same_prompt_grammar = bool(fingerprints) and all(
        (f["prompt_sha256"], f["grammar_sha256"]) ==
        (fingerprints[0]["prompt_sha256"], fingerprints[0]["grammar_sha256"]) for f in fingerprints)
    verification = {"history_before": history_before, "history_after": verify_history(),
                    "source_sha256": source_hashes, "sources_unchanged": all(digest(ROOT / n) == h for n, h in source_hashes.items()),
                    "same_runtime_and_weights": same_runtime and same_weights, "same_runtime": same_runtime,
                    "same_f16_projector": same_projector, "same_prompt_and_grammar": same_prompt_grammar,
                    "requested_settings_verified": settings_verified, "condition_fingerprints": fingerprints,
                    "paper_pipeline_reproduced": False,
                    "conditions_completed": len(all_summaries), "runs": records}
    write_json(output / "verification.json", verification)
    rows = []
    for result in all_summaries:
        for scope, group in result["groups"].items():
            row = {"condition": result["condition"], "scope": scope, "unique_images": group["unique_images"],
                   "requests": group["requests"], **group["state_counts_repeated"]}
            for key, dist in group["timings"].items():
                for stat in ("mean", "median", "p95", "min", "max"):
                    row[key + "_" + stat] = dist[stat] if dist else None
            rows.append(row)
    write_csv(output / "summary.csv", rows)
    if not same_runtime or not same_projector or not settings_verified or (same_format_required and not same_prompt_grammar) or \
            not verification["sources_unchanged"] or len(all_summaries) != len(args.conditions) or any(r["returncode"] for r in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
