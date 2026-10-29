"""동일 50장에서 기존 3질문과 이동 공간 2질문 추가 조건을 비교한다."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fast_queries import infer_queries, prepare_queries, query_policy, query_settings
from src.fast_state import encode_frame
from src.travel_area import QUERIES, consistency_flags, infer_additions
from evaluation.run_fast_state_matrix import score, stats

MODE = "path512_v2"
ANNOTATIONS = ROOT / "data/evaluation50_states_confirmed_20261014/annotations.json"
DEFAULT_OUTPUT = ROOT / "results/travel_area_20261020"
LOGGER = logging.getLogger("travel_area")


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment():
    """측정 시점의 전력 모드와 플랫폼을 읽기만 하며 시스템 설정은 바꾸지 않는다."""
    result = {}
    for label, command in (
        ("power_mode", ["/usr/sbin/nvpmodel", "-q"]),
        ("kernel", ["uname", "-a"]),
        ("memory", ["free", "-m"]),
    ):
        try:
            reply = subprocess.run(command, capture_output=True, text=True, timeout=10)
            result[label] = {"returncode": reply.returncode, "stdout": reply.stdout, "stderr": reply.stderr}
        except (OSError, subprocess.TimeoutExpired) as error:
            result[label] = {"error": str(error)}
    return result


def run_condition(args):
    """정답은 검산·채점에만 쓰며 모델 입력은 이미지와 고정 질문으로 제한한다."""
    import cv2
    import numpy as np
    from experimental.server import LLM, SamplingParams

    annotations = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    assert annotations["approved_for_evaluation"]
    entries = annotations["images"]
    if args.numbers:
        entries = [item for item in entries if item["number"] in args.numbers]
        assert len(entries) == len(set(args.numbers))
    paths = {item["number"]: (ANNOTATIONS.parent / item["file"]).resolve() for item in entries}
    for item in entries:
        assert digest(paths[item["number"]]) == item["image_sha256"], item["number"]
    folder = args.output_dir / args.condition / f"pass{args.repeat}"
    folder.mkdir(parents=True, exist_ok=False)
    document = {
        "condition": args.condition, "repeat": args.repeat,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "annotations_sha256": digest(ANNOTATIONS), "new_fields_accuracy_evaluated": False,
        "base_queries": query_settings(MODE), "base_policy": query_policy(MODE),
        "additional_queries": QUERIES if args.condition == "extended" else [],
        "settings": {"path_mode": MODE, "image_edge": 512, "preprocess": "opencv_area",
                     "temperature": 0, "seed": 1, "reuse_context": False, "batch_size": 1,
                     "max_image_tokens": 768, "base_max_new_tokens": 8,
                     "objects_max_new_tokens": 24, "occupancy_max_new_tokens": 8,
                     "rag": False, "summary": False, "event": False},
        "latency_scope": {
            "pipeline_ms": "파일 디코딩 이후 축소·PNG/base64·순차 질의·파싱. 모델 로딩·저장·IPC·RAG 제외.",
            "file_to_output_ms": "원본 파일 읽기·디코딩부터 다섯 필드 결합·모순 확인까지. 저장·채점 제외.",
            "comparison": "조건·반복마다 새 프로세스. 첫 요청 포함. 독립 질의 간 같은 이미지 사용.",
        },
        "environment_before": environment(), "predictions": [],
        "source_sha256": {name: digest(ROOT / name) for name in (
            "src/fast_queries.py", "src/fast_state.py", "src/path_selected.py",
            "src/prompt512.py", "src/travel_area.py", "evaluation/run_travel_area.py")},
    }
    save(folder / "metadata.json", document)
    model = monitor = None
    telemetry = (folder / "tegrastats.log").open("w", encoding="utf-8")
    try:
        try:
            monitor = subprocess.Popen(["tegrastats", "--interval", "1000"], stdout=telemetry, stderr=telemetry)
        except OSError as error:
            telemetry.write(f"자원 모니터 시작 실패: {error}\n")
        loaded = time.perf_counter()
        model = LLM(model=str(ROOT / "models/qwen3vl2b_int4_awq_128"),
                    cache_dir=str(ROOT / "models/edgellm"), engine_cache_max_size_gb=12,
                    max_input_len=4096, max_kv_cache_capacity=4096, max_batch_size=1,
                    max_image_tokens=768, max_image_tokens_per_image=768)
        prepare_queries(model, MODE)
        document.update(load_seconds=time.perf_counter() - loaded, bundle_dir=str(model.bundle_dir))
        with (folder / "responses.jsonl").open("w", encoding="utf-8") as stream:
            for index, item in enumerate(entries):
                row = {"image_number": item["number"], "image_sha256": item["image_sha256"],
                       "first_request": index == 0, "success": False, "state_success": False,
                       "additional_success": None, "raw_calls": []}
                started = decoded = time.perf_counter()
                try:
                    raw = paths[item["number"]].read_bytes()
                    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        raise ValueError("이미지 디코딩 실패")
                    decoded = time.perf_counter()
                    uri, metadata = encode_frame(frame, 512, "opencv_area")
                    prepared = time.perf_counter()
                    states, calls = infer_queries(model, SamplingParams, uri, MODE)
                    state_done = time.perf_counter()
                    row.update(states=states, raw_calls=calls, state_success=True,
                               preprocessing=metadata, preprocess_ms=(prepared-decoded)*1000,
                               state_inference_ms=(state_done-prepared)*1000)
                    if args.condition == "extended":
                        additions, extra_calls = infer_additions(model, SamplingParams, uri)
                        row.update(additions=additions, additional_success=all(c["success"] for c in extra_calls))
                        row["raw_calls"].extend(extra_calls)
                        if row["additional_success"]:
                            row["consistency_flags"] = consistency_flags(
                                states, additions["travel_area_objects"], additions["occupancy"])
                    row["success"] = row["state_success"] and row["additional_success"] is not False
                    row["inference_ms"] = (time.perf_counter()-prepared)*1000
                    assert len({call["image_uri_sha256"] for call in row["raw_calls"]}) == 1
                except Exception as error:
                    # 한 이미지 실패도 분모와 기록에 남겨 성공 사례만으로 속도를 보고하지 않는다.
                    row["error"] = f"{type(error).__name__}: {error}"
                    LOGGER.exception("이미지 %s 처리 실패", item["number"])
                ended = time.perf_counter()
                row.update(pipeline_ms=(ended-decoded)*1000, file_to_output_ms=(ended-started)*1000)
                document["predictions"].append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                LOGGER.info("%s %s회 #%02d %.1fms %s %s", args.condition, args.repeat,
                            item["number"], row["file_to_output_ms"], row.get("states"), row.get("additions"))
        # 추가 필드 실패가 기존 세 필드의 정확도 분모나 결과를 바꾸지 않게 따로 채점한다.
        scored = [dict(row, success=row["state_success"]) for row in document["predictions"]]
        document.update(base_score=score(scored, annotations), environment_after=environment(),
                        completed_at=datetime.now(timezone.utc).isoformat())
        save(folder / "predictions.json", document)
    finally:
        if model is not None:
            model.close()
        if monitor is not None:
            monitor.terminate()
            try:
                monitor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()
        telemetry.close()


def summarize(output):
    """반복별 속도·상태 보존과 추가 필드 원문을 집계하되 새 필드 정확도는 계산하지 않는다."""
    documents = [json.loads(path.read_text(encoding="utf-8"))
                 for path in sorted(output.glob("*/pass*/predictions.json"))]
    comparison = {"new_fields_accuracy_evaluated": False, "runs": [], "paired": []}
    all_rows = []
    for doc in documents:
        rows = doc["predictions"]
        comparison["runs"].append({
            "condition": doc["condition"], "repeat": doc["repeat"], "requests": len(rows),
            "success": sum(row["success"] for row in rows), "base_score": doc["base_score"],
            "file_to_output": stats([row["file_to_output_ms"] for row in rows]),
            "within_1sec": sum(row["file_to_output_ms"] <= 1000 for row in rows),
            "per_query": {field: stats([call["inference_ms"] for row in rows for call in row["raw_calls"]
                                        if call["field"] == field])
                          for field in ("people", "equipment", "path", "travel_area_objects", "occupancy")},
            "objects_distribution": dict(Counter(
                json.dumps(row.get("additions", {}).get("travel_area_objects")) for row in rows))
                if doc["condition"] == "extended" else None,
            "occupancy_distribution": dict(Counter(
                row.get("additions", {}).get("occupancy", "failed") for row in rows))
                if doc["condition"] == "extended" else None,
            "consistency_flags": [{"image_number": row["image_number"], "flags": row["consistency_flags"]}
                                  for row in rows if row.get("consistency_flags")],
        })
        for row in rows:
            all_rows.append({
                "condition": doc["condition"], "repeat": doc["repeat"], "image_number": row["image_number"],
                "success": row["success"], **row.get("states", {}),
                "travel_area_objects": json.dumps(row.get("additions", {}).get("travel_area_objects")),
                "occupancy": row.get("additions", {}).get("occupancy", ""),
                "file_to_output_ms": row["file_to_output_ms"],
                "pipeline_ms": row["pipeline_ms"],
                "consistency_flags": ",".join(row.get("consistency_flags", [])),
                "raw_responses": json.dumps([c.get("response") for c in row["raw_calls"]]),
            })
    for repeat in sorted({doc["repeat"] for doc in documents}):
        runs = {doc["condition"]: doc for doc in documents if doc["repeat"] == repeat}
        if set(runs) != {"baseline", "extended"}:
            continue
        baseline, extended = runs["baseline"], runs["extended"]
        assert baseline["base_queries"] == extended["base_queries"]
        assert baseline["base_policy"] == extended["base_policy"]
        assert baseline["settings"] == extended["settings"]
        pairs = []
        for left, right in zip(baseline["predictions"], extended["predictions"], strict=True):
            assert left["image_number"] == right["image_number"]
            same_image = left.get("preprocessing") == right.get("preprocessing")
            pairs.append({"image_number": left["image_number"], "same_image": same_image,
                          "same_states": left.get("states") == right.get("states")})
        comparison["paired"].append({"repeat": repeat, "pairs": pairs,
                                     "states_equal": sum(p["same_states"] for p in pairs),
                                     "all_inputs_equal": all(p["same_image"] for p in pairs)})
    save(output / "comparison.json", comparison)
    if all_rows:
        with (output / "all_responses.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=("baseline", "extended"))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--numbers", nargs="+", type=int)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.summarize:
        summarize(args.output_dir)
    elif args.condition:
        run_condition(args)
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        # 조건마다 모델을 새로 로드하고 두 번째 반복은 순서를 뒤집어 캐시·실행 순서 편향을 줄인다.
        for repeat, conditions in ((1, ("baseline", "extended")), (2, ("extended", "baseline"))):
            for condition in conditions:
                command = [sys.executable, __file__, "--condition", condition, "--repeat", str(repeat),
                           "--output-dir", str(args.output_dir)]
                if args.numbers:
                    command.extend(["--numbers", *map(str, args.numbers)])
                with (args.output_dir / f"{condition}_pass{repeat}.log").open("w", encoding="utf-8") as log:
                    subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                LOGGER.info("%s %s회 완료", condition, repeat)
        summarize(args.output_dir)


if __name__ == "__main__":
    main()
