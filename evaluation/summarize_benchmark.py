"""기존 Benchmark JSON을 모아 실행 결과와 Latency 비교표를 생성한다.

실행 성공률을 정확도로 해석하지 않으며, 원본 결과는 변경하지 않는다.
"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def percentile_nearest_rank(values, percentile):
    """가장 가까운 상위 순위의 관측값을 반환한다. 빈 목록은 측정값 없음이다."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * percentile / 100) - 1)]


def summarize_document(path, experiment, power_mode=None):
    """이미지별 원본 측정값을 요약하고 실패·빈 응답·생성 상한을 따로 센다."""
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    predictions = document["predictions"]
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("평가 결과가 비어 있거나 형식이 잘못되었습니다: %s" % path)
    latencies = []
    for item in predictions:
        value = item.get("latency_ms")
        if item.get("success") and value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("유효하지 않은 Latency입니다: %s" % path)
            latencies.append(value)
    success_count = sum(bool(item.get("success")) for item in predictions)
    if document.get("total_images", len(predictions)) != len(predictions):
        raise ValueError("전체 이미지 수와 결과 개수가 다릅니다: %s" % path)
    if document.get("success_count", success_count) != success_count:
        raise ValueError("성공 개수와 이미지별 결과가 다릅니다: %s" % path)
    tokens = [item["generated_tokens"] for item in predictions
              if item.get("success") and isinstance(item.get("generated_tokens"), (int, float))]
    cap = document.get("generation", {}).get("max_new_tokens")

    def seconds(value):
        return round(value / 1000, 6) if value is not None else None

    row = {
        "experiment": experiment,
        "power_mode": power_mode,
        "model": document["model"],
        "model_id": document["model_id"],
        "runtime": document.get("runtime", "PyTorch"),
        "skip_chat_parsing": document.get("skip_chat_parsing", False),
        "grammar_transport": document.get("grammar_transport"),
        "dtype": document.get("dtype"),
        "image_max_edge": document.get("image_max_edge"),
        "total_images": len(predictions),
        "success_count": success_count,
        "failure_count": len(predictions) - success_count,
        "measured_latency_count": len(latencies),
        "mean_latency_s": seconds(statistics.mean(latencies)) if latencies else None,
        "median_latency_s": seconds(statistics.median(latencies)) if latencies else None,
        "p95_latency_s": seconds(percentile_nearest_rank(latencies, 95)),
        "min_latency_s": seconds(min(latencies)) if latencies else None,
        "max_latency_s": seconds(max(latencies)) if latencies else None,
        "load_latency_s": seconds(document.get("load_latency_ms")),
        "mean_generated_tokens": round(statistics.mean(tokens), 3) if tokens else None,
        "mean_generation_s": seconds(statistics.mean([
            item["generation_latency_ms"] for item in predictions
            if isinstance(item.get("generation_latency_ms"), (int, float))
        ])) if any(isinstance(item.get("generation_latency_ms"), (int, float)) for item in predictions) else None,
        "mean_postprocess_ms": round(statistics.mean([
            item["postprocess_latency_ms"] for item in predictions
            if isinstance(item.get("postprocess_latency_ms"), (int, float))
        ]), 3) if any(isinstance(item.get("postprocess_latency_ms"), (int, float)) for item in predictions) else None,
        "max_new_tokens": cap,
        # 생성 상한 도달과 실제 답변의 완결 여부는 별도로 평가한다.
        "token_limit_reached_count": sum(value >= cap for value in tokens) if cap is not None else None,
        "finish_reason_length_count": sum(item.get("finish_reason") == "length" for item in predictions),
        "empty_response_count": sum(not (item.get("response") or "").strip() for item in predictions),
        "source_json": str(path.resolve()),
    }
    if any("semantic_success" in item for item in predictions):
        row.update(
            semantic_profile=document.get("semantic_profile", "full"),
            semantic_grammar=document.get("semantic_grammar"),
            warmup_enabled=document.get("warmup_enabled", False),
            semantic_success_count=sum(bool(item.get("semantic_success")) for item in predictions),
        )
        review_path = path.parent / "review/review.json"
        if review_path.is_file():
            review = json.loads(review_path.read_text(encoding="utf-8-sig"))
            # 개별 필드의 원본 판단과 검증을 통과한 최종 판단을 혼동하지 않도록 분리한다.
            raw = review.get("raw_state_diagnostics", {}).get("counts", {})
            for label, field in (("people", "person_presence"), ("visibility", "visibility_degraded")):
                valid = review["event_counts"][field]
                row[label + "_validated_matches"] = valid["tp"] + valid["tn"]
                row[label + "_known_reference_count"] = sum(valid[key] for key in (
                    "tp", "fp", "fn", "tn", "prediction_unknown", "prediction_failed", "identity_unverified"))
                diagnosis = raw.get(field)
                row[label + "_raw_matches"] = diagnosis["matched"] if diagnosis else None
                row[label + "_raw_unknown_agreements"] = diagnosis["unknown_reference_agreements"] if diagnosis else None
                row[label + "_reference_unknown_count"] = diagnosis["reference_unknown"] if diagnosis else None
            row["source_review"] = str(review_path.resolve())
            equipment = raw.get("equipment_presence")
            if equipment:
                row["equipment_raw_matches"] = equipment["matched"]
                row["equipment_known_positive_reference_count"] = sum(equipment[key] for key in (
                    "matched", "mismatched", "prediction_unknown", "prediction_failed", "identity_unverified"))
                row["equipment_reference_unassessed_count"] = equipment["unassessed"]
    return row


def main():
    """여러 평가 폴더를 읽고 재현 가능한 JSON/CSV 비교표를 저장한다."""
    parser = argparse.ArgumentParser(description="VLM Benchmark 결과 요약")
    parser.add_argument("--input-root", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows, seen = [], set()
    for root in args.input_root:
        if not root.is_dir():
            parser.error("입력 폴더가 없습니다: %s" % root)
        environment_path = root / "environment.json"
        if not environment_path.is_file() and (root.parent / "environment.json").is_file():
            # 동일 실험 아래의 조건별 폴더가 공유하는 실측 환경 정보를 재사용한다.
            environment_path = root.parent / "environment.json"
        environment = json.loads(environment_path.read_text(encoding="utf-8-sig")) if environment_path.exists() else {}
        paths = sorted(root.rglob("predictions.json"))
        if not paths:
            parser.error("predictions.json이 없습니다: %s" % root)
        for path in paths:
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            rows.append(summarize_document(path, root.name, environment.get("power_mode")))
    output = {
        "notes": [
            "성공은 코드 실행의 성공이며 응답 내용의 정확도가 아니다.",
            "P95는 nearest-rank 방식이다. 12건에서는 최대값이며 장기 분포를 보장하지 않는다.",
            "실패하거나 측정하지 않은 Latency는 제외하며 측정 건수를 별도로 기록한다.",
            "모델·Prompt·전처리·출력 길이·전력·런타임이 다른 조건의 속도를 동일시하지 않는다.",
            "생성 상한 도달과 답변 완결성은 별도로 확인한다. 정확도·환각률은 집계하지 않는다.",
        ],
        "results": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        # 과거 일반 응답과 새 시멘틱 응답을 한 번에 요약해도 필드 차이를 보존한다.
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print("%s / %s: 성공 %s/%s, 평균 %s초, 중앙값 %s초" % (
            row["experiment"], row["model"], row["success_count"], row["total_images"],
            row["mean_latency_s"], row["median_latency_s"]))


if __name__ == "__main__":
    main()
