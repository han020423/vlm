"""차단 검출·정상 통로 오판·지연이 함께 개선됐는지 원본 응답으로 검산한다."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fast_queries import ENSEMBLE_MODE, query_settings, query_policy, states_from_calls, word_token_id
from evaluation.run_fast_state_matrix import score, stats, write
from evaluation.verify_video_live import verify


def path_metrics(scored):
    matrix = scored["confusion"]["path"]
    blocked, clear = matrix.get("blocked_suspected", {}), matrix.get("clear", {})
    tp, fp = blocked.get("blocked_suspected", 0), clear.get("blocked_suspected", 0)
    recall = tp/sum(blocked.values()) if blocked else None
    clear_recall = clear.get("clear", 0)/sum(clear.values()) if clear else None
    return {"blocked_true": tp, "blocked_total": sum(blocked.values()), "false_blocked": fp,
            "clear_total": sum(clear.values()), "correct_clear": clear.get("clear", 0),
            "recall": recall, "false_blocked_rate": fp/sum(clear.values()) if clear else None,
            "precision": tp/(tp+fp) if tp+fp else None,
            "balanced_accuracy": (recall+clear_recall)/2 if recall is not None and clear_recall is not None else None}


def passes_accuracy_gate(candidate, baseline):
    """전부 열림이나 미판정 증가만으로 오판 감소 조건을 통과하지 못하게 한다."""
    current, previous = path_metrics(candidate), path_metrics(baseline)
    return (candidate["failed"] == 0 and candidate["each_field_70_pass"]
            and current["recall"] >= .5 and current["recall"] > previous["recall"]
            and current["false_blocked_rate"] < previous["false_blocked_rate"]
            and current["correct_clear"]/current["clear_total"] > previous["correct_clear"]/previous["clear_total"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=ROOT/"results/path_improve_20261015")
    args = parser.parse_args()
    annotation_path = ROOT/"data/evaluation50_states_confirmed_20261014/annotations.json"
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(annotation_path.read_bytes()).hexdigest()
    baseline_path = ROOT/"results/fast_state_20261015/confirmed/pass1/predictions.json"
    baseline_doc = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline = score(baseline_doc["predictions"], annotations)
    old = {r["image_number"]: r for r in baseline_doc["predictions"]}
    policy = query_policy(ENSEMBLE_MODE)
    all_rows, passes, previous = [], [], None
    for index in (1, 2, 3):
        source = args.result_root/f"confirmed/pass{index}/predictions.json"
        document = json.loads(source.read_text(encoding="utf-8"))
        assert document["annotations_sha256"] == digest
        assert document["path_mode"] == ENSEMBLE_MODE and document["image_edge"] == 512
        assert document["query_policy"] == policy
        assert document["queries"] == json.loads(json.dumps(query_settings(ENSEMBLE_MODE)))
        rows = document["predictions"]
        assert len(rows) == 50 and {r["image_number"] for r in rows} == set(old)
        current = {}
        for row in rows:
            reference = old[row["image_number"]]
            assert row["success"] and row["states"] == states_from_calls(row["raw_calls"], ENSEMBLE_MODE)
            assert row["image_sha256"] == row["preprocessing"]["source_sha256"] == reference["image_sha256"]
            assert row["preprocessing"]["sent_sha256"] == reference["preprocessing"]["sent_sha256"]
            for f in ("people", "equipment"):
                assert row["states"][f] == reference["states"][f]
            for call in row["raw_calls"]:
                expected = policy["word_biases"].get(call["field"], {})
                assert call["word_bias"] == expected
                ids = {str(word_token_id(str(ROOT/"models/qwen3vl2b_int4_awq_128"), word)): value
                       for word, value in expected.items()}
                assert call["logit_bias"] == ids
            assert row["pipeline_ms"] >= row["inference_ms"] > 0
            current[row["image_number"]] = row["states"]
        if previous is not None:
            assert current == previous
        previous = current
        scored = score(rows, annotations)
        assert scored == document["score"]
        assert passes_accuracy_gate(scored, baseline)
        passes.append({"pass": index, "score": scored, "path_metrics": path_metrics(scored),
                       "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
        all_rows.extend(rows)
    combined = score(all_rows, annotations)
    video_directory = args.result_root/"video_gui"
    video = verify(video_directory)
    session = json.loads((video_directory/"session.json").read_text(encoding="utf-8"))
    assert session["display_ready"] and session["path_mode"] == ENSEMBLE_MODE
    assert session["transport"] == "shared_memory" and session["preprocess"] == "opencv_area"
    video_rows = [json.loads(line) for line in (video_directory/"responses.jsonl").read_text(encoding="utf-8").splitlines()]
    video_stats = {field: stats([r[field] for r in video_rows])
                   for field in ("preprocess_ms", "inference_ms", "pipeline_ms", "frame_to_output_ms")}
    result = {"annotations_sha256": digest, "baseline": baseline, "baseline_path": path_metrics(baseline),
        "passes": passes, "combined": combined, "per_50_images_path": passes[0]["path_metrics"],
        "accuracy_improvement_pass": passes_accuracy_gate(passes[0]["score"], baseline),
        "static_speed_pass": combined["pipeline_all"]["mean_ms"] <= 700,
        "video_speed_pass": video_stats["pipeline_ms"]["mean_ms"] <= 700,
        "video": video, "video_stats": video_stats, "distinct_images": 50, "repeated_requests": 150,
        "repeat_predictions_identical": True, "independent_holdout_test": False,
        "scope": "같은 50장의 개발용 보정·후보 비교. 별도 영상의 독립 정확도 검증이 아님.",
        "source_sha256": {relative: hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() for relative in
            ("src/path_queries.py", "src/fast_queries.py", "scripts/run_video_vlm.py", "scripts/run_video_fast.sh")}}
    write(args.result_root/"verification.json", result)
    print(json.dumps({k: result[k] for k in ("accuracy_improvement_pass", "static_speed_pass", "video_speed_pass",
        "baseline_path", "per_50_images_path", "video_stats")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
