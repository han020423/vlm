"""선택한 속도 설정의 세 반복·모델 원문·정답 해시·영상 지연을 검산한다."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.run_fast_state_matrix import score, stats, write
from evaluation.verify_video_live import verify
from src.fast_queries import query_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=ROOT/"results/fast_state_20261015")
    args = parser.parse_args()
    annotation_path = ROOT/"data/evaluation50_states_confirmed_20261014/annotations.json"
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(annotation_path.read_bytes()).hexdigest()
    all_rows, passes, previous = [], [], None
    for index in (1, 2, 3):
        path = args.result_root/f"confirmed/pass{index}/predictions.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["annotations_sha256"] == digest
        assert document["path_mode"] == "simple" and document["image_edge"] == 512
        assert document["queries"] == json.loads(json.dumps(query_settings("simple")))
        rows = document["predictions"]
        assert len(rows) == 50 and len({r["image_number"] for r in rows}) == 50
        current = {}
        for row in rows:
            assert row["success"] and len(row["raw_calls"]) == 3
            assert row["preprocessing"]["source_sha256"] == row["image_sha256"]
            for call, (field, _, labels) in zip(row["raw_calls"], query_settings("simple")):
                assert call["field"] == field and call["finish_reason"] == "stop"
                assert row["states"][field] == labels[call["response"]]
            assert row["pipeline_ms"] >= row["inference_ms"] > 0
            current[row["image_number"]] = row["states"]
        if previous is not None:
            assert current == previous, "반복 간 상태 결과가 다릅니다."
        previous = current
        scored = score(rows, annotations)
        assert scored == document["score"]
        passes.append({"pass": index, "score": scored, "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        all_rows.extend(rows)
    combined = score(all_rows, annotations)
    video_directory = args.result_root/"video_final_gui"
    video = verify(video_directory)
    video_rows = [json.loads(line) for line in (video_directory/"responses.jsonl").read_text(encoding="utf-8").splitlines()]
    video_stats = {field: stats([r[field] for r in video_rows])
                   for field in ("preprocess_ms", "inference_ms", "pipeline_ms", "frame_to_output_ms")}
    session = json.loads((video_directory/"session.json").read_text(encoding="utf-8"))
    assert session["display_ready"] and session["transport"] == "shared_memory"
    assert session["state_mode"] == "separate" and session["preprocess"] == "opencv_area"
    output = {"annotation_sha256": digest, "passes": passes, "combined": combined,
        "distinct_images": 50, "repeated_requests": 150, "independent_holdout_test": False,
        "repeat_predictions_identical": True, "video": video, "video_stats": video_stats,
        "accuracy_target_pass": combined["each_field_70_pass"],
        "speed_target_pass": video_stats["pipeline_ms"]["mean_ms"] <= 700,
        "scope": "50장으로 후보를 선택한 개발용 평가이며 새 현장·독립 영상의 일반화 성능이 아님.",
        "remaining_weakness": "경로 차단 재현율은 전체 경로 정확도와 별도로 확인해야 함."}
    write(args.result_root/"verification.json", output)
    print(json.dumps({k: output[k] for k in ("accuracy_target_pass", "speed_target_pass", "combined", "video_stats")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
