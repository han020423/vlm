"""저장한 실제 영상 응답의 모델 설정·상태·프레임 시각·실측 지연을 검산한다."""

import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fast_state import prompt_settings
from src.fast_queries import query_settings, query_policy, states_from_calls, ENSEMBLE_MODE
from src.semantic import parse_keyed_response


def verify(directory):
    session = json.loads((directory/"session.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (directory/"responses.jsonl").read_text(encoding="utf-8").splitlines()]
    expected, guide = prompt_settings(session.get("prompt_name", "original"))
    assert rows and session["backend"] == "edgellm"
    separate = session.get("state_mode", "joint") == "separate"
    if separate:
        assert session["prompt"] is None and session["guided_decoding"] is None
        queries = query_settings(session["path_mode"])
        assert session["queries"] == json.loads(json.dumps(queries))
        if session["path_mode"] == ENSEMBLE_MODE:
            assert session["query_policy"] == query_policy(session["path_mode"])
    else:
        assert session["prompt"] == expected and session["guided_decoding"] == list(guide)
    assert session["precision"] == "INT4_AWQ_W4A16_group128"
    assert session["temperature"] == 0 and session["seed"] == 1 and not session["reuse_context"]
    assert not session["rag_enabled"]
    previous = None
    for row in rows:
        assert row["backend"] == "edgellm" and row["success"]
        assert row["finish_reason"] == "stop"
        assert row["states"] == parse_keyed_response(row["response"], True, omit_visibility=True)
        if separate:
            assert row["response_origin"] == ("joined_three_model_calls" if len(row["raw_calls"]) == 3 else "joined_four_model_calls")
            assert row["states"] == states_from_calls(row["raw_calls"], session["path_mode"])
        assert abs(row["video_seconds"]-row["frame_index"]/session["source_fps"]) < 1e-6
        assert max(row["preprocessing"]["sent_size"]) <= session["image_edge"]
        assert row["frame_to_output_ms"]+.5 >= row["pipeline_ms"] >= row["inference_ms"] > 0
        current = (row["loop_index"], row["frame_index"])
        assert previous is None or current > previous
        previous = current
    metrics = ["inference_ms", "pipeline_ms", "frame_to_output_ms"]
    return {"directory": str(directory.resolve()), "count": len(rows), "failures": 0,
        "last_video_seconds": rows[-1]["video_seconds"], "settings_frames_responses_verified": True,
        "first_request_included": True,
        "stats": {metric: {"mean": statistics.mean(row[metric] for row in rows),
            "min": min(row[metric] for row in rows), "max": max(row[metric] for row in rows)} for metric in metrics}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"verified_runs": [verify(directory) for directory in args.directories]}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
