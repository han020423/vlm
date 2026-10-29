"""설명 추가 실행이 분석한 정확히 같은 영상 프레임을 기존 상태형으로 재검증한다."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fast_queries import infer_queries, prepare_queries, query_settings, query_policy
from src.fast_state import encode_query_frames


def read_rows(folder):
    return [json.loads(line) for line in (folder/"responses.jsonl").read_text(encoding="utf-8").splitlines()]


def live_metrics(rows):
    """실패도 지연 집계에 포함하며 형식 성공과 이미지 정확도를 혼동하지 않는다."""
    times = sorted(r["frame_to_output_ms"] for r in rows)
    return {
        "requests": len(rows), "processing_success": sum(r["success"] for r in rows),
        "state_success": sum(r.get("state_success", r["success"]) for r in rows),
        "mean_inference_ms": statistics.mean(r["inference_ms"] for r in rows),
        "mean_state_inference_ms": statistics.mean(r.get("state_inference_ms", r["inference_ms"]) for r in rows),
        "mean_summary_ms": statistics.mean(r.get("summary_inference_ms", 0) for r in rows),
        "mean_frame_to_output_ms": statistics.mean(times),
        "min_frame_to_output_ms": min(times), "max_frame_to_output_ms": max(times),
        "p95_frame_to_output_ms": times[max(0, int(len(times)*.95+.999999)-1)],
        "within_1sec": sum(t <= 1000 for t in times),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--appended", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import cv2
    from experimental.server import LLM, SamplingParams
    baseline_session = json.loads((args.baseline/"session.json").read_text())
    session = json.loads((args.appended/"session.json").read_text())
    # 상태 설정 차이를 놓친 채 비교하지 않도록 실행 기록과 현행 코드를 대조한다.
    for key in ("video", "checkpoint", "bundle_dir", "precision", "image_edge", "preprocess",
                "transport", "path_mode", "queries", "query_policy", "temperature", "seed", "reuse_context"):
        assert baseline_session[key] == session[key], key
    assert session["queries"] == json.loads(json.dumps(query_settings("path512_v2")))
    assert session["query_policy"] == query_policy("path512_v2")
    baseline, appended = read_rows(args.baseline), read_rows(args.appended)
    args.output.mkdir(parents=True, exist_ok=False)
    model = LLM(model=session["checkpoint"], cache_dir=session["engine_cache"],
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    capture = cv2.VideoCapture(session["video"])
    verified = []
    try:
        prepare_queries(model, "path512_v2")
        with (args.output/"paired.jsonl").open("w", encoding="utf-8") as stream:
            for source in appended:
                if not source.get("state_success"):
                    continue
                assert capture.set(cv2.CAP_PROP_POS_FRAMES, source["frame_index"])
                ok, frame = capture.read()
                assert ok, source["frame_index"]
                uri, meta = encode_query_frames(frame, 512, "opencv_area", "path512_v2")
                assert meta["sent_sha256"] == source["preprocessing"]["sent_sha256"]
                uri_hash = hashlib.sha256(uri.encode()).hexdigest()
                assert all(call["image_uri_sha256"] == uri_hash for call in source["raw_calls"])
                assert source["summary_image_uri_sha256"] == uri_hash
                started = time.perf_counter()
                states, calls = infer_queries(model, SamplingParams, uri, "path512_v2")
                row = dict(frame_index=source["frame_index"], video_seconds=source["video_seconds"],
                           image_hash_verified=True, baseline_states=states, appended_states=source["states"],
                           states_equal=states == source["states"], raw_calls=calls,
                           replay_state_ms=(time.perf_counter()-started)*1000,
                           summary=source.get("summary_response"), summary_success=source["summary_success"])
                verified.append(row)
                stream.write(json.dumps(row, ensure_ascii=False)+"\n")
                stream.flush()
                print(source["frame_index"], row["states_equal"], flush=True)
                if len(verified) == 1:
                    cv2.imwrite(str(args.output/"first_analyzed_frame.jpg"), frame)
    finally:
        capture.release()
        model.close()
    with (args.output/"paired.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        columns = ("frame_index", "video_seconds", "states_equal", "baseline_states", "appended_states",
                   "summary_success", "summary")
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(verified)
    report = dict(baseline=live_metrics(baseline), appended=live_metrics(appended),
                  settings_match=True, replay_frames=len(verified),
                  states_equal_count=sum(r["states_equal"] for r in verified),
                  all_image_hashes_match=True, accuracy_evaluated=False,
                  note="실시간 두 실행은 처리 속도가 달라 분석 프레임이 다르며, 상태 보존은 동일 프레임 재검증으로 별도 확인한다.")
    (args.output/"comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
