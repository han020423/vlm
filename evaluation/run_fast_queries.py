"""사람·장비·경로 질의를 동일 프레임에 실행해 정확도와 합산 시간을 비교한다."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fast_state import encode_file
from src.fast_queries import PATH_MODES, query_settings, query_policy, infer_queries, prepare_queries
from evaluation.run_fast_state_matrix import score, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-edge", type=int, default=512)
    parser.add_argument("--path-mode", choices=PATH_MODES, default="obstruction")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.image_edge < 1:
        parser.error("양의 이미지 크기가 필요합니다.")
    annotations_path = ROOT/"data/evaluation50_states_confirmed_20261014/annotations.json"
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    if not annotations.get("approved_for_evaluation"):
        parser.error("평가 정답 승인이 필요합니다.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    document = {"condition": "queries"+str(args.image_edge), "image_edge": args.image_edge,
                "queries": query_settings(args.path_mode), "path_mode": args.path_mode,
                "query_policy": query_policy(args.path_mode),
                "predictions": [], "new_inference_performed": True,
                "annotations_sha256": hashlib.sha256(annotations_path.read_bytes()).hexdigest(),
                "reuse_context": False, "same_image_encoder_cache_intentional": True,
                "latency_scope": "원본 읽기·전처리·모든 model.chat·상태 결합 포함. 모델 로딩·채점·결과 저장 제외."}
    from experimental.server import LLM, SamplingParams
    model = None
    try:
        tick = time.perf_counter()
        model = LLM(model=str(ROOT/"models/qwen3vl2b_int4_awq_128"), cache_dir=str(ROOT/"models/edgellm"),
                    engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                    max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
        prepare_queries(model, args.path_mode)
        document.update(load_seconds=time.perf_counter()-tick, bundle_dir=str(model.bundle_dir))
        with (args.output_dir/"responses.jsonl").open("w", encoding="utf-8") as stream:
            for index, entry in enumerate(annotations["images"]):
                path = (annotations_path.parent/entry["file"]).resolve()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != entry["image_sha256"]:
                    raise ValueError("원본 이미지가 정답과 다릅니다.")
                row = {"image_number": entry["number"], "image_sha256": digest,
                       "success": False, "first_request": index == 0}
                tick = time.perf_counter()
                try:
                    uri, metadata = encode_file(path, args.image_edge, "opencv_area")
                    prepared = time.perf_counter()
                    states, calls = infer_queries(model, SamplingParams, uri, args.path_mode)
                    row.update(states=states, raw_calls=calls, success=True, preprocessing=metadata,
                               preprocess_ms=(prepared-tick)*1000,
                               inference_ms=(time.perf_counter()-prepared)*1000)
                except Exception as error:
                    row["error"] = f"{type(error).__name__}: {error}"
                row["pipeline_ms"] = (time.perf_counter()-tick)*1000
                document["predictions"].append(row)
                stream.write(json.dumps(row, ensure_ascii=False)+"\n")
                stream.flush()
                print(f"queries{args.image_edge} image={entry['number']} {row['pipeline_ms']:.0f}ms {row.get('states',row.get('error'))}", flush=True)
        document["score"] = score(document["predictions"], annotations)
        write(args.output_dir/"predictions.json", document)
        write(args.output_dir/"summary.json", document["score"])
    finally:
        if model is not None:
            model.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
