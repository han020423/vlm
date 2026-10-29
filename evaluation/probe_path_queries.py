"""경로 질문만 탐색한다. 사람·장비 기존 응답을 재사용하므로 전체 성능 측정과 구분한다."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fast_state import encode_file
from src.path_queries import CANDIDATES, path_setting
from evaluation.run_fast_state_matrix import score, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs="+", choices=CANDIDATES, default=list(CANDIDATES))
    parser.add_argument("--image-edge", type=int, default=512)
    parser.add_argument("--num-logprobs", type=int, default=0)
    parser.add_argument("--baseline", type=Path, default=ROOT/"results/fast_state_20261015/confirmed/pass1/predictions.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    annotations_path = ROOT/"data/evaluation50_states_confirmed_20261014/annotations.json"
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    assert annotations["approved_for_evaluation"]
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    previous = {r["image_number"]: r for r in baseline["predictions"]}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    documents = {name: {"candidate": name, "query": path_setting(name), "predictions": [],
        "image_edge": args.image_edge, "full_pipeline_timing_valid": False,
        "people_equipment_reused": True, "new_path_inference": True,
        "annotations_sha256": hashlib.sha256(annotations_path.read_bytes()).hexdigest()}
        for name in args.candidates}
    from experimental.server import LLM, SamplingParams
    model = None
    try:
        model = LLM(model=str(ROOT/"models/qwen3vl2b_int4_awq_128"), cache_dir=str(ROOT/"models/edgellm"),
                    engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                    max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
        with (args.output_dir/"responses.jsonl").open("w", encoding="utf-8") as stream:
            for entry in annotations["images"]:
                number = entry["number"]
                image = (annotations_path.parent/entry["file"]).resolve()
                uri, metadata = encode_file(image, args.image_edge, "opencv_area")
                assert metadata["source_sha256"] == entry["image_sha256"] == previous[number]["image_sha256"]
                for name in args.candidates:
                    _, prompt, labels = path_setting(name)
                    row = {"candidate": name, "image_number": number, "image_sha256": entry["image_sha256"],
                           "success": False, "preprocessing": metadata}
                    tick = time.perf_counter()
                    try:
                        reply = model.chat([{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": prompt}]}],
                            SamplingParams(max_tokens=8, temperature=0, top_k=-1, seed=1, reuse_context=False,
                                num_logprobs=args.num_logprobs,
                                guided_decoding=("regex", "("+"|".join(labels)+")")))
                        row.update(response=reply.text, finish_reason=reply.finish_reason,
                                   generated_tokens=len(reply.token_ids), prompt_tokens=reply.prompt_tokens)
                        if args.num_logprobs:
                            row["logprobs"] = [[asdict(p) for p in step] for step in reply.logprobs]
                        if reply.finish_reason != "stop" or reply.text not in labels:
                            raise ValueError("경로 응답이 정상 종료되지 않았습니다.")
                        states = {k: previous[number]["states"][k] for k in ("people", "equipment")}
                        states["path"] = labels[reply.text]
                        row.update(success=True, states=states)
                    except Exception as error:
                        row["error"] = f"{type(error).__name__}: {error}"
                    row["pipeline_ms"] = (time.perf_counter()-tick)*1000
                    documents[name]["predictions"].append(row)
                    stream.write(json.dumps(row, ensure_ascii=False)+"\n")
                    stream.flush()
                    print(name, number, row.get("response", row.get("error")), round(row["pipeline_ms"]), flush=True)
        summary = {"full_pipeline_timing_valid": False, "conditions": {}}
        for name, document in documents.items():
            scored = score(document["predictions"], annotations)
            scored.pop("pipeline_all")
            scored.pop("pipeline_steady")
            document["score"] = scored
            summary["conditions"][name] = scored
            write(args.output_dir/(name+".json"), document)
        write(args.output_dir/"summary.json", summary)
    finally:
        if model is not None:
            model.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
