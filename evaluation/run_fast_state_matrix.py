"""동일 AWQ 모델에서 입력·프롬프트 후보를 비교하고 승인된 정답으로 따로 채점한다."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fast_state import encode_file, prompt_settings
from src.semantic import parse_keyed_response

FIELDS = ("people", "equipment", "path")
CONDITIONS = {
    "baseline512": ("original", "pil_lanczos", 512),
    "area512": ("original", "opencv_area", 512),
    "fast512": ("fast_v2", "opencv_area", 512),
    "compact512": ("fast_compact", "opencv_area", 512),
    "fast640": ("fast_v2", "opencv_area", 640),
    "compact640": ("fast_compact", "opencv_area", 640),
    "fast768": ("fast_v2", "opencv_area", 768),
    "original640": ("original", "opencv_area", 640),
    "equipment512": ("equipment_v1", "opencv_area", 512),
    "equipment640": ("equipment_v1", "opencv_area", 640),
    "mapped512": ("fast_mapped", "opencv_area", 512),
    "ko512": ("fast_ko", "opencv_area", 512),
}


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def stats(values):
    values = sorted(values)
    return {"n": len(values), "mean_ms": statistics.mean(values),
            "p50_ms": statistics.median(values), "p95_ms": values[max(0, (95*len(values)+99)//100-1)],
            "max_ms": values[-1]} if values else None


def score(rows, annotations):
    """실패도 분모에 포함하고 클래스 편향을 전체 일치율로 가리지 않는다."""
    truth = {e["number"]: e for e in annotations["images"]}
    matrix = {f: {} for f in FIELDS}
    correct = Counter()
    exact = failures = 0
    for row in rows:
        reference = truth[row["image_number"]]
        if row.get("image_sha256") != reference["image_sha256"]:
            raise ValueError("정답과 원본 이미지 해시가 다릅니다.")
        predicted = row.get("states") if row.get("success") else None
        failures += predicted is None
        matches = []
        for f in FIELDS:
            actual = predicted[f] if predicted else "failed"
            expected = reference["expected_states"][f]
            matrix[f].setdefault(expected, Counter())[actual] += 1
            correct[f] += actual == expected
            matches.append(actual == expected)
        exact += all(matches)
    n = len(rows)
    blocked = matrix["path"].get("blocked_suspected", {})
    clear = matrix["path"].get("clear", {})
    accuracy = {f: correct[f]/n for f in FIELDS}
    return {"requests": n, "unique_images": len({r["image_number"] for r in rows}),
            "failed": failures, "accuracy": accuracy, "correct": correct,
            "mean_field_accuracy": sum(correct.values())/(3*n), "exact_three_accuracy": exact/n,
            "confusion": matrix, "each_field_70_pass": all(v >= .7 for v in accuracy.values()),
            "blocked_recall": blocked.get("blocked_suspected", 0)/sum(blocked.values()) if blocked else None,
            "clear_false_blocked_rate": clear.get("blocked_suspected", 0)/sum(clear.values()) if clear else None,
            "pipeline_all": stats([r["pipeline_ms"] for r in rows]),
            "pipeline_steady": stats([r["pipeline_ms"] for r in rows if not r.get("first_request")]),
            "preprocess": stats([r["preprocess_ms"] for r in rows if "preprocess_ms" in r]),
            "inference": stats([r["inference_ms"] for r in rows if "inference_ms" in r])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS)[:4])
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--numbers", nargs="+", type=int)
    parser.add_argument("--checkpoint", type=Path, default=ROOT/"models/qwen3vl2b_int4_awq_128")
    parser.add_argument("--engine-cache", type=Path, default=ROOT/"models/edgellm")
    parser.add_argument("--annotations", type=Path, default=ROOT/"data/evaluation50_states_confirmed_20261014/annotations.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or len(set(args.conditions)) != len(args.conditions):
        parser.error("반복 횟수 또는 조건 중복을 확인하세요.")
    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    if not annotations.get("approved_for_evaluation"):
        parser.error("승인된 평가 정답이 필요합니다.")
    entries = annotations["images"]
    if args.numbers:
        if len(set(args.numbers)) != len(args.numbers) or not set(args.numbers).issubset({e["number"] for e in entries}):
            parser.error("평가 번호가 중복되거나 존재하지 않습니다.")
        entries = [e for e in entries if e["number"] in args.numbers]
    # 정답값은 채점 함수에만 전달하고 모델 메시지에는 이미지와 고정 프롬프트만 넣는다.
    paths = {e["number"]: (args.annotations.parent/e["file"]).resolve() for e in entries}
    for e in entries:
        if hashlib.sha256(paths[e["number"]].read_bytes()).hexdigest() != e["image_sha256"]:
            raise ValueError("평가 원본 파일이 정답과 다릅니다.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary = {"created_at": datetime.now(timezone.utc).isoformat(), "new_inference_performed": True,
        "annotations_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
        "scope": "기존 승인 사진의 개발용 비교. 반복은 독립된 새 이미지가 아님.",
        "targets": {"each_field_accuracy": .7, "mean_pipeline_ms": 700},
        "conditions": {}, "timing_note": "동일 런타임에서 재사용한 이미지는 인코더 캐시가 적용될 수 있음. 최종 속도 판정은 조건 하나·반복 하나를 새 프로세스에서 실행한 결과만 사용."}
    from experimental.server import LLM, SamplingParams
    model = None
    try:
        started = time.perf_counter()
        model = LLM(model=str(args.checkpoint), cache_dir=str(args.engine_cache),
                    engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                    max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
        summary.update(load_seconds=time.perf_counter()-started, bundle_dir=str(model.bundle_dir))
        for name in args.conditions:
            prompt_name, method, edge = CONDITIONS[name]
            prompt, guide = prompt_settings(prompt_name)
            document = {"condition": name, "prompt_name": prompt_name, "prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "preprocess_method": method, "image_edge": edge, "guided_decoding": guide,
                "max_new_tokens": 128, "max_image_tokens": 768, "temperature": 0, "seed": 1,
                "reuse_context": False, "rag_enabled": False, "predictions": [],
                "latency_scope": "원본 읽기·디코딩·축소·PNG/base64·model.chat·파싱 포함. 모델 로딩·채점·결과 저장·IPC 제외."}
            with (args.output_dir/(name+".jsonl")).open("w", encoding="utf-8") as stream:
                for repeat in range(args.repeat):
                    for index, entry in enumerate(entries):
                        path = paths[entry["number"]]
                        row = {"image_number": entry["number"], "pass": repeat+1,
                            "image_sha256": entry["image_sha256"], "first_request": repeat == 0 and index == 0,
                            "success": False}
                        tick = time.perf_counter()
                        try:
                            uri, meta = encode_file(path, edge, method)
                            prepared = time.perf_counter()
                            messages = [{"role": "user", "content": [
                                {"type": "image_url", "image_url": {"url": uri}},
                                {"type": "text", "text": prompt}]}]
                            reply = model.chat(messages, SamplingParams(max_tokens=128, temperature=0,
                                top_k=-1, seed=1, reuse_context=False, guided_decoding=guide))
                            inferred = time.perf_counter()
                            row.update(response=reply.text, finish_reason=reply.finish_reason,
                                generated_tokens=len(reply.token_ids), prompt_tokens=reply.prompt_tokens,
                                preprocessing=meta, preprocess_ms=(prepared-tick)*1000,
                                inference_ms=(inferred-prepared)*1000)
                            if reply.finish_reason != "stop":
                                raise ValueError("정상 종료되지 않은 모델 응답")
                            row.update(states=parse_keyed_response(reply.text, True, omit_visibility=True), success=True)
                        except Exception as error:
                            row.update(error=f"{type(error).__name__}: {error}")
                        row["pipeline_ms"] = (time.perf_counter()-tick)*1000
                        document["predictions"].append(row)
                        stream.write(json.dumps(row, ensure_ascii=False)+"\n")
                        stream.flush()
                        print(f"{name} pass={repeat+1} image={entry['number']} {row['pipeline_ms']:.0f}ms {row.get('response',row.get('error'))}", flush=True)
            document["score"] = score(document["predictions"], annotations)
            document["score"]["mean_700ms_pass"] = document["score"]["pipeline_all"]["mean_ms"] <= 700
            write(args.output_dir/(name+".json"), document)
            summary["conditions"][name] = document["score"]
            write(args.output_dir/"summary.json", summary)
    finally:
        if model is not None:
            model.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
