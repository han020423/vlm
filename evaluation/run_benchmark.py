"""
동일한 이미지 집합과 Prompt로 VLM Batch Benchmark를 실행하는 파일.

모델은 실행 시 한 번만 로드하며 이미지별 응답, 오류와 Latency를
JSON 및 CSV로 저장한다.
"""

import argparse
import csv
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


# evaluation 폴더에서 직접 실행해도 기존 src 모듈을 재사용하기 위한 경로 설정이다.
PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.inference import (  # noqa: E402
    DEFAULT_PROMPT,
    MODEL_IDS,
    configure_logging,
    create_error_result,
    load_model,
    resolve_model_id,
    run_inference,
)


from src.semantic import (
    add_semantic_arguments, resolve_semantic_arguments, attach_semantic_result,
    semantic_schema_version,
)

LOGGER = logging.getLogger("vlm.benchmark")
SEMANTIC_CSV_FIELDS = [
    "inference_success", "semantic_success", "pipeline_success", "semantic_error_type",
    "semantic_error", "semantic_forward_view_assumed", "vlm_latency_ms",
    "postprocess_latency_ms", "pipeline_latency_ms", "image_sha256", "structured_result",
    "semantic_profile",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CSV_FIELDS = [
    "image",
    "model",
    "model_id",
    "prompt",
    "response",
    "success",
    "error_type",
    "error",
    "load_latency_ms",
    "latency_ms",
    "inference_latency_ms",
    "generated_tokens",
    "peak_cuda_memory_gib",
    "runtime",
    "weight_format",
    "finish_reason",
    "prompt_tokens",
    "generation_latency_ms",
]


def find_images(
    dataset_path: Path, image_manifest: Optional[Path] = None
) -> List[Path]:
    """
    평가 디렉터리에서 지원하는 이미지 파일을 이름순으로 반환한다.

    `data/`를 전달한 경우 작업지시서 구조에 맞춰 `data/images/`를 우선 사용한다.
    """

    image_dir = (
        dataset_path / "images"
        if (dataset_path / "images").is_dir()
        else dataset_path
    )
    if not image_dir.is_dir():
        raise FileNotFoundError(f"평가 이미지 디렉터리가 없습니다: {image_dir}")

    if image_manifest is not None:
        # 기존 샘플이 함께 있어도 승인된 선정 목록만 동일 순서로 비교한다.
        document = json.loads(image_manifest.read_text(encoding="utf-8-sig"))
        entries = document.get("images")
        if not isinstance(entries, list) or not entries:
            raise ValueError("선정 목록의 images는 비어 있지 않은 배열이어야 합니다.")
        images = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
                raise ValueError("선정 목록의 각 항목에는 file 문자열이 필요합니다.")
            path = (image_manifest.parent / entry["file"]).resolve()
            try:
                path.relative_to(image_dir.resolve())
            except ValueError as error:
                raise ValueError(f"평가 이미지 폴더 밖의 경로입니다: {path}") from error
            if not path.is_file():
                raise FileNotFoundError(f"선정 이미지가 없습니다: {path}")
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError(f"지원하지 않는 이미지 확장자입니다: {path}")
            if path in images:
                raise ValueError(f"선정 목록에 중복 이미지가 있습니다: {path}")
            images.append(path)
        return images

    return sorted(
        path
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def save_results(
    output_dir: Path,
    model_name: str,
    model_id: str,
    prompt: str,
    load_latency_ms: Any,
    predictions: List[Dict[str, Any]],
    max_new_tokens: int = 128,
    device: str = "cuda:0",
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Batch 결과를 사람이 확인할 JSON과 표 형태의 CSV로 함께 저장한다."""

    output_dir.mkdir(parents=True, exist_ok=True)
    success_count = sum(1 for item in predictions if item["success"])
    document = {
        "model": model_name,
        "model_id": model_id,
        "prompt": prompt,
        "generation": {"max_new_tokens": max_new_tokens, "do_sample": False},
        "device": device,
        "dtype": "float16",
        "load_latency_ms": round(load_latency_ms, 3)
        if load_latency_ms is not None
        else None,
        "total_images": len(predictions),
        "success_count": success_count,
        "failure_count": len(predictions) - success_count,
        "predictions": predictions,
    }
    if metadata:
        # 별도 런타임의 정밀도·출처를 기존 PyTorch 결과와 혼동하지 않도록 기록한다.
        document.update(metadata)
    semantic_mode = any("semantic_success" in item for item in predictions)
    if semantic_mode:
        document["semantic_success_count"] = sum(item["semantic_success"] for item in predictions)
        document["pipeline_success_count"] = sum(item["pipeline_success"] for item in predictions)
        document["semantic_failure_count"] = len(predictions) - document["semantic_success_count"]
    (output_dir / "predictions.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    with (output_dir / "benchmark.csv").open("w", encoding="utf-8-sig", newline="") as file:
        # 상세 서버 응답은 JSON에만 보존하고 CSV는 주요 비교 필드만 저장한다.
        fields = CSV_FIELDS + SEMANTIC_CSV_FIELDS if semantic_mode else CSV_FIELDS
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for item in predictions:
            row = dict(item)
            if semantic_mode:
                row["structured_result"] = json.dumps(item["structured_result"], ensure_ascii=False)
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    """Batch Benchmark 명령행 인자를 읽는다."""

    parser = argparse.ArgumentParser(description="J4012 VLM Batch Benchmark")
    parser.add_argument("--model", choices=sorted(MODEL_IDS), required=True)
    parser.add_argument("--model-id", help="기본값 대신 사용할 Hugging Face 모델 ID")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--image-manifest", type=Path,
        help="images[].file 경로를 가진 선정 JSON 목록만 평가합니다.",
    )
    parser.add_argument("--prompt")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--cache-dir", type=Path, default=Path("models/huggingface"))
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-max-edge", type=int, default=0,
                        help="입력 이미지의 긴 변 제한(px). 0이면 원본 크기를 유지합니다.")
    parser.add_argument("--warmup", action="store_true",
                        help="첫 이미지를 한 번 준비 실행하고 본 평가에서는 제외합니다.")
    add_semantic_arguments(parser)
    args = resolve_semantic_arguments(parser.parse_args(), parser)
    if args.prompt is None:
        args.prompt = DEFAULT_PROMPT
    if args.image_max_edge < 0:
        parser.error("이미지 긴 변 제한은 0 이상이어야 합니다.")
    return args


def main() -> None:
    """선택한 모델로 평가 디렉터리의 모든 이미지를 순차 처리한다."""

    configure_logging()
    args = parse_args()
    model_id = resolve_model_id(args.model, args.model_id)

    try:
        image_paths = find_images(args.dataset, args.image_manifest)
    except (OSError, ValueError) as error:
        LOGGER.error("%s", error)
        raise SystemExit(1)

    if not image_paths:
        LOGGER.error("평가할 이미지가 없습니다: %s", args.dataset)
        raise SystemExit(1)

    predictions = []
    load_latency_ms = None
    metadata = {
        "started_at": datetime.now().astimezone().isoformat(),
        "runtime": "PyTorch", "dtype": "float16",
        "image_max_edge": args.image_max_edge, "do_sample": False,
        "semantic_enabled": args.semantic,
        "semantic_schema_version": semantic_schema_version(args.semantic_profile) if args.semantic else None,
        "semantic_profile": args.semantic_profile if args.semantic else None,
        "forward_view_assumed": args.forward_view,
        "semantic_grammar": False,
        "warmup_enabled": args.warmup, "warmup_result": None,
        "comparison_note": "PyTorch는 문법 제약 없이 greedy 생성한다. GGUF 문법 강제와 동등한 조건이 아니다.",
    }

    def infer(image_path):
        """준비 실행과 본 평가에 동일한 추론·후처리 조건을 적용한다."""
        try:
            result = run_inference(
                args.model, model_id, processor, model, image_path, args.prompt,
                args.max_new_tokens, load_latency_ms, args.device, args.image_max_edge,
            )
        except Exception as error:
            LOGGER.exception("이미지 추론 실패: %s", error)
            result = create_error_result(args.model, model_id, image_path,
                                         args.prompt, error, load_latency_ms)
        if args.semantic:
            attach_semantic_result(result, args.forward_view, args.semantic_profile)
        return result

    def save():
        save_results(args.output_root / args.model, args.model, model_id,
                     args.prompt, load_latency_ms, predictions,
                     args.max_new_tokens, args.device, metadata)
    try:
        processor, model, model_id, load_latency_ms = load_model(
            args.model,
            args.cache_dir,
            args.device,
            args.model_id,
        )
    except Exception as error:
        # 모델 로딩 실패도 결과 파일로 남겨 Batch가 실행되지 않은 원인을 보존한다.
        LOGGER.exception("모델 로딩 실패: %s", error)
        predictions = [
            create_error_result(
                args.model,
                model_id,
                image_path,
                args.prompt,
                error,
            )
            for image_path in image_paths
        ]
        if args.semantic:
            for result in predictions:
                attach_semantic_result(result, args.forward_view, args.semantic_profile)
        save_results(
            args.output_root / args.model,
            args.model,
            model_id,
            args.prompt,
            load_latency_ms,
            predictions,
            args.max_new_tokens,
            args.device,
            metadata,
        )
        raise SystemExit(1)

    if args.warmup:
        # 모델은 한 번 로드하고 초기 준비 응답은 본 평가 12장과 별도로 보존한다.
        LOGGER.info("준비 추론 시작(본 평가 제외): %s", image_paths[0].name)
        metadata["warmup_result"] = infer(image_paths[0])
        save()

    for image_path in image_paths:
        LOGGER.info("이미지 추론 시작: %s", image_path.name)
        result = infer(image_path)
        if result["success"]:
            LOGGER.info("추론 완료: %.1f ms", result["latency_ms"])
        if args.semantic:
            LOGGER.info("시멘틱 검증: %s, %s", result["semantic_success"], result["semantic_error_type"])
        predictions.append(result)
        # 긴 Batch 실행이 중단되어도 완료한 이미지의 실측 결과를 보존한다.
        save()

    output_dir = args.output_root / args.model
    save()
    success_count = sum(1 for item in predictions if item["success"])
    LOGGER.info(
        "Benchmark 완료: 성공 %d건, 실패 %d건, 결과 %s",
        success_count,
        len(predictions) - success_count,
        output_dir,
    )
    if args.semantic and not all(item["pipeline_success"] for item in predictions):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
