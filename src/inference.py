"""
Qwen과 SmolVLM의 단일 이미지 추론 및 반복 테스트에 사용하는 모듈.

Phase 1 Baseline 평가에 필요한 모델 로딩, 이미지 추론, Latency 측정과
내부 결과 저장을 담당한다. 선택적 시멘틱 후처리는 별도 모듈에 위임하며 ACS 연동은 없다.
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import transformers.generation.utils as generation_utils
from PIL import Image, UnidentifiedImageError
from transformers import (
    AutoModelForVision2Seq,
    AutoProcessor,
    Qwen2VLForConditionalGeneration,
)
from src.semantic import add_semantic_arguments, resolve_semantic_arguments, attach_semantic_result


LOGGER = logging.getLogger("vlm")

MODEL_IDS = {
    "qwen": "Qwen/Qwen2-VL-2B-Instruct",
    "smolvlm": "HuggingFaceTB/SmolVLM-Instruct",
    "smolvlm500m": "HuggingFaceTB/SmolVLM-500M-Instruct",
}

# 후보 모델의 비교 조건을 동일하게 유지하기 위해 한 곳에서 관리한다.
# 한국어 Prompt는 두 모델에서 응답 품질이 크게 달라질 수 있어 영어를 기본값으로 사용한다.
DEFAULT_PROMPT = """You analyze scenes in an AMR logistics environment.
Use only information directly visible in the image.
Do not guess objects or situations that are not visible.

Report:
1. The main visible objects.
2. Their positions or relationships.
3. A brief description of the scene."""


def configure_logging() -> None:
    """명령행 실행에 사용할 공통 로그 형식을 설정한다."""

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def resolve_model_id(model_name: str, model_id: Optional[str] = None) -> str:
    """
    모델 별칭을 Hugging Face 모델 ID로 변환한다.

    Args:
        model_name: MODEL_IDS에 등록된 모델 별칭.
        model_id: 기본 모델 대신 사용할 모델 ID.

    Returns:
        실제 모델 로딩에 사용할 모델 ID.

    Raises:
        ValueError: 지원하지 않는 모델 별칭인 경우.
    """

    if model_name not in MODEL_IDS:
        raise ValueError(f"지원하지 않는 모델입니다: {model_name}")
    return model_id or MODEL_IDS[model_name]


def load_model(
    model_name: str,
    cache_dir: Path,
    device: str = "cuda:0",
    model_id: Optional[str] = None,
) -> Tuple[Any, Any, str, float]:
    """
    선택한 VLM과 Processor를 GPU에 로드한다.

    Batch 평가에서는 이 함수를 한 번만 호출하여 이미지마다 모델을 다시
    로드하지 않는다.

    Returns:
        Processor, 모델, 실제 모델 ID, 모델 로딩 시간(ms).

    Raises:
        RuntimeError: CUDA를 사용할 수 없거나 모델 로딩에 실패한 경우.
        ValueError: 지원하지 않는 모델을 지정한 경우.
    """

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU를 찾지 못했습니다.")

    resolved_model_id = resolve_model_id(model_name, model_id)
    cache_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("%s 모델 로딩 시작: %s", model_name, resolved_model_id)
    load_started = time.perf_counter()

    processor = AutoProcessor.from_pretrained(
        resolved_model_id,
        cache_dir=cache_dir,
    )

    if model_name == "qwen":
        # 입력 해상도가 커지면 Jetson 메모리 사용량이 급증하므로 기존 검증 범위를 유지한다.
        processor.image_processor.min_pixels = 256 * 28 * 28
        processor.image_processor.max_pixels = 768 * 28 * 28
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            resolved_model_id,
            cache_dir=cache_dir,
            torch_dtype=torch.float16,
            device_map={"": device},
            low_cpu_mem_usage=True,
        ).eval()
    else:
        # FlashAttention은 현재 JetPack 5 환경에 설치되어 있지 않으므로
        # SmolVLM은 추가 네이티브 빌드가 필요 없는 eager 구현으로 실행한다.
        model = AutoModelForVision2Seq.from_pretrained(
            resolved_model_id,
            cache_dir=cache_dir,
            torch_dtype=torch.float16,
            device_map={"": device},
            low_cpu_mem_usage=True,
            _attn_implementation="eager",
        ).eval()

        if resolved_model_id == MODEL_IDS["smolvlm500m"]:
            # Transformers 4.46.3은 저장된 image_seq_len을 무시하므로
            # 실제 비전 설정에서 이미지 토큰 수를 복원해야 특징 수가 일치한다.
            vision = model.config.vision_config
            processor.image_seq_len = (
                vision.image_size // vision.patch_size // model.config.scale_factor
            ) ** 2
            # 이 버전의 Idefics3 resize는 긴 변 1820을 상한으로 둔다.
            # 모델 기본값 2048 대신 이 상한을 사용하되 512 패치 분할은 유지한다.
            processor.image_processor.size["longest_edge"] = min(
                processor.image_processor.size["longest_edge"], 1820
            )
            LOGGER.info(
                "SmolVLM-500M 전처리: 긴 변 %d, 패치 %s, 이미지 토큰 %d",
                processor.image_processor.size["longest_edge"],
                processor.image_processor.max_image_size,
                processor.image_seq_len,
            )

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    load_latency_ms = (time.perf_counter() - load_started) * 1000
    LOGGER.info("모델 로딩 완료: %.1f ms", load_latency_ms)
    return processor, model, resolved_model_id, load_latency_ms


def classify_error(error: Exception) -> str:
    """결과 파일에서 원인을 구분할 수 있도록 내부 오류 유형을 반환한다."""

    if isinstance(error, FileNotFoundError):
        return "IMAGE_NOT_FOUND"
    if isinstance(error, UnidentifiedImageError):
        return "INVALID_IMAGE"
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return "CUDA_OUT_OF_MEMORY"
    if isinstance(error, ValueError):
        return "INVALID_ARGUMENT"
    return type(error).__name__


def create_error_result(
    model_name: str,
    model_id: str,
    image_path: Path,
    prompt: str,
    error: Exception,
    load_latency_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """단일 이미지 처리 실패를 JSON/CSV 공통 형식으로 변환한다."""

    return {
        "image": str(image_path),
        "model": model_name,
        "model_id": model_id,
        "prompt": prompt,
        "response": "",
        "success": False,
        "error_type": classify_error(error),
        "error": str(error),
        "load_latency_ms": round(load_latency_ms, 3)
        if load_latency_ms is not None
        else None,
        "latency_ms": None,
        "inference_latency_ms": None,
        "generated_tokens": 0,
        "peak_cuda_memory_gib": None,
    }


def run_inference(
    model_name: str,
    model_id: str,
    processor: Any,
    model: Any,
    image_path: Path,
    prompt: str,
    max_new_tokens: int,
    load_latency_ms: float,
    device: str = "cuda:0",
    image_max_edge: int = 0,
) -> Dict[str, Any]:
    """
    이미지 한 장과 공통 Prompt를 모델에 전달하고 원본 응답을 반환한다.

    Latency는 이미지 로딩 시작부터 응답 문자열 생성 완료까지 측정한다.
    모델 로딩 시간은 반복 평가 결과를 왜곡하지 않도록 별도 필드로 기록한다.

    Raises:
        FileNotFoundError: 입력 이미지가 없는 경우.
        UnidentifiedImageError: 이미지 형식을 해석할 수 없는 경우.
        RuntimeError: 모델 추론 중 오류가 발생한 경우.
    """

    if not image_path.is_file():
        raise FileNotFoundError(f"이미지 파일이 없습니다: {image_path}")

    request_started = time.perf_counter()
    with Image.open(image_path) as source_image:
        image = source_image.convert("RGB")
    original_size = image.size
    if image_max_edge > 0:
        # GGUF 비교와 같은 긴 변·보간 조건을 적용하되 원본 파일은 변경하지 않는다.
        image.thumbnail((image_max_edge, image_max_edge), Image.Resampling.LANCZOS)
    image_preprocessing = {
        "max_edge": image_max_edge, "resized": image.size != original_size,
        "original_size": list(original_size), "effective_size": list(image.size),
        "transmitted_mime": None,
    }

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    formatted_prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=[formatted_prompt],
        images=[image],
        padding=True,
        return_tensors="pt",
    )
    inputs = {name: value.to(device) for name, value in inputs.items()}

    # NVIDIA JetPack 5용 PyTorch에는 torch.distributed가 빠져 있어
    # Transformers가 모델 종류와 무관하게 수행하는 FSDP 확인을 건너뛴다.
    generation_utils.is_fsdp_managed_module = lambda _module: False

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    inference_started = time.perf_counter()

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    inference_latency_ms = (time.perf_counter() - inference_started) * 1000

    prompt_tokens = inputs["input_ids"].shape[1]
    generated_tokens = generated.shape[1] - prompt_tokens
    response = processor.batch_decode(
        generated[:, prompt_tokens:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()
    eos_ids = model.generation_config.eos_token_id
    eos_ids = eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids]
    # 상한 도달과 정상 종료를 구분해야 잘린 JSON을 정상 관찰로 오인하지 않는다.
    finish_reason = "length" if generated_tokens >= max_new_tokens and generated[0, -1].item() not in eos_ids else "stop"
    latency_ms = (time.perf_counter() - request_started) * 1000

    peak_memory = None
    if device.startswith("cuda"):
        peak_memory = round(torch.cuda.max_memory_allocated() / 1024**3, 3)

    return {
        "image": str(image_path),
        "model": model_name,
        "model_id": model_id,
        "prompt": prompt,
        "response": response,
        "success": True,
        "error_type": None,
        "error": None,
        "load_latency_ms": round(load_latency_ms, 3),
        "latency_ms": round(latency_ms, 3),
        "inference_latency_ms": round(inference_latency_ms, 3),
        "generated_tokens": int(generated_tokens),
        "finish_reason": finish_reason,
        "peak_cuda_memory_gib": peak_memory,
        "runtime": "PyTorch", "weight_format": "float16",
        "prompt_tokens": int(prompt_tokens),
        "image_preprocessing": image_preprocessing,
    }


def save_json_result(result: Dict[str, Any], output_path: Path) -> None:
    """내부 Baseline 결과를 UTF-8 JSON 파일로 저장한다."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def run_interactive(args: argparse.Namespace) -> None:
    """모델을 한 번 로드하고 이미지 경로를 반복 입력받아 추론한다."""

    processor, model, model_id, load_latency_ms = load_model(
        args.model,
        args.cache_dir,
        args.device,
        args.model_id,
    )
    LOGGER.info("이미지 경로를 입력하세요. 종료하려면 q를 입력하세요.")

    while True:
        try:
            image_text = input("이미지 경로: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n종료합니다.")
            return

        if image_text.lower() in {"q", "quit", "exit"}:
            print("종료합니다.")
            return
        if not image_text:
            continue

        image_path = Path(image_text.strip('"').strip("'"))
        prompt = args.prompt
        try:
            prompt = input("질문 (Enter=기본 질문): ").strip() or args.prompt
            result = run_inference(
                args.model,
                model_id,
                processor,
                model,
                image_path,
                prompt,
                args.max_new_tokens,
                load_latency_ms,
                args.device,
            )
            if args.semantic:
                attach_semantic_result(result, args.forward_view, args.semantic_profile)
            save_json_result(result, args.output)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        except (EOFError, KeyboardInterrupt):
            print("\n종료합니다.")
            return
        except Exception as error:
            LOGGER.exception("VLM 추론 실패: %s", error)
            result = create_error_result(
                args.model,
                model_id,
                image_path,
                prompt,
                error,
                load_latency_ms,
            )
            if args.semantic:
                attach_semantic_result(result, args.forward_view, args.semantic_profile)
            save_json_result(result, args.output)


def parse_args() -> argparse.Namespace:
    """단일 이미지 및 반복 추론 명령행 인자를 읽는다."""

    parser = argparse.ArgumentParser(description="J4012 VLM Baseline 단일 이미지 추론")
    parser.add_argument("--model", choices=sorted(MODEL_IDS), default="qwen")
    parser.add_argument("--model-id", help="기본값 대신 사용할 Hugging Face 모델 ID")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--cache-dir", type=Path, default=Path("models/huggingface"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="모델을 한 번 로드하고 이미지와 질문을 반복 입력합니다.",
    )
    add_semantic_arguments(parser)
    args = resolve_semantic_arguments(parser.parse_args(), parser)
    if args.prompt is None:
        args.prompt = DEFAULT_PROMPT
    if not args.interactive and args.image is None:
        parser.error("--image 또는 --interactive 옵션이 필요합니다.")
    if args.output is None:
        args.output = Path("results") / args.model / "single_result.json"
    return args


def main() -> None:
    """명령행 인자에 따라 단일 이미지 또는 반복 추론을 실행한다."""

    configure_logging()
    args = parse_args()
    if args.interactive:
        run_interactive(args)
        return

    model_id = resolve_model_id(args.model, args.model_id)
    load_latency_ms = None
    try:
        processor, model, model_id, load_latency_ms = load_model(
            args.model,
            args.cache_dir,
            args.device,
            args.model_id,
        )
        LOGGER.info("이미지 추론 시작: %s", args.image)
        result = run_inference(
            args.model,
            model_id,
            processor,
            model,
            args.image,
            args.prompt,
            args.max_new_tokens,
            load_latency_ms,
            args.device,
        )
        LOGGER.info("추론 완료: %.1f ms", result["latency_ms"])
    except Exception as error:
        LOGGER.exception("VLM 실행 실패: %s", error)
        result = create_error_result(
            args.model,
            model_id,
            args.image,
            args.prompt,
            error,
            load_latency_ms,
        )
        if args.semantic:
            attach_semantic_result(result, args.forward_view, args.semantic_profile)
        save_json_result(result, args.output)
        raise SystemExit(1)

    if args.semantic:
        attach_semantic_result(result, args.forward_view, args.semantic_profile)
    save_json_result(result, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.semantic and not result["pipeline_success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
