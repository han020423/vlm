"""PC GPU의 기존 Edge-LLM 도구로 이미지 보정 해상도를 제한해 AWQ를 만든다.

Jetson 추론용 환경이 아니라 WSL의 .venv-awq-host에서 실행한다.
평가 이미지/정답은 읽지 않으며 원본 모델과 MMMU 데이터는 수정하지 않는다.
"""

import argparse
from pathlib import Path


def resize_calibration_images(source, image_edge):
    """보정의 GPU 메모리를 제한하되 전체 장면과 종횡비는 유지한다."""
    from PIL import Image
    for image, question in source():
        resized = image.convert("RGB")
        resized.thumbnail((image_edge, image_edge), Image.Resampling.LANCZOS)
        yield resized, question


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-edge", type=int, default=512)
    parser.add_argument("--num-samples", type=int, default=128)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("원본/부분 결과 보존을 위해 새 출력 경로를 지정하세요.")
    if not args.model_dir.is_dir() or args.image_edge < 1 or not 1 <= args.num_samples <= 128:
        parser.error("원본 모델 경로와 이미지/보정 개수 범위를 확인하세요.")
    import torch
    from tensorrt_edgellm.quantization.datasets import resolve_dataset
    from tensorrt_edgellm.quantization.quantize import quantize_and_export
    if not torch.cuda.is_available():
        raise RuntimeError("호스트 GPU CUDA가 필요합니다. CPU 보정으로 대체하지 않습니다.")
    source = resolve_dataset("mmmu", "image")
    quantize_and_export(
        model_dir=str(args.model_dir), output_dir=str(args.output_dir),
        quantization="int4_awq", dtype="fp16", device="cuda",
        image_dataset=lambda: resize_calibration_images(source, args.image_edge),
        num_samples=args.num_samples,
    )


if __name__ == "__main__":
    main()
