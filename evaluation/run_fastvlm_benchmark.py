"""공식 FastVLM 두 크기를 Jetson CUDA에서 단일 로딩·반복 평가한다.

FastViTHD가 현재 llama.cpp에 없으므로 PyTorch를 사용한다. 기존 이미지 선정,
시멘틱 파서·이벤트 변환·JSON/CSV 저장을 재사용하며 기본 모델은 바꾸지 않는다.
"""

import argparse
import base64
import hashlib
import io
import itertools
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "fastvlm05b": ("apple/FastVLM-0.5B", "16375720c2d673fa583e57e9876afde27549c7d0"),
    "fastvlm15b": ("apple/FastVLM-1.5B", "dd6608dfa0e17b050e1dde2856c3437fcba197ac"),
}
LOGGER = logging.getLogger("vlm.fastvlm")


def file_sha256(path):
    """가중치 무결성을 확인할 때 파일 전체를 RAM에 올리지 않는다."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def allowed_json_tokens(tokenizer, schema):
    """정답과 무관하게 모든 허용 상태 조합의 minified JSON 토큰을 허용한다.

    HF 제약은 정규 토큰화 경로의 trie이며 llama.cpp 문자 GBNF와 같은 구현은
    아니다. 이 차이를 메타데이터에 기록하고 모델 답을 사후 정답으로 보정하지 않는다.
    """
    keys = list(schema["properties"])
    choices = [schema["properties"][key]["enum"] for key in keys]
    trie = {}
    for values in itertools.product(*choices):
        text = json.dumps(dict(zip(keys, values)), separators=(",", ":"))
        tokens = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
        node = trie
        for token in tokens:
            node = node.setdefault(token, {})
    prefix_width = [None]

    def allowed(_batch, input_ids):
        ids = input_ids.tolist()
        # inputs_embeds 기반 generate의 시작 ID 길이를 실측하여 BOS 유무를 가정하지 않는다.
        if prefix_width[0] is None:
            prefix_width[0] = len(ids)
        node = trie
        for token in ids[prefix_width[0]:]:
            if token not in node:
                raise RuntimeError("JSON 제약 토큰 경로 불일치: token=%s, prefix=%s" % (token, ids))
            node = node[token]
        return sorted(node) if node else [tokenizer.eos_token_id]

    return allowed


def pad_vision_image(image, image_mean):
    """공식 image_aspect_ratio=pad와 같이 전체 장면을 보존하며 정사각형으로 만든다."""
    from PIL import Image
    width, height = image.size
    if width == height:
        return image
    size = max(width, height)
    canvas = Image.new("RGB", (size, size), tuple(int(value * 255) for value in image_mean))
    canvas.paste(image, ((size - width) // 2, (size - height) // 2))
    return canvas


def main():
    """GPU를 확인한 후 모델을 한 번 로드하고 매 이미지의 원문·오류·지연을 저장한다."""
    parser = argparse.ArgumentParser(description="Jetson FastVLM 공식 모델 평가")
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--dataset", type=Path)
    parser.add_argument("--image-manifest", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "models/huggingface")
    parser.add_argument("--dependency-dir", type=Path, default=ROOT / "models/runtime/fastvlm-deps")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/fastvlm")
    parser.add_argument("--image-max-edge", type=int, default=512)
    parser.add_argument("--vision-aspect-ratio", choices=("pad", "model-card"), default="pad",
                        help="pad는 공식 모델 설정대로 전체 장면을 보존합니다. model-card는 HF 예시의 중앙 crop 경로입니다.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--attention", choices=("eager", "sdpa"), default="eager",
                        help="현재 NVIDIA Torch 2.1 빌드는 HF SDPA의 2.1.1 요구를 충족하지 않으므로 eager가 기본입니다.")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16",
                        help="공식 BF16 가중치의 수치 범위를 유지합니다. CUDA 지원을 실제 실행으로 확인합니다.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--forward-view", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    if not args.download_only and not (args.image or args.dataset):
        parser.error("--image 또는 --dataset이 필요합니다.")
    if min(args.max_new_tokens, args.threads, args.repeats) <= 0 or args.image_max_edge < 0:
        parser.error("반복·토큰·스레드는 양수이며 이미지 크기는 0 이상이어야 합니다.")

    sys.path.insert(0, str(ROOT))
    # NVIDIA GPU용 Torch를 보존하고 추가 패키지만 별도 경로에서 가져온다.
    if args.dependency_dir.is_dir():
        sys.path.insert(0, str(args.dependency_dir.resolve()))
    from huggingface_hub import snapshot_download
    model_id, revision = MODELS[args.model]
    snapshot = Path(snapshot_download(model_id, revision=revision, cache_dir=str(args.cache_dir),
                    token=False, allow_patterns=["*.json", "*.py", "*.safetensors", "*.txt", "*.model"]))
    if args.download_only:
        print(snapshot)
        return

    import torch
    import transformers
    import transformers.generation.utils as generation_utils
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
    from PIL import Image
    from evaluation.run_benchmark import find_images, save_results
    from evaluation.run_gguf_benchmark import encode_image
    from src.inference import configure_logging, create_error_result
    from src.semantic import build_minimal_prompt, minimal_json_schema, attach_semantic_result, semantic_schema_version

    configure_logging()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU가 없습니다. CPU 대체 측정은 수행하지 않습니다.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(1)
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    generation_utils.is_fsdp_managed_module = lambda _module: False
    prompt = build_minimal_prompt(args.forward_view)
    paths = [args.image.resolve()] if args.image else find_images(args.dataset, args.image_manifest)
    if not paths:
        raise RuntimeError("평가할 이미지가 없습니다.")
    output = args.output_root / args.model
    metadata = {
        "started_at": datetime.now().astimezone().isoformat(), "runtime": "PyTorch CUDA",
        "dtype": args.dtype, "weight_format": args.dtype + " (official BF16 checkpoint)",
        "model_revision": revision, "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "python_version": sys.version, "gpu": torch.cuda.get_device_name(0), "seed": 1,
        "threads": args.threads, "attention_requested": args.attention, "semantic_profile": "minimal",
        "semantic_schema_version": semantic_schema_version("minimal"), "semantic_enabled": True,
        "forward_view_assumed": args.forward_view, "semantic_grammar": True,
        "grammar_transport": "HF canonical-token trie (not llama.cpp GBNF)",
        "prompt_token_scope": "text and image placeholder only; vision feature tokens excluded",
        "vision_aspect_ratio": args.vision_aspect_ratio,
        "schema": minimal_json_schema(args.forward_view), "image_max_edge": args.image_max_edge,
        "warmup_enabled": args.warmup, "warmup_result": None, "repeats": args.repeats,
        "runtime_condition_success": None,
        "selected_weights": [{"path": str(p), "sha256": file_sha256(p)} for p in sorted(snapshot.glob("*.safetensors"))],
        "custom_code_sha256": {p.name: file_sha256(p) for p in snapshot.glob("*.py")},
        "comparison_note": "FastViTHD 미지원으로 GGUF 후보와 런타임·출력 제약 구현·내부 해상도가 다름. 완전 동일 조건 아님.",
    }
    predictions, load_ms = [], None

    def save():
        save_results(output, args.model, model_id, prompt, load_ms, predictions,
                     args.max_new_tokens, "cuda:0", metadata)

    try:
        started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(str(snapshot), trust_remote_code=False)
        # 고정 리비전에서 검토한 공식 단일 파일만 로드한다. 기존 Transformers/Torch는 업그레이드하지 않는다.
        model = AutoModelForCausalLM.from_pretrained(str(snapshot), trust_remote_code=True,
                torch_dtype=dtype, device_map={"": "cuda:0"}, low_cpu_mem_usage=True,
                attn_implementation=args.attention).eval()
        tower = model.get_vision_tower()
        if any(p.device.type != "cuda" for p in model.parameters()):
            raise RuntimeError("모델 일부가 CUDA가 아닌 장치에 로드됐습니다.")
        metadata["attention_actual"] = getattr(model.config, "_attn_implementation", None)
        metadata["vision_processor"] = tower.image_processor.to_dict()
        metadata["checkpoint_image_aspect_ratio"] = getattr(model.config, "image_aspect_ratio", None)
        metadata["checkpoint_generation_config"] = model.generation_config.to_dict()
        metadata["eos_token_id"] = tokenizer.eos_token_id
        def remember_vision_shape(_module, _inputs, features):
            # GPU 텐서를 CPU로 복사하지 않고 내부 시각 토큰의 실제 형상만 기록한다.
            metadata["vision_feature_shape"] = list(features.shape)
        tower.register_forward_hook(remember_vision_shape)
        torch.cuda.synchronize()
        load_ms = (time.perf_counter() - started) * 1000
        LOGGER.info("모델 로딩 완료: %.1f ms", load_ms)
    except Exception as error:
        LOGGER.exception("공식 FastVLM 로딩 실패")
        for repeat in range(1, args.repeats + 1):
            for path in paths:
                row = create_error_result(args.model, model_id, path, prompt, error)
                row.update(repeat_index=repeat, inference_not_run=True, response_encoding="json")
                attach_semantic_result(row, args.forward_view, "minimal")
                predictions.append(row)
        metadata["runtime_condition_success"] = False
        save()
        raise SystemExit(1)

    def infer(path):
        """이미지 읽기부터 후처리까지 측정하며 모델 로딩 시간은 따로 기록한다."""
        started = time.perf_counter()
        try:
            # GGUF와 동일한 바이트를 디코딩한다. 원본이 작을 때 JPEG를 PNG로 바꾸는 차이도 방지한다.
            encoded, _mime, preprocessing = encode_image(path, args.image_max_edge)
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as prepared:
                image = prepared.convert("RGB")
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": "<image>\n" + prompt}], add_generation_prompt=True, tokenize=False)
            pre, post = rendered.split("<image>", 1)
            before = tokenizer(pre, return_tensors="pt", add_special_tokens=False).input_ids
            after = tokenizer(post, return_tensors="pt", add_special_tokens=False).input_ids
            ids = torch.cat([before, torch.tensor([[-200]], dtype=before.dtype), after], dim=1).cuda()
            vision_image = (pad_vision_image(image, tower.image_processor.image_mean)
                            if args.vision_aspect_ratio == "pad" else image)
            pixels = tower.image_processor(images=vision_image, return_tensors="pt")["pixel_values"].to("cuda:0", dtype=dtype)
            constraint = allowed_json_tokens(tokenizer, metadata["schema"])

            def limit_scores(input_ids, scores):
                # HF 4.46의 기본 PrefixConstrainedLogitsProcessor는 inputs_embeds의
                # 빈 초기 ID를 reshape하지 못한다. 입력·가중치는 바꾸지 않고 같은 trie 마스크만 적용한다.
                allowed = constraint(0, input_ids[0])
                if not torch.isfinite(scores[0, allowed]).all():
                    raise RuntimeError("허용 토큰 logits에 NaN/Inf가 있습니다. 수치 오류를 상태값으로 복구하지 않습니다.")
                masked = scores.new_full(scores.shape, float("-inf"))
                masked[0, allowed] = scores[0, allowed]
                return masked

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            inference_start = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(inputs=ids, attention_mask=torch.ones_like(ids), images=pixels,
                    do_sample=False, max_new_tokens=args.max_new_tokens, use_cache=True,
                    logits_processor=LogitsProcessorList([limit_scores]), pad_token_id=tokenizer.eos_token_id,
                    # 공식 generation_config에 EOS가 없으므로 토크나이저의 종료 토큰을 명시한다.
                    eos_token_id=tokenizer.eos_token_id)
            torch.cuda.synchronize()
            inference_ms = (time.perf_counter() - inference_start) * 1000
            response = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
            row = {
                "image": str(path), "model": args.model, "model_id": model_id, "prompt": prompt,
                "response": response, "success": True, "error_type": None, "error": None,
                "image_sha256": file_sha256(path), "runtime": "PyTorch CUDA", "weight_format": args.dtype,
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "inference_latency_ms": round(inference_ms, 3), "load_latency_ms": round(load_ms, 3),
                "generated_tokens": int(generated.shape[1]), "prompt_tokens": int(ids.shape[1]),
                "finish_reason": "stop" if generated[0, -1].item() == tokenizer.eos_token_id else "length",
                "peak_cuda_memory_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                "image_preprocessing": dict(preprocessing, vision_tensor_shape=list(pixels.shape),
                                            vision_canvas_size=list(vision_image.size),
                                            vision_aspect_ratio=args.vision_aspect_ratio),
                "vision_feature_shape": metadata.get("vision_feature_shape"),
                "response_encoding": "json",
            }
        except Exception as error:
            LOGGER.exception("FastVLM 이미지 추론 실패: %s", path.name)
            row = create_error_result(args.model, model_id, path, prompt, error, load_ms)
            row["response_encoding"] = "json"
        attach_semantic_result(row, args.forward_view, "minimal")
        return row

    if args.warmup:
        metadata["warmup_result"] = infer(paths[0])
        save()
    for repeat in range(1, args.repeats + 1):
        for path in paths:
            row = infer(path)
            row["repeat_index"] = repeat
            predictions.append(row)
            if row.get("pipeline_latency_ms") is None:
                LOGGER.info("%d/%d %s: 실패(지연 미측정), 결과 %s", repeat, args.repeats,
                            path.name, row.get("pipeline_success"))
            else:
                LOGGER.info("%d/%d %s: %.1f ms, 결과 %s", repeat, args.repeats, path.name,
                            row["pipeline_latency_ms"], row.get("pipeline_success"))
            save()
    metadata["runtime_condition_success"] = all(p.get("pipeline_success") for p in predictions)
    save()
    if not metadata["runtime_condition_success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
