"""JetPack 7.2의 TensorRT Edge-LLM에서 실제 이미지 추론과 반복 지연을 확인한다.

기존 PyTorch 평가기는 수정하지 않는다. 엔진 준비와 추론 시간을 구분하며,
기존 최소 상태 프롬프트·시멘틱 검증을 재사용한다. RAG와 ACS 통신은 없다.
"""

import argparse
import base64
import csv
import hashlib
import json
import logging
import mimetypes
import os
import re
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.semantic import (build_minimal_prompt, build_values_prompt, build_keyed_prompt, build_keyed_codes_prompt,
                          COMPACT_STATE_CODES, MINIMAL_FIELD_KEYS, minimal_json_schema,
                          attach_semantic_result)

LOGGER = logging.getLogger("vlm.edgellm")
MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"


def output_settings(forward_view=False, output_format="json", constrain_json=False, minified_json=False,
                    path_assessment="legacy", prompt_variant="original", omit_visibility=False,
                    diagnostic_question="overview"):
    """판정 정의는 유지하고 출력 표현과 동일한 열거값의 생성 문법만 선택한다."""
    if path_assessment not in ("legacy", "visible_scene"):
        raise ValueError("지원하지 않는 경로 평가 방식입니다.")
    scene_path = path_assessment == "visible_scene"
    if diagnostic_question not in ("overview", "floor") or (diagnostic_question != "overview" and output_format != "scene_description"):
        raise ValueError("바닥 질문은 장면 설명 진단에서만 사용합니다.")
    if output_format == "scene_description":
        if prompt_variant != "original" or constrain_json or minified_json:
            raise ValueError("장면 설명 진단은 original과 제약 없는 자유 출력만 사용합니다.")
        if diagnostic_question == "floor":
            return (
                "In one sentence, describe only the visible floor areas and any objects covering them. "
                "If floor is not visible, say so. Do not infer movement or safety."
            ), None
        return (
            "Describe this warehouse image in at most 60 words.\n"
            "1. Name the main visible objects and their image positions.\n"
            "2. Describe visible floor areas and where they appear to continue.\n"
            "3. Describe what visibly covers or obstructs those areas.\n"
            "Use only visible evidence. If an area cannot be assessed, say so. "
            "Do not infer movement, distance, safety or physical traversability. "
            "Do not return JSON or a classification code."
        ), None
    if prompt_variant in ("path_only_v1", "path_lower50_v1", "path_no_aux_v1") and output_format != "path_word":
        raise ValueError("경로 단독 문구 수정은 기존 경로 상태 단어 출력만 지원합니다.")
    if output_format in ("single_token", "path_word"):
        allowed_variants = ("original", "path_only_v1", "path_lower50_v1", "path_no_aux_v1") if output_format == "path_word" else ("original",)
        if not scene_path or prompt_variant not in allowed_variants or not omit_visibility:
            raise ValueError("단일 경로 진단의 출력·프롬프트 버전·시야 생략 조건을 확인하세요.")
        if constrain_json or minified_json:
            raise ValueError("단일 경로 진단은 JSON 옵션을 함께 사용하지 않습니다.")
        # 판정 본문은 그대로 두고 출력만 바꿔 입력 축약 효과와 혼동하지 않는다.
        definition_variant = "original" if prompt_variant == "path_no_aux_v1" else prompt_variant
        definitions = build_minimal_prompt(forward_view, True, True, definition_variant).split("\n", 1)[1]
        if prompt_variant == "path_no_aux_v1":
            # 경로 원문을 보존하고 보조 정의 두 줄의 영향만 분리해서 측정한다.
            definitions = "path:" + definitions.split("path:", 1)[1]
        heading = (
            "Observe this warehouse image. Return ONLY one uppercase letter for path: "
            "C=clear; B=blocked_suspected; X=unavailable; U=unknown. "
            "Output path only, not people or equipment. No spaces, JSON, arrays, reason or explanation. "
            "Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.\n"
        )
        if output_format == "path_word":
            heading = (
                "Observe this warehouse image. Return ONLY one path state word: "
                "clear, blocked_suspected, unavailable, or unknown. "
                "Output path only, not people or equipment. No spaces, JSON, arrays, reason or explanation. "
                "Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.\n"
            )
            return heading + definitions, ("regex", "(" + "|".join(COMPACT_STATE_CODES["path"].values()) + ")")
        return heading + definitions, ("regex", "[CBXU]")
    if omit_visibility and output_format not in ("json", "keyed"):
        raise ValueError("시야 생략은 JSON과 필드+단어 출력만 지원합니다.")
    schema = minimal_json_schema(forward_view or scene_path, omit_visibility)
    if output_format == "keyed_codes":
        pattern = ";".join(re.escape(short_key + "=") + "(" + "|".join(
            code for code, state in COMPACT_STATE_CODES[field].items()
            if state in schema["properties"][field]["enum"]) + ")"
            for short_key, field in MINIMAL_FIELD_KEYS.items())
        return build_keyed_codes_prompt(forward_view, scene_path, prompt_variant), ("regex", pattern)
    if output_format == "keyed":
        pattern = ";".join(re.escape(short_key + "=") + "(" + "|".join(
            re.escape(value) for value in schema["properties"][field]["enum"]) + ")"
            for short_key, field in MINIMAL_FIELD_KEYS.items() if field in schema["properties"])
        return build_keyed_prompt(forward_view, scene_path, prompt_variant, omit_visibility), ("regex", pattern)
    if output_format == "values":
        prompt = build_values_prompt(forward_view, scene_path, prompt_variant)
        pattern = " ".join("(" + "|".join(re.escape(value) for value in spec["enum"]) + ")"
                           for spec in schema["properties"].values())
        return prompt, ("regex", pattern)
    prompt = build_minimal_prompt(forward_view, omit_visibility=omit_visibility, scene_path=scene_path,
                                  prompt_variant=prompt_variant) + "\nUse minified JSON without spaces."
    guide = ("json_schema", json.dumps(schema)) if constrain_json else None
    if minified_json:
        pattern = r"\{" + ",".join(
            re.escape(json.dumps(key)) + ":(" + "|".join(
                re.escape(json.dumps(value)) for value in spec["enum"]) + ")"
            for key, spec in schema["properties"].items()) + r"\}"
        guide = ("regex", pattern)
    return prompt, guide


def single_token_validation_settings(bundle):
    """실제 엔진 토크나이저에서 분류 코드와 종료 토큰을 읽고 원본 집계와 구분한다."""
    bundle = Path(bundle)
    tokenizer = json.loads((bundle / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tokenizer["model"]["vocab"]
    label_ids = {code: vocab[code] for code in COMPACT_STATE_CODES["path"]}
    config = json.loads((bundle / "config.json").read_text(encoding="utf-8"))
    eos = config.get("eos_token_id")
    eos_ids = eos if isinstance(eos, list) else [eos] if isinstance(eos, int) else []
    if not eos_ids or any(i in eos_ids for i in label_ids.values()):
        raise ValueError("분류 토큰과 EOS 정의를 구분할 수 없습니다.")
    return label_ids, eos_ids


def attach_single_token_result(result, label_ids, eos_ids):
    """경로 코드만 검증하며 관찰하지 않은 사람·장비나 AI Event는 만들지 않는다."""
    started = time.perf_counter()
    result["classification_success"] = False
    token_ids = result.get("generated_token_ids", [])
    # SDK 원본 generated_tokens에는 EOS가 포함된다. 수치를 바꾸지 않고 별도로 분리한다.
    content_ids = [i for i in token_ids if i not in eos_ids]
    result["classification_tokens"] = len(content_ids)
    result["termination_tokens"] = len(token_ids) - len(content_ids)
    result["single_token_verified"] = False
    response = result.get("response")
    if not isinstance(response, str) or response not in COMPACT_STATE_CODES["path"] or result.get("finish_reason") != "stop":
        raise ValueError("단일 경로 응답의 코드 또는 종료 사유가 잘못되었습니다.")
    if content_ids != [label_ids[response]] or len(token_ids) != result.get("generated_tokens") or not (
            token_ids == content_ids or (token_ids[:-1] == content_ids and token_ids[-1] in eos_ids)):
        raise ValueError("분류 내용은 1토큰이며 종료 토큰은 끝에만 있어야 합니다.")
    result["single_token_verified"] = True
    result["classification_result"] = {"path": COMPACT_STATE_CODES["path"][response]}
    result["classification_success"] = True
    result["postprocess_latency_ms"] = (time.perf_counter() - started) * 1000


def attach_path_word_result(result, eos_ids):
    """원래 경로 상태 단어만 검증하며 여러 내용 토큰을 임의로 1개로 집계하지 않는다."""
    started = time.perf_counter()
    result["classification_success"] = False
    response = result.get("response")
    if response not in tuple(COMPACT_STATE_CODES["path"].values()) or result.get("finish_reason") != "stop":
        raise ValueError("경로 상태 단어 또는 종료 사유가 잘못되었습니다.")
    token_ids = result.get("generated_token_ids", [])
    content_ids = [i for i in token_ids if i not in eos_ids]
    if not content_ids or len(token_ids) != result.get("generated_tokens") or not (
            token_ids == content_ids or (token_ids[:-1] == content_ids and token_ids[-1] in eos_ids)):
        raise ValueError("경로 내용 토큰이 없거나 종료 토큰의 위치·집계가 잘못되었습니다.")
    result.update(classification_tokens=len(content_ids), termination_tokens=len(token_ids) - len(content_ids),
                  single_token_verified=len(content_ids) == 1,
                  classification_result={"path": response}, classification_success=True)
    result["postprocess_latency_ms"] = (time.perf_counter() - started) * 1000


def select_manifest_entries(entries, numbers=None):
    """기존 목록의 순서를 유지해 일부 번호만 선택하고 정답·선정 메모는 입력에 넣지 않는다."""
    if numbers is None:
        return entries
    available = [r.get("number") for r in entries]
    if any(type(n) is not int or n < 1 for n in available) or len(set(available)) != len(available):
        raise ValueError("일부 번호 선택에는 고유한 양의 정수 number가 있는 목록이 필요합니다.")
    if not numbers or len(set(numbers)) != len(numbers) or not set(numbers).issubset(available):
        raise ValueError("선택 번호가 중복되거나 이미지 목록에 없습니다.")
    return [r for r in entries if r["number"] in numbers]


def attach_scene_description_result(result):
    """자유 설명의 빈 응답·잘림만 구분하며 사실 여부나 경로 정답으로 자동 채점하지 않는다."""
    started = time.perf_counter()
    result["diagnostic_success"] = False
    if not isinstance(result.get("response"), str) or not result["response"].strip() or result.get("finish_reason") != "stop":
        raise ValueError("장면 설명이 비어 있거나 정상 종료하지 않았습니다.")
    result.update(diagnostic_success=True, response_words=len(result["response"].split()),
                  word_budget_met=len(result["response"].split()) <= 60)
    result["postprocess_latency_ms"] = (time.perf_counter() - started) * 1000


def attach_stage_timers(model):
    """SDK 파일을 바꾸지 않고 단일 동기 요청의 Python/네이티브 경계만 측정한다.

    네이티브 구간에는 시각 인코더·prefill·decode가 함께 포함된다.
    이들의 GPU 구간은 별도 Nsight 추적으로 확인하며 임의로 분배하지 않는다.
    """
    timings = {}
    for name, field in (("_make_generation_request", "request_prepare_ms"),
                        ("_handle_request", "native_request_ms")):
        original = getattr(model, name)

        def measured(*args, _original=original, _field=field, **kwargs):
            started = time.perf_counter()
            try:
                return _original(*args, **kwargs)
            finally:
                timings[_field] = timings.get(_field, 0.0) + (time.perf_counter() - started) * 1000

        setattr(model, name, measured)
    return timings


def main():
    """동일 이미지를 모델 재로딩 없이 처리하고 원본 응답·실패·지연을 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--image-manifest", type=Path,
                        help="기존 images[].file 형식의 선정 목록을 순서대로 실행합니다.")
    parser.add_argument("--image-numbers", type=int, nargs="+",
                        help="기존 manifest의 번호 일부만 선택합니다. 이미지와 정답 파일은 바꾸지 않습니다.")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-image-tokens", type=int, default=768)
    parser.add_argument("--forward-view", action="store_true")
    parser.add_argument("--omit-visibility", action="store_true", help="시야 정의·출력·시야 이벤트를 생략하는 비교 옵션입니다.")
    parser.add_argument("--prompt-variant", choices=("original", "equipment_path_v1", "path_only_v1", "path_lower50_v1", "path_no_aux_v1"), default="original",
                        help="path_no_aux_v1은 원본 경로 단어 프롬프트에서 사람·장비 정의만 제거합니다.")
    parser.add_argument("--path-assessment", choices=("legacy", "visible_scene"), default="visible_scene",
                        help="기본값은 영상상 경로 막힘 평가입니다. legacy는 기존 전방 가정 옵션과 미판정 제한을 재현합니다.")
    parser.add_argument("--checkpoint", type=Path,
                        help="직접 양자화한 로컬 체크포인트. 생략하면 고정 리비전 원본을 사용합니다.")
    parser.add_argument("--precision", choices=("fp16", "int4_awq"), default="fp16")
    parser.add_argument("--output-format", choices=("json", "values", "keyed", "keyed_codes", "single_token", "path_word", "scene_description"), default="json",
                        help="scene_description은 오류 분석용 자유 설명이며 상태·이벤트 평가와 구분합니다.")
    parser.add_argument("--profile-stages", action="store_true",
                        help="단일 동기 추론의 입력 구성·요청 준비·네이티브·후처리 시간을 기록합니다.")
    parser.add_argument("--diagnostic-question", choices=("overview", "floor"), default="overview",
                        help="장면 설명 진단에서만 바닥·가림을 한 문장으로 묻는 비교 옵션입니다.")
    parser.add_argument("--constrain-json", action="store_true",
                        help="기존 최소 JSON 스키마의 허용 상태값으로 생성 형식을 제한합니다.")
    parser.add_argument("--minified-json", action="store_true",
                        help="--constrain-json과 함께 사용해 공백·줄바꿈 없는 고정 키 순서로 생성합니다.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "results/edgellm_smoke")
    args = parser.parse_args()
    if args.diagnostic_question != "overview" and args.output_format != "scene_description":
        parser.error("--diagnostic-question floor에는 --output-format scene_description이 필요합니다.")
    if args.image_numbers and args.image:
        parser.error("--image-numbers에는 --image-manifest를 사용하세요.")
    if args.output_format == "scene_description" and (args.prompt_variant != "original" or args.constrain_json or args.minified_json):
        parser.error("장면 설명은 original·제약 없는 출력으로 별도 진단합니다.")
    if args.omit_visibility and args.output_format not in ("json", "keyed", "single_token", "path_word"):
        parser.error("시야 생략은 JSON과 필드+단어 출력만 지원합니다.")
    if args.output_format in ("single_token", "path_word") and (
            not args.omit_visibility or args.path_assessment != "visible_scene" or
            args.prompt_variant not in (("original", "path_only_v1", "path_lower50_v1", "path_no_aux_v1") if args.output_format == "path_word" else ("original",))):
        parser.error("단일 경로 진단의 출력 방식·버전·visible_scene·--omit-visibility를 확인하세요.")
    if args.prompt_variant in ("path_only_v1", "path_lower50_v1", "path_no_aux_v1") and args.output_format != "path_word":
        parser.error("경로 단독 수정은 --output-format path_word를 유지하세요.")
    if args.prompt_variant != "original" and args.path_assessment != "visible_scene":
        parser.error("장비·경로 수정 실험은 --path-assessment visible_scene을 지정하세요.")
    # 기존 파서·이벤트의 경로 평가 허용 플래그를 재사용하되 실제 카메라 검증과 구분한다.
    requested_forward_view = args.forward_view
    args.forward_view = args.forward_view or args.path_assessment == "visible_scene"
    if args.output_format != "json" and (args.constrain_json or args.minified_json):
        parser.error("JSON 이외의 출력은 자체 문법을 사용하므로 JSON 옵션과 함께 지정하지 마세요.")
    if args.minified_json and not args.constrain_json:
        parser.error("--minified-json에는 --constrain-json이 필요합니다.")
    quant_config = None
    if args.checkpoint and args.precision == "fp16" and (args.checkpoint / "hf_quant_config.json").is_file():
        parser.error("양자화 체크포인트를 FP16으로 표시하지 않도록 --precision int4_awq를 지정하세요.")
    if args.precision == "int4_awq":
        if not args.checkpoint:
            parser.error("INT4 AWQ에는 --checkpoint가 필요합니다.")
        try:
            quant_config = json.loads((args.checkpoint / "hf_quant_config.json").read_text(encoding="utf-8"))
            if "AWQ" not in str(quant_config.get("quantization", {}).get("quant_algo", "")).upper():
                parser.error("체크포인트에 AWQ 양자화 메타데이터가 없습니다.")
        except (OSError, ValueError) as error:
            parser.error(f"AWQ 체크포인트 확인 실패: {error}")
    if args.repeat < 1 or args.max_new_tokens < 1 or args.max_image_tokens < 256:
        parser.error("반복·출력 토큰은 양수, 이미지 토큰 상한은 256 이상이어야 합니다.")
    try:
        if args.image:
            images = [args.image.resolve()]
        else:
            manifest = args.image_manifest.resolve()
            entries = select_manifest_entries(json.loads(manifest.read_text(encoding="utf-8"))["images"], args.image_numbers)
            images = [(manifest.parent / entry["file"]).resolve() for entry in entries]
            if any(not image.is_relative_to(manifest.parent) for image in images):
                parser.error("선정 목록의 이미지는 해당 목록 폴더 안에 있어야 합니다.")
        if not images or any(not image.is_file() for image in images):
            parser.error("이미지 목록이 비어 있거나 파일을 찾을 수 없습니다.")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"이미지 목록을 읽을 수 없습니다: {error}")
    if args.output_dir.exists():
        parser.error("기존 결과를 보호하므로 새 출력 폴더를 지정하세요.")

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    # 모델·엔진·JIT 캐시가 사용자 지정 작업 폴더 밖으로 흩어지지 않게 한다.
    os.environ.setdefault("HF_HOME", str(PROJECT / "models/huggingface"))
    os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT / ".cache"))
    os.environ.setdefault("CUDA_CACHE_PATH", str(PROJECT / ".cache/cuda"))
    from huggingface_hub import snapshot_download
    from experimental.server import LLM, SamplingParams

    args.output_dir.mkdir(parents=True)
    prompt, guide = output_settings(args.forward_view, args.output_format,
                                    args.constrain_json, args.minified_json, args.path_assessment, args.prompt_variant, args.omit_visibility,
                                    args.diagnostic_question)
    metadata = {
        "model": "qwen3vl2b", "semantic_profile": "single_path_diagnostic" if args.output_format in ("single_token", "path_word") else "minimal",
        "model_id": MODEL_ID, "revision": REVISION,
        "runtime": "tensorrt-edgellm-0.11.0",
        "weight_format": "INT4 AWQ backbone + FP16 visual/KV" if args.precision == "int4_awq"
                         else "FP16 execution from original checkpoint",
        "precision": args.precision, "quant_config": quant_config,
        "max_image_tokens": args.max_image_tokens, "max_new_tokens": args.max_new_tokens,
        "forward_view": args.forward_view, "rag_enabled": False,
        "path_assessment": args.path_assessment,
        "prompt_variant": args.prompt_variant,
        "omit_visibility": args.omit_visibility,
        "requested_forward_view": requested_forward_view,
        "path_context_note": "개발용 영상상 이동 공간 평가이며 실제 전방 카메라·주행경로·ROI 검증이 아님",
        "constrain_json": args.constrain_json,
        "minified_json": args.minified_json,
        "response_encoding": args.output_format, "profile_stages": args.profile_stages,
        "encoder_cache": "256MiB runtime default; repeated media may skip vision; first unique-image pass does not",
        "latency_scope": "image read + encoding + native chat + semantic parsing; no RAG or IPC",
        "prompt": prompt,
        "predictions": [],
    }
    if args.image_numbers:
        metadata["selected_image_numbers"] = [r["number"] for r in entries]
    if args.output_format == "scene_description":
        metadata.update(semantic_profile="scene_description_diagnostic",
                        diagnostic_question=args.diagnostic_question,
                        diagnostic_scope="visual_description_only_not_path_state_or_ai_event",
                        latency_scope="image read + encoding + native chat + description validation; no states, AI Event, RAG or IPC")
    if args.output_format in ("single_token", "path_word"):
        metadata.update(classification_scope="path_only_not_semantic_or_event",
                        classification_codes=COMPACT_STATE_CODES["path"],
                        latency_scope="image read + encoding + native chat + path code validation; no AI Event, RAG or IPC")
        if args.output_format == "path_word":
            metadata.pop("classification_codes")
            metadata.update(allowed_path_states=list(COMPACT_STATE_CODES["path"].values()),
                            latency_scope="image read + encoding + native chat + path word validation; no AI Event, RAG or IPC")
    model = None
    metadata["guided_decoding"] = guide
    try:
        started = time.perf_counter()
        checkpoint = str(args.checkpoint.resolve()) if args.checkpoint else snapshot_download(
            MODEL_ID, revision=REVISION, cache_dir=str(PROJECT / "models/huggingface"), token=False)
        LOGGER.info("TensorRT 모델·엔진 준비 시작: %s", checkpoint)
        model = LLM(model=checkpoint, cache_dir=str(PROJECT / "models/edgellm"),
                    engine_cache_max_size_gb=12, max_input_len=4096,
                    max_kv_cache_capacity=4096, max_batch_size=1,
                    max_image_tokens=args.max_image_tokens,
                    max_image_tokens_per_image=args.max_image_tokens)
        metadata["load_latency_seconds"] = time.perf_counter() - started
        metadata["bundle_dir"] = str(model.bundle_dir)
        if args.output_format in ("single_token", "path_word"):
            label_ids, eos_ids = single_token_validation_settings(model.bundle_dir)
            metadata.update(classification_token_ids=label_ids, eos_token_ids=eos_ids,
                            token_count_note="generated_tokens는 SDK 원본으로 EOS 포함. classification_tokens는 분류 내용만 집계.")
            if args.output_format == "path_word":
                metadata.pop("classification_token_ids")
        LOGGER.info("엔진 준비 완료: %.3f초", metadata["load_latency_seconds"])
        stage_timings = attach_stage_timers(model) if args.profile_stages else None
        seen_media = set()
        for index, image in enumerate(images * args.repeat):
            result = {"image": str(image), "repeat_index": index // len(images),
                      "encoder_cache_possible": False,
                      "response_encoding": args.output_format,
                      "warmup": index == 0, "response": "", "success": False}
            if args.image_numbers:
                result["image_number"] = metadata["selected_image_numbers"][index % len(images)]
            started = time.perf_counter()
            try:
                # 파일 읽기·이미지 입력 구성부터 측정한다. 정답 주석은 읽지 않는다.
                mime = mimetypes.guess_type(image.name)[0] or "image/jpeg"
                media = image.read_bytes()
                digest = hashlib.sha256(media).hexdigest()
                result["encoder_cache_possible"] = digest in seen_media
                seen_media.add(digest)
                uri = "data:" + mime + ";base64," + base64.b64encode(media).decode("ascii")
                result["input_prepare_ms"] = (time.perf_counter() - started) * 1000
                if stage_timings is not None:
                    stage_timings.clear()
                chat_started = time.perf_counter()
                reply = model.chat([{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": uri}},
                    {"type": "text", "text": metadata["prompt"]},
                ]}], SamplingParams(max_tokens=args.max_new_tokens, temperature=0,
                                    top_k=-1, seed=0, reuse_context=False,
                                    guided_decoding=guide))
                result.update(response=reply.text, success=True, generated_tokens=len(reply.token_ids),
                              prompt_tokens=reply.prompt_tokens, finish_reason=reply.finish_reason)
                if args.output_format in ("single_token", "path_word", "scene_description"):
                    result["generated_token_ids"] = list(reply.token_ids)
                result["inference_latency_seconds"] = time.perf_counter() - started
                result["chat_ms"] = (time.perf_counter() - chat_started) * 1000
                if stage_timings is not None:
                    result.update(stage_timings)
                    result["response_finalize_ms"] = result["chat_ms"] - sum(stage_timings.values())
                # 기존 시멘틱 모듈이 사용하는 밀리초 필드도 제공한다.
                result["latency_ms"] = round(result["inference_latency_seconds"] * 1000, 3)
                if args.output_format == "scene_description":
                    result["image_sha256"] = digest
                    attach_scene_description_result(result)
                elif args.output_format in ("single_token", "path_word"):
                    result["image_sha256"] = digest
                    if args.output_format == "single_token":
                        attach_single_token_result(result, label_ids, eos_ids)
                    else:
                        attach_path_word_result(result, eos_ids)
                else:
                    attach_semantic_result(result, args.forward_view, profile="minimal", omit_visibility=args.omit_visibility)
            except (OSError, ValueError, RuntimeError) as error:
                result.update(success=False, error_type=type(error).__name__, error=str(error))
                LOGGER.exception("이미지 추론 실패: %s", image)
            result["latency_seconds"] = time.perf_counter() - started
            metadata["predictions"].append(result)
            LOGGER.info("반복 %d: %.3f초 / %s", index, result["latency_seconds"], result["response"])
    except (OSError, ValueError, RuntimeError) as error:
        metadata["setup_error"] = {"type": type(error).__name__, "message": str(error)}
        LOGGER.exception("모델·엔진 준비 실패")
    finally:
        if model is not None:
            model.close()
        (args.output_dir / "predictions.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        fields = ["image", "repeat_index", "warmup", "encoder_cache_possible", "response_encoding", "response", "success", "error_type", "error",
                  "latency_seconds", "inference_latency_seconds", "generated_tokens", "prompt_tokens",
                  "finish_reason", "semantic_success", "semantic_error", "pipeline_success",
                  "latency_ms", "postprocess_latency_ms", "pipeline_latency_ms", "input_prepare_ms",
                  "chat_ms", "request_prepare_ms", "native_request_ms", "response_finalize_ms",
                  "classification_success", "single_token_verified", "classification_tokens", "termination_tokens",
                  "image_number", "diagnostic_success", "response_words", "word_budget_met"]
        with (args.output_dir / "benchmark.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(metadata["predictions"])
    success_key = "diagnostic_success" if args.output_format == "scene_description" else "classification_success" if args.output_format in ("single_token", "path_word") else "pipeline_success"
    return 0 if metadata["predictions"] and all(p.get(success_key, False)
                                               for p in metadata["predictions"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
