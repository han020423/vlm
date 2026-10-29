"""
JetPack 5를 유지하면서 새 후보 VLM을 llama.cpp CUDA 런타임으로 평가한다.

Python이 모델 서버를 한 번 실행하고 단일 이미지 또는 선정 이미지 목록을
처리한다. 기존 Prompt, 이미지 선정 및 JSON/CSV 저장 코드를 재사용한다.
"""

import argparse
import base64
import hashlib
import io
import json
import logging
import mimetypes
import os
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from huggingface_hub import hf_hub_download
from PIL import Image
from evaluation.run_benchmark import find_images, save_results
from src.inference import DEFAULT_PROMPT, configure_logging, create_error_result
from src.semantic import (
    add_semantic_arguments, resolve_semantic_arguments, attach_semantic_result,
    semantic_schema_version, semantic_json_schema, status_json_schema, minimal_json_schema,
    build_compact_prompt, build_values_prompt, build_minimal_prompt,
)

LOGGER = logging.getLogger("vlm.gguf")


class FlashAttentionUnsupportedError(RuntimeError):
    """현재 빌드에서 Flash Attention이 CPU 대체 실행된 조건을 구분한다."""


def check_attention_backend(args, output_dir):
    """GPU 실험이 CPU 대체 실행을 정상 GPU 결과로 저장하지 않도록 검사한다."""
    if args.flash_attention == "off":
        return
    path = output_dir / "server.log"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines() if path.is_file() else []
    for line in lines:
        text = line.lower()
        if "flash attention" in text and ("falling back to cpu" in text or
                (args.flash_attention == "on" and "not supported" in text)):
            raise FlashAttentionUnsupportedError(line.strip())


# 원본 모델과 GGUF 배포자를 구분하고 리비전을 고정해 재실행 조건을 보존한다.
GGUF_MODELS = {
    "smolvlm2_500m": {
        "model_id": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "repo_id": "ggml-org/SmolVLM2-500M-Video-Instruct-GGUF",
        "revision": "ccd7aae53bcb1997355c2f094959e72b3642ce17",
        "model_file": "SmolVLM2-500M-Video-Instruct-f16.gguf",
        "mmproj_file": "mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf",
        "weight_format": "F16", "publisher": "runtime_maintainer_conversion",
    },
    "internvl35_1b": {
        "model_id": "OpenGVLab/InternVL3_5-1B",
        "repo_id": "bartowski/OpenGVLab_InternVL3_5-1B-GGUF",
        "revision": "71d4c57364341da8c1768fcad62f581e52e47c9e",
        "model_file": "OpenGVLab_InternVL3_5-1B-bf16.gguf",
        "mmproj_file": "mmproj-OpenGVLab_InternVL3_5-1B-f16.gguf",
        "weight_format": "BF16 + F16 projector", "publisher": "community",
        "chat_template_kwargs": {"enable_thinking": False},
    },
    "qwen": {
        "model_id": "Qwen/Qwen2-VL-2B-Instruct",
        "repo_id": "ggml-org/Qwen2-VL-2B-Instruct-GGUF",
        "revision": "bb307c036e8a1ed7b663bbd0c35b41c4c9294cfd",
        "model_file": "Qwen2-VL-2B-Instruct-f16.gguf",
        "mmproj_file": "mmproj-Qwen2-VL-2B-Instruct-f16.gguf",
        "weight_format": "F16", "publisher": "runtime_maintainer_conversion",
    },
    "smolvlm500m": {
        "model_id": "HuggingFaceTB/SmolVLM-500M-Instruct",
        "repo_id": "ggml-org/SmolVLM-500M-Instruct-GGUF",
        "revision": "72e986006ef53e37cdd3f6d4241c90b0f01df376",
        "model_file": "SmolVLM-500M-Instruct-f16.gguf",
        "mmproj_file": "mmproj-SmolVLM-500M-Instruct-f16.gguf",
        "weight_format": "F16", "publisher": "runtime_maintainer_conversion",
    },
    "qwen3vl2b": {
        "model_id": "Qwen/Qwen3-VL-2B-Instruct",
        "repo_id": "Qwen/Qwen3-VL-2B-Instruct-GGUF",
        "revision": "52d6c8ffea26cc873ac5ad116f8631268d7eb503",
        "model_file": "Qwen3VL-2B-Instruct-F16.gguf",
        "mmproj_file": "mmproj-Qwen3VL-2B-Instruct-F16.gguf",
        "weight_format": "F16", "publisher": "official",
    },
    "qwen35_08b": {
        "model_id": "Qwen/Qwen3.5-0.8B",
        "repo_id": "unsloth/Qwen3.5-0.8B-GGUF",
        "revision": "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0",
        "model_file": "Qwen3.5-0.8B-BF16.gguf",
        "mmproj_file": "mmproj-F16.gguf",
        "weight_format": "BF16 + F16 projector", "publisher": "community",
        # 공식 0.8B는 기본 non-thinking이다. GGUF 템플릿의 기본값 차이를 보정한다.
        "chat_template_kwargs": {"enable_thinking": False},
    },
    "lfm25_450m": {
        "model_id": "LiquidAI/LFM2.5-VL-450M",
        "repo_id": "LiquidAI/LFM2.5-VL-450M-GGUF",
        "revision": "1abed04b6fe71314d8c446a1371c03d7c332266d",
        "model_file": "LFM2.5-VL-450M-F16.gguf",
        "mmproj_file": "mmproj-LFM2.5-VL-450m-F16.gguf",
        "weight_format": "F16", "publisher": "official",
    },
    "cosmos2_2b": {
        "model_id": "nvidia/Cosmos-Reason2-2B",
        "repo_id": "apolo13x/Cosmos-Reason2-2B-GGUF",
        "revision": "6efd567dd99d4cf9d54cc80ea38e878ae25700dc",
        "model_file": "Cosmos-Reason2-2B-F16.gguf",
        "mmproj_file": "mmproj-Cosmos-Reason2-2B-F16.gguf",
        "weight_format": "F16", "publisher": "community",
    },
}


def file_sha256(path):
    """큰 가중치 파일의 무결성을 추가 RAM 점유 없이 확인한다."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_weight_spec(model, weight_format):
    """양자화 비교는 공식 고정 리비전의 본체만 바꾸고 시각 인코더는 F16로 유지한다."""
    spec = dict(GGUF_MODELS[model])
    if weight_format in ("q8_0", "q4_k_m"):
        if model in ("smolvlm2_500m", "internvl35_1b") and weight_format == "q8_0":
            spec["model_file"] = spec["model_file"].replace("-f16.gguf", "-Q8_0.gguf").replace("-bf16.gguf", "-Q8_0.gguf")
        elif model == "qwen3vl2b":
            spec["model_file"] = "Qwen3VL-2B-Instruct-%s.gguf" % weight_format.upper()
        else:
            raise ValueError("Q8는 Qwen3-VL·SmolVLM2·InternVL3.5, Q4는 Qwen3-VL에 지원합니다.")
        spec["weight_format"] = weight_format.upper()
    return spec


def prepare_weights(spec, cache_dir, weight_format="original", quantizer=None):
    """접근 승인 조작 없이 공개된 고정 리비전의 가중치를 가져온다."""
    paths = []
    for key in ("model_file", "mmproj_file"):
        LOGGER.info("모델 파일 준비: %s / %s", spec["repo_id"], spec[key])
        paths.append(hf_hub_download(
            repo_id=spec["repo_id"], filename=spec[key],
            revision=spec["revision"], cache_dir=str(cache_dir), token=False,
        ))
    if weight_format != "f16" or spec["weight_format"] == "F16":
        return paths
    if spec["weight_format"] != "BF16 + F16 projector":
        raise ValueError("현재 F16 변환은 BF16 본체·F16 projector 구성에만 적용합니다.")
    if quantizer is None or not Path(quantizer).is_file():
        raise FileNotFoundError("F16 변환에 llama-quantize 실행 파일이 필요합니다.")
    folder = cache_dir / "converted" / spec["repo_id"].replace("/", "--") / spec["revision"]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / spec["model_file"].replace("-BF16", "-F16").replace("-bf16", "-f16")
    record = target.with_suffix(".conversion.json")
    source_hash = file_sha256(paths[0])
    if target.exists():
        if not record.is_file():
            raise RuntimeError("출처 기록 없는 기존 변환 파일은 덮어쓰지 않습니다: %s" % target)
        note = json.loads(record.read_text(encoding="utf-8"))
        if note["source_sha256"] != source_hash or note["output_sha256"] != file_sha256(target):
            raise RuntimeError("기존 F16 변환 파일 또는 원본 해시가 다릅니다.")
    else:
        # BF16 원본은 보존한다. 완료 전에 최종 파일명으로 노출하지 않아 부분 파일 재사용을 막는다.
        temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".partial")
        command = [str(quantizer), paths[0], str(temporary), "F16", "4"]
        LOGGER.info("BF16 원본을 보존하고 F16 변환본을 생성합니다: %s", target)
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        target.with_suffix(".conversion.log").write_text(result.stdout, encoding="utf-8")
        if result.returncode:
            raise RuntimeError("F16 변환 실패. 부분 출력과 로그를 보존했습니다: %s" % temporary)
        temporary.rename(target)
        note = {"source_path": paths[0], "source_sha256": source_hash,
                "output_path": str(target), "output_sha256": file_sha256(target),
                "source_format": spec["weight_format"], "output_format": "F16",
                "command": command, "scope": "부동소수점 변환이며 4/8비트 양자화·학습 아님"}
        record.write_text(json.dumps(note, ensure_ascii=False, indent=2), encoding="utf-8")
    paths[0] = str(target)
    return paths


def request_json(url, payload=None, timeout=300):
    """로컬 서버를 호출하고 HTTP 오류 본문도 원인 확인을 위해 보존한다."""
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError("HTTP %s: %s" % (error.code, detail)) from error


def start_server(args, weights, output_dir):
    """모델을 한 번 로드하고 직접 시작한 프로세스와 준비 시간(ms)을 반환한다.

    다운로드는 준비 시간에서 제외한다. 종료·제한 시간 초과 시 시작한 서버를
    정리하고 예외를 전달하며, 상세 CUDA 오류는 server.log에 남긴다.
    """
    server = args.server.resolve()
    if not server.is_file():
        raise FileNotFoundError("llama-server 실행 파일이 없습니다: %s" % server)
    # 이미 실행 중인 다른 서버에 잘못 연결하지 않도록 포트 사용 여부를 먼저 확인한다.
    with socket.socket() as probe:
        # 종료된 서버의 TIME_WAIT는 활성 서버가 아니다. 연속 평가 때 오인하지 않는다.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", args.port))
    command = [
        str(server), "-m", weights[0], "--mmproj", weights[1],
        "--host", "127.0.0.1", "--port", str(args.port),
        "--alias", args.model, "--gpu-layers", "all", "--fit", "off",
        "--ctx-size", str(args.context_size), "--parallel", "1",
        "--threads", str(args.threads), "--flash-attn", args.flash_attention,
        "--image-min-tokens", str(args.image_min_tokens),
        "--image-max-tokens", str(args.image_max_tokens),
        "--jinja", "--reasoning-format", "none", "--no-warmup", "--log-verbosity", "4",
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "server_command.json").write_text(
        json.dumps(command, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    server_environment = dict(os.environ, GGML_CUDA_CUBLAS_COMPUTE_TYPE=args.cublas_compute_type)
    (output_dir / "server_environment.json").write_text(
        json.dumps({"GGML_CUDA_CUBLAS_COMPUTE_TYPE": args.cublas_compute_type}, indent=2), encoding="utf-8")
    started = time.perf_counter()
    with (output_dir / "server.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=server_environment)
    try:
        deadline = started + args.load_timeout
        while time.perf_counter() < deadline:
            if process.poll() is not None:
                raise RuntimeError("모델 서버 종료(%s): %s/server.log 확인" % (
                    process.returncode, output_dir))
            try:
                if request_json("http://127.0.0.1:%s/health" % args.port, timeout=2).get("status") == "ok":
                    return process, (time.perf_counter() - started) * 1000
            except (RuntimeError, URLError, TimeoutError, socket.timeout):
                # 로딩 중 503은 정상이며 제한 시간까지 기다린다.
                time.sleep(0.5)
        raise TimeoutError("모델 서버 로딩 제한 시간을 초과했습니다.")
    except BaseException:
        stop_server(process)
        raise


def stop_server(process):
    """평가 종료·중단 시 직접 시작한 서버를 확실히 종료한다."""
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def encode_image(image_path, max_edge=0):
    """원본을 보존하고, 선택적으로 긴 변을 제한한 전송 이미지와 처리 정보를 반환한다.

    기본값 0은 기존 원본 바이트를 그대로 사용한다. 축소 실험에서는 추가 JPEG
    손실을 피하려고 메모리 안에서 PNG로 인코딩하며 이 비용도 전체 지연에 포함한다.
    """
    with Image.open(image_path) as image:
        original_size = image.size
        image.verify()
    resized = max_edge > 0 and max(original_size) > max_edge
    if resized:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            effective_size = image.size
            with io.BytesIO() as buffer:
                image.save(buffer, format="PNG")
                payload = buffer.getvalue()
        mime = "image/png"
    else:
        payload = image_path.read_bytes()
        effective_size = original_size
        mime = mimetypes.guess_type(str(image_path))[0] or "image/jpeg"
    return base64.b64encode(payload).decode("ascii"), mime, {
        "max_edge": max_edge, "resized": resized,
        "original_size": list(original_size), "effective_size": list(effective_size),
        "transmitted_mime": mime,
        "transmitted_sha256": hashlib.sha256(payload).hexdigest(),
        "source_sha256": file_sha256(image_path),
    }


def build_user_grammar(profile, forward_view=False, encoding="json", minified=False, omit_visibility=False):
    """프로젝트의 고정 스키마를 사용자 GBNF로 바꿔 생성 프리필 충돌을 피한다.

    필요한 객체·유한 배열·문자열·열거값만 처리한다. 새로운 스키마 요소는
    조용히 무시하지 않고 오류로 알리며 교차 필드 일관성은 기존 파서가 검증한다.
    """
    if minified and encoding != "json":
        raise ValueError("공백 제거는 JSON 출력에만 적용합니다.")
    if omit_visibility and (profile != "minimal" or encoding != "json"):
        raise ValueError("시야 생략은 minimal JSON에만 적용합니다.")
    if encoding == "codes":
        if profile != "minimal":
            raise ValueError("상태 코드는 minimal 프로필에만 적용합니다.")
        return 'root ::= [NPU] [NPU] [CLU] ' + ('[CBXU]' if forward_view else '"U"') + '\n'
    if encoding == "values":
        if profile != "minimal":
            raise ValueError("상태 단어는 minimal 프로필에만 적용합니다.")
        rules = ['root ::= people " " equipment " " visibility " " path']
        for field, rule in minimal_json_schema(forward_view)["properties"].items():
            rules.append(field + " ::= " + " | ".join(json.dumps(v) for v in rule["enum"]))
        return "\n".join(rules) + "\n"
    if encoding != "json":
        raise ValueError("허용되지 않은 인코딩입니다.")
    schema = {"full": semantic_json_schema, "status": status_json_schema,
              "minimal": minimal_json_schema}[profile](forward_view)
    if omit_visibility:
        schema = minimal_json_schema(forward_view, True)
    rules = ['ws ::= ""' if minified else r'ws ::= [ \t\n\r]*',
             r'jsonchar ::= [^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})']

    def literal(value):
        # JSON 문자열 자체를 GBNF 문자열 리터럴 안에 넣으므로 두 단계로 이스케이프한다.
        return json.dumps(json.dumps(value, ensure_ascii=False), ensure_ascii=False)

    def visit(node, name):
        kind = node.get("type")
        if "enum" in node:
            if set(node) != {"type", "enum"} or kind != "string" or not node["enum"]:
                raise ValueError("지원하지 않는 열거형 스키마")
            expression = " | ".join(literal(value) for value in node["enum"])
        elif kind == "object":
            if (set(node) != {"type", "properties", "required", "additionalProperties"}
                    or node["additionalProperties"] is not False
                    or node["required"] != list(node["properties"])):
                raise ValueError("모든 고정 키가 필수인 객체 스키마만 지원합니다.")
            fields = [literal(key) + ' ws ":" ws ' + visit(value, name + "-" + key)
                      for key, value in node["properties"].items()]
            expression = '"{" ws ' + ' ws "," ws '.join(fields) + ' ws "}"'
        elif kind == "array":
            if set(node) != {"type", "items", "maxItems"} or node["maxItems"] < 1:
                raise ValueError("양수 maxItems가 있는 배열 스키마만 지원합니다.")
            item = visit(node["items"], name + "-item")
            expression = ('"[" ws (' + item + ' (ws "," ws ' + item + '){0,'
                          + str(node["maxItems"] - 1) + '})? ws "]"')
        elif kind == "string":
            if set(node) - {"type", "minLength", "maxLength"} or "maxLength" not in node:
                raise ValueError("길이 제한이 있는 문자열 스키마만 지원합니다.")
            expression = ('"\\\"" jsonchar{' + str(node.get("minLength", 0)) + ","
                          + str(node["maxLength"]) + '} "\\\""')
        else:
            raise ValueError("지원하지 않는 스키마 타입: %s" % kind)
        rules.append(name + " ::= " + expression)
        return name

    visit(schema, "observation")
    return 'root ::= observation ws\n' + "\n".join(rules) + "\n"


def infer_image(args, spec, image_path, load_ms):
    """원본 이미지와 Prompt를 보내 공통 결과 필드와 상세 서버 응답을 반환한다.

    전체 시간은 이미지 읽기부터 응답 수신까지다. 서버의 decode 시간은 따로
    저장한다. 이미지 손상, HTTP 오류, Timeout과 빈 응답은 호출자가 기록한다.
    """
    started = time.perf_counter()
    encoded, mime, image_preprocessing = encode_image(image_path, args.image_max_edge)
    preprocessing_ms = (time.perf_counter() - started) * 1000
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (mime, encoded)}},
            {"type": "text", "text": args.prompt},
        ]}],
        "temperature": 0, "max_tokens": args.max_new_tokens, "stream": False,
        "seed": 1, "cache_prompt": False, "reasoning_format": "none",
        "chat_template_kwargs": spec.get("chat_template_kwargs", {}),
    }
    if args.semantic_grammar:
        if args.grammar_transport == "user_gbnf":
            # 사용자 문법은 템플릿의 생성 프리필을 다시 소비하지 않는다. 자동 재시도는 하지 않는다.
            payload["grammar"] = args.user_grammar
        else:
            schema = {"full": semantic_json_schema, "status": status_json_schema,
                      "minimal": minimal_json_schema}[args.semantic_profile]
            payload["response_format"] = {"type": "json_object", "schema":
                minimal_json_schema(args.forward_view, True) if args.omit_visibility else schema(args.forward_view)}
    # HTTP 왕복뿐 아니라 이미지 읽기·검증·Base64 변환도 전체 Latency에 포함한다.
    request_started = time.perf_counter()
    response = request_json("http://127.0.0.1:%s/v1/chat/completions" % args.port,
                            payload, args.request_timeout)
    latency_ms = (time.perf_counter() - started) * 1000
    choice = response["choices"][0]
    content = choice["message"].get("content") or ""
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("모델 서버가 빈 응답을 반환했습니다.")
    timing = response.get("timings", {})
    usage = response.get("usage", {})
    return {
        "image": str(image_path), "model": args.model, "model_id": spec["model_id"],
        "image_sha256": image_preprocessing["source_sha256"],
        "prompt": args.prompt, "response": content, "success": True,
        "error_type": None, "error": None, "load_latency_ms": round(load_ms, 3),
        "latency_ms": round(latency_ms, 3),
        # llama.cpp 서버의 decode 시간은 PyTorch model.generate 시간과 범위가 다르다.
        "inference_latency_ms": None,
        "generation_latency_ms": timing.get("predicted_ms"),
        "prompt_eval_latency_ms": timing.get("prompt_ms"),
        "image_preprocessing_latency_ms": round(preprocessing_ms, 3),
        "request_latency_ms": round((time.perf_counter() - request_started) * 1000, 3),
        "response_encoding": args.minimal_encoding,
        "generated_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "finish_reason": choice.get("finish_reason"),
        "peak_cuda_memory_gib": None,
        "runtime": "llama.cpp CUDA", "weight_format": args.selected_weight_format,
        "image_preprocessing": image_preprocessing,
        "server_response": response,
    }


def parse_args():
    """모델과 평가 조건을 CLI에서 읽는다."""
    parser = argparse.ArgumentParser(description="Jetson GGUF 후보 모델 평가")
    parser.add_argument("--model", choices=sorted(GGUF_MODELS), required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--dataset", type=Path)
    parser.add_argument("--image-manifest", type=Path)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--prompt")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_DIR / "models/huggingface")
    parser.add_argument("--server", type=Path, default=PROJECT_DIR / "models/runtime/llama.cpp/build/bin/llama-server")
    parser.add_argument("--weight-format", choices=("original", "f16", "q8_0", "q4_k_m"), default="original",
                        help="Q8는 Qwen3-VL·SmolVLM2·InternVL3.5, Q4는 Qwen3-VL 본체만 교체하며 시각 인코더는 F16입니다.")
    parser.add_argument("--flash-attention", choices=("off", "on", "auto"), default="off",
                        help="on은 지원 실패를 숨기지 않습니다. 실제 활성 여부는 서버 로그에 기록합니다.")
    parser.add_argument("--quantizer", type=Path,
                        default=PROJECT_DIR / "models/runtime/llama.cpp/build/bin/llama-quantize")
    parser.add_argument("--cublas-compute-type", choices=("auto", "f32"), default="auto",
                        help="f32은 CUDA cuBLAS 연산 형식을 명시합니다. GPU·F16 가중치는 유지합니다.")
    parser.add_argument("--output-root", type=Path, default=PROJECT_DIR / "results/gguf")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--context-size", type=int, default=4096)
    parser.add_argument("--image-min-tokens", type=int, default=256)
    parser.add_argument("--image-max-tokens", type=int, default=768)
    parser.add_argument("--image-max-edge", type=int, default=0,
                        help="전송 이미지의 긴 변 제한(px). 0이면 기존 원본을 그대로 사용합니다.")
    parser.add_argument("--load-timeout", type=float, default=180)
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument("--warmup", action="store_true",
                        help="첫 이미지를 한 번 준비 실행하고 본 평가에서는 그 결과·지연을 제외합니다.")
    parser.add_argument("--repeats", type=int, default=1, help="동일 서버를 유지한 채 이미지 목록을 반복합니다.")
    parser.add_argument("--minimal-encoding", choices=("json", "codes", "values"), default="json",
                        help="codes는 네 글자, values는 네 상태 단어로 전송하며 내부 상태를 유지합니다.")
    parser.add_argument("--short-prompt", action="store_true", help="codes의 별도 지시문 축약 실험입니다.")
    parser.add_argument("--minified-json", action="store_true",
                        help="minimal JSON의 키·값·Prompt는 유지하고 출력의 외부 공백만 제거합니다.")
    parser.add_argument("--omit-visibility", action="store_true",
                        help="minimal JSON에서 시야 지시·키·이벤트 평가만 생략하는 선택 실험입니다.")
    add_semantic_arguments(parser)
    parser.add_argument("--semantic-grammar", action="store_true",
                        help="GGUF 서버에서 출력 문법을 강제합니다. --semantic이 필요합니다.")
    parser.add_argument("--grammar-transport", choices=("auto", "response-format", "user-gbnf"),
                        default="auto", help="auto는 Qwen3.5에 사용자 GBNF, 다른 후보에 response_format을 사용합니다.")
    args = parser.parse_args()
    explicit_prompt = args.prompt is not None
    args = resolve_semantic_arguments(args, parser)
    if args.omit_visibility:
        if not (args.semantic and args.semantic_profile == "minimal" and args.minimal_encoding == "json"):
            parser.error("--omit-visibility는 --semantic --semantic-profile minimal의 JSON 출력이 필요합니다.")
        if not explicit_prompt:
            args.prompt = build_minimal_prompt(args.forward_view, True)
    if args.minimal_encoding in ("codes", "values"):
        if not (args.semantic and args.semantic_profile == "minimal" and args.semantic_grammar):
            parser.error("codes/values는 --semantic --semantic-profile minimal --semantic-grammar가 필요합니다.")
        if args.grammar_transport == "response-format":
            parser.error("codes/values는 사용자 GBNF만 사용합니다.")
        if not explicit_prompt:
            args.prompt = (build_values_prompt(args.forward_view) if args.minimal_encoding == "values"
                           else build_compact_prompt(args.forward_view, args.short_prompt))
    if args.short_prompt and (args.minimal_encoding != "codes" or explicit_prompt):
        parser.error("--short-prompt는 사용자 Prompt 없이 codes와 함께 사용해야 합니다.")
    if args.minified_json and not (args.semantic and args.semantic_profile == "minimal" and
                                  args.semantic_grammar and args.minimal_encoding == "json" and
                                  args.grammar_transport != "response-format"):
        parser.error("--minified-json은 minimal JSON·시멘틱·사용자 GBNF 문법이 필요합니다.")
    try:
        selected_spec = select_weight_spec(args.model, args.weight_format)
    except ValueError as error:
        parser.error(str(error))
    args.selected_weight_format = "F16" if args.weight_format == "f16" else selected_spec["weight_format"]
    if args.prompt is None:
        args.prompt = DEFAULT_PROMPT
    if args.semantic_grammar and not args.semantic:
        parser.error("--semantic-grammar는 --semantic과 함께 사용해야 합니다.")
    if args.grammar_transport != "auto" and not args.semantic_grammar:
        parser.error("--grammar-transport 지정은 --semantic-grammar와 함께 사용해야 합니다.")
    args.grammar_transport_requested = args.grammar_transport
    args.grammar_transport = ("none" if not args.semantic_grammar else
                              ("user_gbnf" if args.model == "qwen35_08b" or args.minimal_encoding in ("codes", "values") or args.minified_json else "response_format")
                              if args.grammar_transport == "auto" else args.grammar_transport.replace("-", "_"))
    args.user_grammar = (build_user_grammar(args.semantic_profile, args.forward_view, args.minimal_encoding,
                                         args.minified_json, args.omit_visibility)
                         if args.grammar_transport == "user_gbnf" else None)
    if not args.download_only and args.image is None and args.dataset is None:
        parser.error("--image 또는 --dataset이 필요합니다.")
    if min(args.max_new_tokens, args.context_size, args.threads, args.load_timeout, args.request_timeout, args.repeats) <= 0:
        parser.error("토큰 수·스레드·제한 시간은 양수여야 합니다.")
    if not 1 <= args.port <= 65535:
        parser.error("포트는 1~65535 사이여야 합니다.")
    if not 0 < args.image_min_tokens <= args.image_max_tokens:
        parser.error("이미지 토큰은 0 < 최소 <= 최대 조건을 만족해야 합니다.")
    if args.image_max_edge < 0:
        parser.error("이미지 긴 변 제한은 0 이상이어야 합니다.")
    return args


def main():
    """결과를 순차 저장하고 한 이미지의 추론 실패에도 다음 평가를 계속한다."""
    configure_logging()
    args = parse_args()
    spec = select_weight_spec(args.model, args.weight_format)
    if args.download_only:
        prepare_weights(spec, args.cache_dir, args.weight_format, args.quantizer)
        return
    image_paths = [args.image.resolve()] if args.image else find_images(args.dataset, args.image_manifest)
    if not image_paths:
        raise SystemExit("평가 이미지가 없습니다.")
    output_dir = args.output_root / args.model
    predictions, process, load_ms = [], None, None
    metadata = {
        "started_at": datetime.now().astimezone().isoformat(),
        "runtime": "llama.cpp CUDA", "dtype": args.selected_weight_format,
        "server_binary_sha256": file_sha256(args.server) if args.server.is_file() else None,
        # FA 커널은 공유 라이브러리에 들어가므로 실행 파일 해시만으로 빌드를 구분하지 않는다.
        "runtime_library_sha256": {p.name: file_sha256(p) for p in args.server.resolve().parent.glob("*.so") if p.is_file()},
        "weight_format_requested": args.weight_format,
        "cublas_compute_type": args.cublas_compute_type,
        "flash_attention_requested": args.flash_attention,
        "server_log_verbosity": 4, "runtime_condition_success": None,
        "gguf_source": spec, "context_size": args.context_size,
        "image_min_tokens": args.image_min_tokens, "image_max_tokens": args.image_max_tokens,
        "image_max_edge": args.image_max_edge,
        "threads": args.threads, "temperature": 0, "seed": 1,
        "cache_prompt": False, "reasoning_format": "none",
        "chat_template_kwargs": spec.get("chat_template_kwargs", {}),
        "memory_note": "외부 서버의 GPU 메모리는 PyTorch allocator로 측정하지 않는다.",
        "semantic_enabled": args.semantic,
        "semantic_schema_version": semantic_schema_version(args.semantic_profile, args.omit_visibility) if args.semantic else None,
        "omit_visibility": args.omit_visibility,
        "semantic_profile": args.semantic_profile if args.semantic else None,
        "forward_view_assumed": args.forward_view,
        "semantic_grammar": args.semantic_grammar,
        "grammar_transport": args.grammar_transport,
        "grammar_transport_requested": args.grammar_transport_requested,
        "grammar_sha256": hashlib.sha256(args.user_grammar.encode()).hexdigest() if args.user_grammar else None,
        "warmup_enabled": args.warmup,
        "warmup_result": None,
        "repeats": args.repeats, "unique_images": len(image_paths),
        "response_encoding": args.minimal_encoding, "short_prompt": args.short_prompt,
        "minified_json": args.minified_json,
    }
    # 빌드 커밋도 결과에 남겨 같은 소스로 재현할 수 있게 한다.
    try:
        metadata["runtime_commit"] = subprocess.check_output(
            ["git", "-C", str(args.server.resolve().parents[2]), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        metadata["runtime_commit"] = None
    cache = args.server.resolve().parents[1] / "CMakeCache.txt"
    metadata["runtime_cmake_sha256"] = file_sha256(cache) if cache.is_file() else None
    metadata["runtime_build_options"] = [line for line in cache.read_text().splitlines() if
        line.startswith(("GGML_CUDA", "CMAKE_CUDA_ARCHITECTURES:", "CMAKE_BUILD_TYPE:"))] if cache.is_file() else []

    def save():
        save_results(output_dir, args.model, spec["model_id"], args.prompt,
                     load_ms, predictions, args.max_new_tokens, "cuda:0", metadata)

    if args.user_grammar:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "user_grammar.gbnf").write_text(args.user_grammar, encoding="utf-8")
    LOGGER.info("출력 문법 전달 방식: %s", args.grammar_transport)
    fatal_attention_error = None
    try:
        try:
            weights = prepare_weights(spec, args.cache_dir, args.weight_format, args.quantizer)
            metadata["selected_weights"] = [{"path": path, "sha256": file_sha256(path)} for path in weights]
            conversion = Path(weights[0]).with_suffix(".conversion.json")
            metadata["weight_conversion"] = json.loads(conversion.read_text(encoding="utf-8")) if conversion.is_file() else None
            LOGGER.info("%s 모델 서버 로딩 시작", args.model)
            process, load_ms = start_server(args, weights, output_dir)
            LOGGER.info("모델 서버 준비 완료: %.1f ms", load_ms)
        except Exception as error:
            LOGGER.exception("모델 준비/로딩 실패: %s", error)
            for repeat_index in range(1, args.repeats + 1):
                for path in image_paths:
                    result = create_error_result(args.model, spec["model_id"], path, args.prompt, error)
                    result.update(repeat_index=repeat_index, response_encoding=args.minimal_encoding)
                    predictions.append(result)
            if args.semantic:
                for result in predictions:
                    result["response_encoding"] = args.minimal_encoding
                    attach_semantic_result(result, args.forward_view, args.semantic_profile, args.omit_visibility)
            save()
            raise SystemExit(1)
        if args.warmup:
            # 초기 커널 준비 비용을 본 평가에 섞지 않되 실제 준비 응답도 기록한다.
            LOGGER.info("준비 추론 시작(본 평가 제외): %s", image_paths[0].name)
            try:
                warmup = infer_image(args, spec, image_paths[0], load_ms)
                try:
                    check_attention_backend(args, output_dir)
                except FlashAttentionUnsupportedError as error:
                    # 대체 실행의 원본 응답은 보존하지만 GPU 성공·정확도 표본에는 넣지 않는다.
                    fatal_attention_error = error
                    warmup.update(success=False, error_type=type(error).__name__, error=str(error),
                                  runtime_condition_success=False)
                    metadata["runtime_condition_success"] = False
                    metadata["runtime_condition_error"] = str(error)
            except Exception as error:
                LOGGER.exception("준비 추론 실패: %s", error)
                warmup = create_error_result(args.model, spec["model_id"], image_paths[0], args.prompt, error, load_ms)
            if args.semantic:
                warmup["response_encoding"] = args.minimal_encoding
                attach_semantic_result(warmup, args.forward_view, args.semantic_profile, args.omit_visibility)
            metadata["warmup_result"] = warmup
            save()
        for repeat_index, image_path in ((i, p) for i in range(1, args.repeats + 1) for p in image_paths):
            LOGGER.info("이미지 추론 시작(%d/%d): %s", repeat_index, args.repeats, image_path.name)
            try:
                if fatal_attention_error is not None:
                    raise fatal_attention_error
                result = infer_image(args, spec, image_path, load_ms)
                check_attention_backend(args, output_dir)
                LOGGER.info("추론 완료: %.1f ms, %s tokens, 종료 %s",
                            result["latency_ms"], result["generated_tokens"], result["finish_reason"])
            except Exception as error:
                if fatal_attention_error is not None:
                    LOGGER.error("미지원 조건으로 추론 생략: %s", image_path.name)
                else:
                    LOGGER.exception("이미지 추론 실패: %s", error)
                raw_result = result if isinstance(error, FlashAttentionUnsupportedError) and fatal_attention_error is None else None
                result = create_error_result(args.model, spec["model_id"], image_path,
                                             args.prompt, error, load_ms)
                if isinstance(error, FlashAttentionUnsupportedError):
                    result["inference_not_run"] = fatal_attention_error is not None
                    if raw_result is not None:
                        result["response"] = raw_result.get("response")
                        result["invalid_runtime_latency_ms"] = raw_result.get("latency_ms")
                    fatal_attention_error = error
                    metadata["runtime_condition_success"] = False
                    metadata["runtime_condition_error"] = str(error)
                result.update(runtime="llama.cpp CUDA", weight_format=args.selected_weight_format)
            result.update(repeat_index=repeat_index, response_encoding=args.minimal_encoding)
            if args.semantic:
                attach_semantic_result(result, args.forward_view, args.semantic_profile, args.omit_visibility)
                LOGGER.info("시멘틱 검증: %s, %s", result["semantic_success"], result["semantic_error_type"])
            predictions.append(result)
            save()
    finally:
        stop_server(process)
        # CLI 지정과 실제 커널 활성화는 다를 수 있으므로 실행 로그의 근거를 보존한다.
        log_path = output_dir / "server.log"
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines() if log_path.is_file() else []
        metadata["attention_runtime_evidence"] = [line for line in lines if
            "flash_attn" in line.lower() or "flash attention" in line.lower()]
        if metadata["runtime_condition_success"] is None:
            metadata["runtime_condition_success"] = bool(predictions) and all(p["success"] for p in predictions)
        save()
    LOGGER.info("평가 완료: 성공 %d/%d, 결과 %s",
                sum(item["success"] for item in predictions), len(predictions), output_dir)
    if args.semantic:
        LOGGER.info("시멘틱 성공: %d/%d", sum(item["semantic_success"] for item in predictions), len(predictions))
    if not all(item.get("pipeline_success", item["success"]) for item in predictions):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
