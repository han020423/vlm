"""현재 젯슨에서 소형 VLM의 동일 세 상태 출력을 비교한다.

기존 GGUF 평가기의 PyTorch 의존성 없이 CUDA 서버와 Edge-LLM을 실행한다.
모델 준비는 추론 지연에서 제외하고 원본 응답·실패·내부 이벤트를 보존한다.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import logging
import mimetypes
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.test_edgellm import output_settings, select_manifest_entries
from src.semantic import attach_semantic_result, minimal_json_schema, MINIMAL_FIELD_KEYS

LOGGER = logging.getLogger("vlm.small_speed")
EVENT_KEYS = ("people", "equipment", "cargo", "path", "event", "hazard", "action", "summary")
OBJECT_STATES = ("in_path", "outside_path", "not_observed", "unknown")
PATH_EVENTS = ("multiple_obstacles_in_path", "person_in_path", "equipment_in_path",
               "cargo_in_path", "path_blocked_suspected", "no_obstacle_observed", "unknown")


def event_output_guide():
    """기존 세 상태와 다른 출력 형식만 제한하며 판정 내용은 강제하지 않는다."""
    objects = "|".join(OBJECT_STATES)
    pattern = r'\{' + ",".join('"' + key + '":"(' + objects + ')"'
                              for key in EVENT_KEYS[:3])
    pattern += ',"path":"(blocked_suspected|clear|unknown)"'
    pattern += ',"event":"(' + "|".join(PATH_EVENTS) + ')"'
    pattern += ',"hazard":(true|false|null),"action":"(stop|none|review)"'
    pattern += r''',"summary":"[A-Za-z0-9 .,;:!?()/'-]*"\}'''
    return ("regex", pattern)


def validate_event_output(text):
    """모델 JSON을 변경하지 않고 형식 오류와 이벤트 규칙 위반을 구분한다."""
    pairs = json.loads(text, object_pairs_hook=list)
    if not isinstance(pairs, list) or any(not isinstance(p, tuple) or len(p) != 2 for p in pairs):
        raise ValueError("JSON 객체가 필요합니다.")
    if tuple(p[0] for p in pairs) != EVENT_KEYS:
        raise ValueError("키 순서·누락·중복·추가 키를 확인하세요.")
    value = dict(pairs)
    if any(value[k] not in OBJECT_STATES for k in EVENT_KEYS[:3]):
        raise ValueError("객체 공간 상태가 허용 범위를 벗어났습니다.")
    if value["path"] not in ("blocked_suspected", "clear", "unknown") or value["event"] not in PATH_EVENTS:
        raise ValueError("경로 또는 이벤트 값이 허용 범위를 벗어났습니다.")
    if value["hazard"] is not None and type(value["hazard"]) is not bool:
        raise ValueError("hazard는 bool 또는 null이어야 합니다.")
    if value["action"] not in ("stop", "none", "review") or not isinstance(value["summary"], str):
        raise ValueError("action 또는 summary 형식이 잘못되었습니다.")
    summary = value["summary"]
    if not summary.isascii() or not any(c.isalpha() for c in summary) or not 1 <= len(summary.split()) <= 10:
        raise ValueError("summary는 10단어 이하의 영어 문장이어야 합니다.")
    in_path = [k for k in EVENT_KEYS[:3] if value[k] == "in_path"]
    if len(in_path) > 1:
        expected = "multiple_obstacles_in_path"
    elif in_path:
        expected = {"people": "person_in_path", "equipment": "equipment_in_path", "cargo": "cargo_in_path"}[in_path[0]]
    elif value["path"] == "blocked_suspected":
        expected = "path_blocked_suspected"
    elif value["path"] == "clear" and all(value[k] in ("outside_path", "not_observed") for k in EVENT_KEYS[:3]):
        expected = "no_obstacle_observed"
    else:
        expected = "unknown"
    hazard, action = ((None, "review") if expected == "unknown" else
                      (False, "none") if expected == "no_obstacle_observed" else (True, "stop"))
    errors = []
    if value["event"] != expected:
        errors.append("객체/경로 상태와 event 선택 규칙이 일치하지 않습니다.")
    if value["hazard"] is not hazard or value["action"] != action:
        errors.append("객체/경로 상태와 hazard/action 선택 규칙이 일치하지 않습니다.")
    return value, errors


def request_json(url, payload=None, timeout=180):
    """로컬 모델 서버의 오류 본문을 원인 확인용으로 보존한다."""
    body = json.dumps(payload).encode() if payload is not None else None
    request = Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read().decode(errors='replace')}") from error


def image_input(path, max_edge):
    """원본을 보존하고 전체 장면의 긴 변만 줄여 두 런타임에 같은 바이트를 보낸다."""
    from PIL import Image
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as source:
        original_size = source.size
        image = source.convert("RGB")
        image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        with io.BytesIO() as buffer:
            image.save(buffer, format="PNG")
            media = buffer.getvalue()
    return "data:image/png;base64," + base64.b64encode(media).decode(), {
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "sent_sha256": hashlib.sha256(media).hexdigest(),
        "original_size": list(original_size), "sent_size": list(image.size),
    }


def keyed_gbnf():
    """세 필드의 모든 상태를 허용하며 정답과 무관한 출력 표현만 제한한다."""
    schema = minimal_json_schema(True, True)["properties"]
    parts = []
    for key, field in MINIMAL_FIELD_KEYS.items():
        if field in schema:
            parts.append(json.dumps(key + "=") + " (" + " | ".join(
                json.dumps(value) for value in schema[field]["enum"]) + ")")
    return "root ::= " + ' ";" '.join(parts) + "\n"


def stop_server(process):
    """종료 시 직접 시작한 서버만 정리한다."""
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--runtime", choices=("edgellm", "gguf"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--engine-cache", type=Path, default=ROOT / "models/edgellm_speed14")
    parser.add_argument("--model-file", type=Path)
    parser.add_argument("--projector", type=Path)
    parser.add_argument("--weight-format", default="F16")
    parser.add_argument("--server", type=Path, default=ROOT / "models/runtime/llama.cpp-speed14/build/bin/llama-server")
    parser.add_argument("--port", type=int, default=8097)
    parser.add_argument("--flash-attention", choices=("on", "off", "auto"), default="on")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/evaluation50/manifest.json")
    parser.add_argument("--numbers", type=int, nargs="+")
    parser.add_argument("--image-edge", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--image-tokens", type=int, default=768)
    parser.add_argument("--image-min-tokens", type=int, default=256,
                        help="GGUF 전처리의 최소 시각 토큰. 기존 비교 기본값은 유지한다.")
    parser.add_argument("--event-prompt", type=Path,
                        help="별도 실험용 8필드 영어 프롬프트. 운영 스키마나 기본값은 바꾸지 않는다.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("원본 결과 보존을 위해 새 출력 폴더를 지정하세요.")
    if (args.image_edge < 1 or args.max_new_tokens < 1 or args.image_tokens < 256
            or args.image_min_tokens < 1 or args.image_min_tokens > args.image_tokens):
        parser.error("이미지·생성 상한을 확인하세요.")
    if args.runtime != "gguf" and args.image_min_tokens != 256:
        parser.error("최소 시각 토큰 변경은 GGUF 실행에만 적용됩니다.")
    if args.event_prompt and args.runtime != "edgellm":
        parser.error("8필드 이벤트 프롬프트 실험은 Edge-LLM에서만 지원합니다.")
    if args.runtime == "edgellm" and not args.checkpoint:
        parser.error("Edge-LLM에는 고정 리비전의 체크포인트가 필요합니다.")
    if args.runtime == "gguf" and not (args.model_file and args.projector and args.server.is_file()):
        parser.error("GGUF에는 모델·시각 인코더·CUDA 서버가 필요합니다.")
    manifest = args.manifest.resolve()
    entries = select_manifest_entries(json.loads(manifest.read_text(encoding="utf-8"))["images"], args.numbers)
    images = [(manifest.parent / e["file"]).resolve() for e in entries]
    if not images or any(not p.is_relative_to(manifest.parent) or not p.is_file() for p in images):
        parser.error("선정 목록의 이미지 경로를 확인하세요.")
    prompt, guide = output_settings(True, "keyed", path_assessment="visible_scene", omit_visibility=True)
    if args.event_prompt:
        prompt = args.event_prompt.read_text(encoding="utf-8")
        guide = event_output_guide()
    args.output_dir.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    os.environ.setdefault("HF_HOME", str(ROOT / "models/huggingface_speed14"))
    os.environ.setdefault("CUDA_CACHE_PATH", str(ROOT / ".cache/cuda_speed14"))
    document = {"model_id": args.model_id, "revision": args.revision, "runtime": args.runtime,
        "weight_format": args.weight_format, "prompt": prompt, "response_encoding": "keyed",
        "semantic_profile": "minimal", "omit_visibility": True, "forward_view": True,
        "path_assessment": "visible_scene", "image_edge": args.image_edge,
        "image_token_limit": args.image_tokens, "max_new_tokens": args.max_new_tokens,
        "temperature": 0, "seed": 1, "batch_size": 1, "reuse_context": False,
        "rag_enabled": False, "guided_decoding": list(guide) if args.runtime == "edgellm" else keyed_gbnf(),
        "latency_scope": "image read + full-scene resize/PNG/base64 + GPU request + semantic/internal events; no RAG, detector, IPC, load or result save",
        "first_request_included": True, "predictions": []}
    if args.runtime == "gguf":
        document["image_min_tokens"] = args.image_min_tokens
    if args.event_prompt:
        document.update(response_encoding="json", semantic_profile="path_event_experimental",
            prompt_file=str(args.event_prompt.resolve()),
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            acs_connected=False, motion_commands_executed=False,
            latency_scope="image read + full-scene resize/PNG/base64 + GPU request + event JSON validation; no RAG, detector, IPC, load, result save or motion command")
    model, process, server_log = None, None, None
    try:
        started = time.perf_counter()
        if args.runtime == "edgellm":
            from experimental.server import LLM, SamplingParams
            model = LLM(model=str(args.checkpoint.resolve()), cache_dir=str(args.engine_cache.resolve()),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=args.image_tokens, max_image_tokens_per_image=args.image_tokens)
            document["bundle_dir"] = str(model.bundle_dir)
        else:
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", args.port))
            command = [str(args.server), "-m", str(args.model_file), "--mmproj", str(args.projector),
                "--host", "127.0.0.1", "--port", str(args.port), "--gpu-layers", "all", "--fit", "off",
                "--ctx-size", "4096", "--parallel", "1", "--threads", "4", "--flash-attn", args.flash_attention,
                "--image-min-tokens", str(args.image_min_tokens), "--image-max-tokens", str(args.image_tokens),
                "--jinja", "--reasoning-format", "none", "--no-warmup", "--log-verbosity", "4"]
            document.update(server_command=command, cublas_compute_type="f32", flash_attention_requested=args.flash_attention,
                runtime_commit=subprocess.check_output(["git", "-C", str(args.server.resolve().parents[2]), "rev-parse", "HEAD"], text=True).strip())
            server_log = (args.output_dir / "server.log").open("w", encoding="utf-8")
            process = subprocess.Popen(command, stdout=server_log, stderr=subprocess.STDOUT,
                env=dict(os.environ, GGML_CUDA_CUBLAS_COMPUTE_TYPE="f32"))
            deadline = time.perf_counter() + 180
            while time.perf_counter() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"CUDA 서버 종료: {process.returncode}; server.log 확인")
                try:
                    if request_json(f"http://127.0.0.1:{args.port}/health", timeout=2).get("status") == "ok":
                        break
                except (RuntimeError, URLError, TimeoutError):
                    time.sleep(.5)
            else:
                raise TimeoutError("CUDA 서버 준비 제한 시간 초과")
        document["load_seconds"] = time.perf_counter() - started
        for entry, image in zip(entries, images):
            result = {"image": str(image), "image_number": entry["number"], "success": False,
                "response": "", "response_encoding": "keyed", "first_request": not document["predictions"]}
            started = time.perf_counter()
            try:
                uri, preprocessing = image_input(image, args.image_edge)
                result["image_preprocessing"] = preprocessing
                messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                    {"type": "text", "text": prompt}]}]
                if args.runtime == "edgellm":
                    reply = model.chat(messages, SamplingParams(max_tokens=args.max_new_tokens,
                        temperature=0, top_k=-1, seed=1, reuse_context=False, guided_decoding=guide))
                    result.update(response=reply.text, generated_tokens=len(reply.token_ids),
                        prompt_tokens=reply.prompt_tokens, finish_reason=reply.finish_reason,
                        generated_token_ids=list(reply.token_ids))
                else:
                    reply = request_json(f"http://127.0.0.1:{args.port}/v1/chat/completions", {
                        "messages": messages, "temperature": 0, "seed": 1, "max_tokens": args.max_new_tokens,
                        "stream": False, "cache_prompt": False, "reasoning_format": "none",
                        "chat_template_kwargs": {"enable_thinking": False}, "grammar": keyed_gbnf()})
                    choice = reply["choices"][0]
                    result.update(response=choice["message"].get("content") or "",
                        generated_tokens=reply.get("usage", {}).get("completion_tokens"),
                        prompt_tokens=reply.get("usage", {}).get("prompt_tokens"),
                        finish_reason=choice.get("finish_reason"), server_response=reply)
                result.update(success=True, latency_ms=(time.perf_counter() - started) * 1000)
                if args.event_prompt:
                    # 새 공간 관계를 기존 존재 상태로 변환하거나 모델의 이벤트를 보정하지 않는다.
                    result.update(response_encoding="json", inference_success=True, format_success=False,
                                  consistency_success=False, pipeline_success=False,
                                  image_sha256=preprocessing["source_sha256"])
                    parsed, errors = validate_event_output(result["response"])
                    complete = result["finish_reason"] == "stop"
                    result.update(structured_result=parsed, format_success=complete,
                        consistency_success=not errors, consistency_errors=errors,
                        pipeline_success=complete and not errors)
                else:
                    attach_semantic_result(result, True, profile="minimal", omit_visibility=True)
            except (OSError, ValueError, RuntimeError, TimeoutError, URLError) as error:
                result.update(success=False, pipeline_success=False, error_type=type(error).__name__, error=str(error))
                LOGGER.exception("이미지 추론 실패: %s", image)
            result["latency_seconds"] = time.perf_counter() - started
            document["predictions"].append(result)
            LOGGER.info("%d번 %.3f초 %s", entry["number"], result["latency_seconds"], result["response"])
    except (OSError, ValueError, RuntimeError, TimeoutError, URLError) as error:
        document["setup_error"] = {"type": type(error).__name__, "message": str(error)}
        LOGGER.exception("모델 준비 실패")
    finally:
        if model is not None:
            model.close()
        stop_server(process)
        if server_log is not None:
            server_log.close()
            lines = (args.output_dir / "server.log").read_text(encoding="utf-8", errors="replace").splitlines()
            document["gpu_log_evidence"] = [s for s in lines if "CUDA" in s or "offloaded" in s]
            document["cpu_attention_fallback"] = any("falling back to CPU" in s for s in lines)
        (args.output_dir / "predictions.json").write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
        fields = ["image_number", "image", "response", "success", "pipeline_success", "latency_seconds",
            "generated_tokens", "prompt_tokens", "finish_reason", "error_type", "error"]
        if args.event_prompt:
            fields += ["format_success", "consistency_success", "consistency_errors"]
        with (args.output_dir / "benchmark.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(document["predictions"])
    return 0 if document["predictions"] and all(r.get("pipeline_success") for r in document["predictions"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
