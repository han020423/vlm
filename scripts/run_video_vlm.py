"""Jetson 로컬 화면에서 영상을 재생하며 AWQ VLM으로 최신 프레임을 분석한다.

화면과 추론을 프로세스로 분리해 모델의 네이티브 호출이 재생을 멈추지 않게 한다.
대기 프레임을 누적하지 않고, 추론기가 요청할 때 화면의 최신 프레임만 전달한다.
"""

import argparse
import base64
from datetime import datetime
import hashlib
import io
import json
import multiprocessing as mp
from multiprocessing import shared_memory
import os
from pathlib import Path
import queue
import signal
import sys
import time
import textwrap
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.semantic import parse_keyed_response
from src.fast_state import encode_frame, encode_query_frames, prompt_settings
from src.fast_queries import PATH_MODES, infer_queries, query_settings, query_policy, prepare_queries, ENSEMBLE_MODE, BINARY_MODE, REFINED_MODE, DETAIL_MODE
from src.prompt512 import MODES as PROMPT512_MODES
from src.path_selected import PATH_ONLY_MODE

WINDOW = "Qwen3-VL-2B INT4 AWQ | live video | Q / Esc: quit"
SENTENCE_PROMPT = """Describe this warehouse image in one or two short English sentences, at most 40 words.
Mention identifiable people, transport equipment, and whether a connected open floor passage is visible.
Transport equipment includes forklifts, pallet jacks, carts and AMRs, not fixed machines or racks.
Use only visible evidence. If something is unclear, say so. Do not infer movement, distance, hidden objects or safe traversability.
Return only the description. No JSON, labels, bullet points or motion commands."""
STATE_KO = {"present": "있음", "not_observed": "관찰되지 않음", "unknown": "판단 불가",
            "clear": "열림", "blocked_suspected": "차단 의심", "unavailable": "평가 불가"}
APPEND_SUMMARY_TEMPLATE = (ROOT/"data/append_summary_prompt_20261020.txt").read_text(encoding="utf-8")
SUMMARY_MAX_TOKENS = 64


def video_prompt(mode, name):
    """과거 이벤트 실험의 파일과 출력 문법을 그대로 재사용한다."""
    if mode == "event_json":
        from evaluation.run_small_vlm_speed import event_output_guide
        return (ROOT/"data/path_event_prompt_20261015.txt").read_text(encoding="utf-8"), event_output_guide()
    if mode == "sentence":
        return SENTENCE_PROMPT, None
    if mode == "state_summary":
        pattern = r'\{"people":"(present|not_observed|unknown)","equipment":"(present|not_observed|unknown)"'
        pattern += r''',"path":"(clear|blocked_suspected|unknown)","summary":"[A-Za-z0-9 .,;:!?()/'-]*"\}'''
        return (ROOT/"data/state_summary_prompt_20261020.txt").read_text(encoding="utf-8"), ("regex", pattern)
    return prompt_settings(name)


def validate_state_summary(text):
    """형식·길이 검사는 내용의 정확성을 보장하지 않으므로 의미 검증과 구분한다."""
    pairs = json.loads(text, object_pairs_hook=list)
    if not isinstance(pairs, list) or any(not isinstance(p, tuple) or len(p) != 2 for p in pairs):
        raise ValueError("JSON 객체가 필요합니다.")
    if [key for key, _ in pairs] != ["people", "equipment", "path", "summary"]:
        raise ValueError("JSON 키 순서·중복·누락을 확인하세요.")
    value = dict(pairs)
    for key in ("people", "equipment"):
        if value[key] not in ("present", "not_observed", "unknown"):
            raise ValueError(f"{key} 상태값 오류")
    if value["path"] not in ("clear", "blocked_suspected", "unknown"):
        raise ValueError("path 상태값 오류")
    if not isinstance(value["summary"], str) or not 1 <= len(value["summary"].split()) <= 20:
        raise ValueError("summary는 1~20단어여야 합니다.")
    return value


def image_payload(frame, max_edge, method="pil_lanczos"):
    """기존 속도 실험과 같은 전체 장면 LANCZOS 축소·RGB PNG 입력을 만든다."""
    if method != "pil_lanczos":
        return encode_frame(frame, max_edge, method)
    from PIL import Image
    image = Image.fromarray(frame[:, :, ::-1]).convert("RGB")
    original_size = image.size
    image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG")
        raw = buffer.getvalue()
    return "data:image/png;base64," + base64.b64encode(raw).decode(), {
        "decoded_size": list(original_size), "sent_size": list(image.size),
        "sent_sha256": hashlib.sha256(raw).hexdigest()}


def generate_appended_summary(model, sampling_params, uri, states):
    """기존 상태는 읽기만 하고 동일 입력 이미지의 설명 원문과 별도 지연을 반환한다."""
    started = time.perf_counter()
    prompt = APPEND_SUMMARY_TEMPLATE.replace("FIXED_STATES", json.dumps(states, separators=(",", ":")))
    result = {"summary_success": False, "summary_prompt": prompt,
              "summary_semantic_review_required": True,
              "summary_image_uri_sha256": hashlib.sha256(uri.encode()).hexdigest()}
    try:
        if model is None:
            text, reason, tokens = "Mock summary only.", "stop", None
        else:
            reply = model.chat([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": uri}},
                {"type": "text", "text": prompt}]}],
                sampling_params(max_tokens=SUMMARY_MAX_TOKENS, temperature=0,
                                top_k=-1, seed=1, reuse_context=False, guided_decoding=None))
            text, reason, tokens = reply.text, reply.finish_reason, len(reply.token_ids)
        result.update(summary_response=text, summary_finish_reason=reason, summary_generated_tokens=tokens)
        if reason != "stop":
            raise ValueError("summary 생성 미완료: " + str(reason))
        if not 1 <= len(text.split()) <= 20 or not text.isascii() or "\n" in text.strip():
            raise ValueError("summary의 영어 한 줄·1~20단어 조건 미준수")
        result.update(summary=text.strip(), summary_success=True)
    except Exception as error:
        # 설명 실패가 앞서 완료한 상태 판정을 지우거나 대체하지 않게 분리한다.
        result["summary_error"] = f"{type(error).__name__}: {error}"
    result["summary_inference_ms"] = (time.perf_counter()-started)*1000
    return result


def infer_worker(options, requests, replies, needs_frame, stop):
    """추론기만 GPU 모델을 소유하고 오류도 화면 프로세스에 전달한다."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    model = None
    shared = None
    # SDK의 엔진 로딩 로그가 실시간 상태 출력과 섞이지 않도록 별도 파일에 보존한다.
    with open(options["model_log"], "a", buffering=1, encoding="utf-8") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            prompt, guide = video_prompt(options.get("state_mode", "joint"), options.get("prompt_name", "original"))
            if options.get("shared_frame_name"):
                import numpy as np
                shared = shared_memory.SharedMemory(name=options["shared_frame_name"])
                shared_frame = np.ndarray(options["shared_frame_shape"], dtype=np.uint8, buffer=shared.buf)
            loaded = time.perf_counter()
            if options["backend"] == "edgellm":
                from experimental.server import LLM, SamplingParams
                model = LLM(model=options["checkpoint"], cache_dir=options["engine_cache"],
                    engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                    max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
                if options.get("state_mode", "joint") == "separate":
                    prepare_queries(model, options["path_mode"])
            replies.put({"kind": "ready", "load_seconds": time.perf_counter() - loaded,
                         "bundle_dir": str(model.bundle_dir) if model else None})
            while not stop.is_set():
                needs_frame.set()
                # 요청을 기다리는 동안 이벤트를 다시 세우면 같은 공유 버퍼가 덮일 수 있다.
                packet = None
                while not stop.is_set():
                    try:
                        packet = requests.get(timeout=.2)
                        break
                    except queue.Empty:
                        continue
                if packet is None or stop.is_set():
                    break
                started = time.perf_counter()
                result = {"kind": "result", "frame_index": packet["frame_index"],
                    "video_seconds": packet["video_seconds"], "loop_index": packet["loop_index"],
                    "captured_monotonic": packet["captured_monotonic"], "success": False,
                    "backend": options["backend"], "path_mode": options.get("path_mode"),
                    "output_mode": options.get("state_mode", "joint")}
                try:
                    frame = shared_frame if shared is not None else packet["frame"]
                    if options.get('state_mode')=='separate':
                        uri, preprocessing = encode_query_frames(frame, options['image_edge'], options.get('preprocess','pil_lanczos'), options['path_mode'])
                    else:
                        uri, preprocessing = image_payload(frame, options["image_edge"], options.get("preprocess", "pil_lanczos"))
                    prepared = time.perf_counter()
                    if model:
                        if options.get("state_mode", "joint") == "separate":
                            states, calls = infer_queries(model, SamplingParams, uri, options["path_mode"])
                            # 결합한 상태 문자열과 모델의 실제 응답들을 구분해 남긴다.
                            response = ";".join(k+"="+states[f] for k, f in
                                                (("p", "people"), ("e", "equipment"), ("r", "path")))
                            result.update(response=response, response_origin="joined_three_model_calls" if len(calls) == 3 else "joined_four_model_calls",
                                raw_calls=calls, finish_reason="stop",
                                generated_tokens=sum(c["generated_tokens"] for c in calls),
                                prompt_tokens=sum(c["prompt_tokens"] for c in calls))
                        else:
                            messages = [{"role": "user", "content": [
                                {"type": "image_url", "image_url": {"url": uri}},
                                {"type": "text", "text": prompt}]}]
                            reply = model.chat(messages, SamplingParams(max_tokens=128, temperature=0,
                                top_k=-1, seed=1, reuse_context=False, guided_decoding=guide))
                            result.update(response=reply.text, response_origin="single_model_call",
                                finish_reason=reply.finish_reason,
                                generated_tokens=len(reply.token_ids), prompt_tokens=reply.prompt_tokens)
                    else:
                        time.sleep(options["mock_delay"])
                        result.update(response="Mock description, not a model prediction." if options.get("state_mode") == "sentence"
                                      else "p=unknown;e=unknown;r=unknown", finish_reason="stop")
                        if options.get("state_mode") == "event_json":
                            result["response"] = json.dumps(dict(people="unknown", equipment="unknown", cargo="unknown",
                                path="unknown", event="unknown", hazard=None, action="review", summary="Mock output only."), separators=(",", ":"))
                        if options.get("state_mode") == "state_summary":
                            result["response"] = json.dumps(dict(people="unknown", equipment="unknown",
                                path="unknown", summary="Mock output only."), separators=(",", ":"))
                    inferred = time.perf_counter()
                    result.update(preprocessing=preprocessing, preprocess_ms=(prepared-started)*1000,
                                  inference_ms=(inferred-prepared)*1000)
                    if result["finish_reason"] != "stop":
                        raise ValueError("완료되지 않은 모델 응답: " + str(result["finish_reason"]))
                    if options.get("state_mode") == "event_json":
                        from evaluation.run_small_vlm_speed import validate_event_output
                        result.update(inference_success=True, format_success=False, consistency_success=False)
                        value, errors = validate_event_output(result["response"])
                        result.update(event_result=value, format_success=True, consistency_success=not errors,
                                      consistency_errors=errors)
                    elif options.get("state_mode") == "state_summary":
                        result.update(inference_success=True, format_success=False, semantic_review_required=True)
                        value = validate_state_summary(result["response"])
                        result.update(summary_result=value, format_success=True,
                                      states={key: value[key] for key in ("people", "equipment", "path")})
                    elif options.get("state_mode") == "sentence":
                        # 자유 문장을 상태값으로 추측 변환하지 않고 모델 원문을 보존한다.
                        if not result["response"].strip():
                            raise ValueError("빈 문장 응답")
                        result["description"] = result["response"]
                    else:
                        result["states"] = parse_keyed_response(result["response"], True, omit_visibility=True)
                    result.update(success=result.get("consistency_success", True), preprocessing=preprocessing,
                        preprocess_ms=(prepared-started)*1000, inference_ms=(inferred-prepared)*1000,
                        postprocess_ms=(time.perf_counter()-inferred)*1000)
                    if options.get("append_summary"):
                        result.update(append_summary=True, state_success=True,
                                      state_inference_ms=result["inference_ms"],
                                      state_pipeline_ms=(time.perf_counter()-started)*1000)
                        result.update(generate_appended_summary(model, SamplingParams if model else None,
                                                               uri, dict(result["states"])))
                        result["inference_ms"] = result["state_inference_ms"] + result["summary_inference_ms"]
                        result["success"] = result["summary_success"]
                except Exception as error:
                    traceback.print_exc()
                    result.update(error=f"{type(error).__name__}: {error}")
                result.update(pipeline_ms=(time.perf_counter()-started)*1000,
                    completed_monotonic=time.perf_counter())
                replies.put(result)
        except Exception as error:
            traceback.print_exc()
            replies.put({"kind": "fatal", "error": f"{type(error).__name__}: {error}"})
        finally:
            if model is not None:
                model.close()
            if shared is not None:
                shared.close()


def open_video(path, decoder):
    """원본 4K 프레임을 유지하고 명시한 경우에만 Jetson 하드웨어 디코더를 쓴다."""
    import cv2
    if decoder == "gstreamer":
        # 앱에 도착하기 전의 프레임 버림을 끄고 재생 시각은 앱에서 직접 관리한다.
        escaped = str(path).replace("\\", "\\\\").replace('"', '\\"')
        pipeline = (f'filesrc location="{escaped}" ! qtdemux ! h264parse ! nvv4l2decoder ! '
            'nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! '
            'appsink sync=false max-buffers=1 drop=false')
        capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    else:
        capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"영상 열기 실패 ({decoder}): {path}")
    return capture


def write_result(item, stream, latest, wall_started, count):
    """분석한 프레임의 시각과 결과 도착 지연을 함께 출력해 현재 화면과 구분한다."""
    item = dict(item)
    item["received_monotonic"] = time.perf_counter()
    item["frame_to_output_ms"] = (item["received_monotonic"]-item["captured_monotonic"])*1000
    item["run_seconds"] = item["received_monotonic"]-wall_started
    item["display_video_seconds"] = latest["video_seconds"] if latest else None
    stream.write(json.dumps(item, ensure_ascii=False)+"\n")
    stream.flush()
    label = "[MOCK / 실제 추론 아님] " if item["backend"] == "mock" else ""
    prefix = f"{label}[{count:04d}] 영상 {item['video_seconds']:.2f}s (프레임 {item['frame_index']}, 회차 {item['loop_index']+1})"
    if item.get("append_summary") and item.get("state_success"):
        status = "형식 통과 / 의미 검토 필요" if item["summary_success"] else "설명 실패 / 기존 상태 보존"
        print(f"{prefix} | 기존 상태 + 별도 summary ({status})\n"
              + json.dumps(dict(states=item["states"], summary=item.get("summary_response")), ensure_ascii=False, indent=2)
              + f"\n상태 추론 {item['state_inference_ms']:.0f}ms | summary {item['summary_inference_ms']:.0f}ms | "
                f"프레임→출력 {item['frame_to_output_ms']:.0f}ms", flush=True)
    elif item.get("summary_result") is not None:
        print(f"{prefix} | 상태 + summary (형식 통과 / 의미 검토 필요)\n"
              + json.dumps(item["summary_result"], ensure_ascii=False, indent=2)
              + f"\n추론 {item['inference_ms']:.0f}ms | 프레임→출력 {item['frame_to_output_ms']:.0f}ms", flush=True)
    elif item.get("event_result") is not None:
        status = "규칙 일치" if item["consistency_success"] else "규칙 불일치 / 원문 보존"
        print(f"{prefix} | 이벤트 JSON ({status})\n"
              + json.dumps(item["event_result"], ensure_ascii=False, indent=2)
              + f"\n추론 {item['inference_ms']:.0f}ms | 프레임→출력 {item['frame_to_output_ms']:.0f}ms", flush=True)
    elif item["success"] and item.get("output_mode") == "sentence":
        print(f"{prefix} | 문장 설명\n"
              + textwrap.fill(item["description"], width=100, initial_indent="    ", subsequent_indent="    ")
              + f"\n    추론 {item['inference_ms']:.0f}ms | 전처리+추론+후처리 {item['pipeline_ms']:.0f}ms | "
                f"프레임→출력 {item['frame_to_output_ms']:.0f}ms", flush=True)
    elif item["success"]:
        states = item["states"]
        path_label = ({"clear": "정상", "blocked_suspected": "차단"}.get(states['path'], STATE_KO[states['path']])
                      if item.get("path_mode") in (BINARY_MODE, REFINED_MODE, DETAIL_MODE, PATH_ONLY_MODE) + PROMPT512_MODES else STATE_KO[states['path']])
        print(f"{prefix} | 사람: {STATE_KO[states['people']]} | 운반장비: {STATE_KO[states['equipment']]} | "
            f"경로: {path_label}\n"
            f"       {item['response']} | 추론 {item['inference_ms']:.0f}ms | "
            f"전처리+추론+후처리 {item['pipeline_ms']:.0f}ms | 프레임→출력 {item['frame_to_output_ms']:.0f}ms", flush=True)
    else:
        print(f"{prefix} | 실패: {item.get('error')} (이전 결과를 새 판단으로 사용하지 않음)", flush=True)
    return item


def draw_frame(frame, packet, result, display_width, mock):
    """재생 시각과 분석 시각을 화면에도 남겨 추론 결과의 시차를 보여준다."""
    import cv2
    width = min(frame.shape[1], display_width)
    image = cv2.resize(frame, (width, max(1, round(frame.shape[0]*width/frame.shape[1]))))
    lines = [f"{'MOCK - NO MODEL | ' if mock else ''}VIDEO {packet['video_seconds']:.2f}s | frame {packet['frame_index']} | Q/Esc: quit"]
    if result and (result["success"] or result.get("event_result") is not None or result.get("state_success")):
        same_loop = result["loop_index"] == packet["loop_index"]
        age = max(0, packet["video_seconds"]-result["video_seconds"]) if same_loop else None
        lag = f"{age:.2f}s" if age is not None else "previous loop"
        lines.append(f"VLM @ {result['video_seconds']:.2f}s | age {lag} | infer {result['inference_ms']:.0f}ms")
        if result.get("append_summary"):
            lines.append("BASE STATES PRESERVED | SUMMARY MEANING NOT VERIFIED")
            lines.append(result["response"])
            lines.append(f"state {result['state_inference_ms']:.0f}ms | summary {result['summary_inference_ms']:.0f}ms")
            if not result["summary_success"]:
                lines.append("SUMMARY FAILED FORMAT / LENGTH - RAW OUTPUT BELOW")
            lines.extend(textwrap.wrap("summary: "+result.get("summary_response", result.get("summary_error", "")),
                                       width=max(40, width//11)))
        elif result.get("summary_result") is not None:
            lines.append("STATE + SUMMARY | FORMAT OK - MEANING NOT VERIFIED")
            for key, value in result["summary_result"].items():
                lines.extend(textwrap.wrap(f"{key}: {value}", width=max(40, width//11)))
        elif result.get("event_result") is not None:
            lines.append("EVENT JSON | " + ("RULES OK" if result["consistency_success"] else "RULE MISMATCH - RAW OUTPUT"))
            lines.extend(json.dumps(result["event_result"], ensure_ascii=True, indent=2).splitlines())
        elif result.get("output_mode") == "sentence":
            # 영어 문장을 창 너비에 맞춰 줄바꿈하며 저장 원문은 변경하지 않는다.
            words, line = result["response"].split(), ""
            for word in words:
                candidate = (line + " " + word).strip()
                if line and cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, .6, 1)[0][0] > width-24:
                    lines.append(line)
                    line = word
                else:
                    line = candidate
            if line:
                lines.append(line)
        else:
            lines.append(result["response"])
    elif result:
        lines.append("INFERENCE FAILED - see terminal / model.log")
    else:
        lines.append("Waiting for first inference...")
    if result and (result.get("output_mode") in ("sentence", "event_json", "state_summary") or result.get("append_summary")):
        # 긴 설명이 영상의 객체를 가리지 않도록 문장 모드만 위쪽 여백을 추가한다.
        image = cv2.copyMakeBorder(image, 31*len(lines)+16, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20,20,20))
    else:
        cv2.rectangle(image, (0, 0), (width, 112), (20, 20, 20), -1)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, 28+index*31), cv2.FONT_HERSHEY_SIMPLEX, .6, (220, 240, 220), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, image)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=ROOT/"data/videos/S_I_051_Video.mp4")
    parser.add_argument("--checkpoint", type=Path, default=ROOT/"models/qwen3vl2b_int4_awq_128")
    parser.add_argument("--engine-cache", type=Path, default=ROOT/"models/edgellm")
    parser.add_argument("--image-edge", type=int, default=512)
    parser.add_argument("--prompt-name", choices=("original", "fast_v2", "fast_compact", "fast_mapped", "fast_ko", "equipment_v1"), default="original")
    parser.add_argument("--preprocess", choices=("pil_lanczos", "opencv_area"), default="pil_lanczos")
    parser.add_argument("--transport", choices=("queue", "shared_memory"), default="queue",
                        help="shared_memory는 4K 프레임의 프로세스 간 직렬화 복사를 줄입니다.")
    parser.add_argument("--state-mode", choices=("joint", "separate", "sentence", "event_json", "state_summary"), default="joint",
                        help="separate는 항목별 상태, sentence는 영어 장면 설명을 생성합니다.")
    parser.add_argument("--path-mode", choices=PATH_MODES, default="obstruction")
    parser.add_argument("--append-summary", action="store_true",
                        help="path512_v2 상태 판정은 유지하고 같은 이미지로 설명만 추가 생성합니다.")
    parser.add_argument("--display-width", type=int, default=1280)
    parser.add_argument("--start-seconds", type=float, default=0)
    parser.add_argument("--duration", type=float, default=0, help="0이면 영상 종료 또는 사용자 종료까지 실행")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--headless", action="store_true", help="영상 창 없이 검증용 실행")
    parser.add_argument("--decoder", choices=("opencv", "gstreamer"), default="opencv")
    parser.add_argument("--backend", choices=("edgellm", "mock"), default="edgellm")
    parser.add_argument("--mock-delay", type=float, default=.7, help="mock에서만 사용하는 가짜 추론 대기시간")
    parser.add_argument("--load-timeout", type=float, default=600)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.append_summary and (args.state_mode != "separate" or args.path_mode != "path512_v2"
                               or args.preprocess != "opencv_area" or args.image_edge != 512):
        parser.error("--append-summary는 기존 run_video_fast.sh의 path512_v2·AREA·512px 설정에서 사용하세요.")
    if min(args.image_edge, args.display_width) < 1 or min(args.start_seconds, args.duration, args.mock_delay) < 0 or args.load_timeout <= 0:
        parser.error("입력 크기·시간 범위를 확인하세요.")
    if args.loop and args.decoder == "gstreamer":
        parser.error("GStreamer 실행은 재시작 위치 이동을 보장하지 않으므로 --loop 없이 사용하세요.")
    if not args.video.is_file():
        parser.error(f"영상이 없습니다: {args.video}")
    if args.backend == "edgellm" and not args.checkpoint.is_dir():
        parser.error("AWQ 체크포인트가 없습니다.")
    if args.backend == "edgellm":
        config = json.loads((args.checkpoint/"config.json").read_text(encoding="utf-8"))
        record = json.loads((args.checkpoint/"quantization_record.json").read_text(encoding="utf-8"))
        if config.get("model_type") != "qwen3_vl" or not config.get("quantization_config") or record.get("model_id") != "Qwen/Qwen3-VL-2B-Instruct":
            parser.error("Qwen3-VL-2B AWQ 체크포인트인지 확인하세요.")
    if not args.headless and sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        parser.error("Jetson 데스크톱 터미널에서 실행하세요. SSH 검증에는 --headless를 지정하세요.")
    import cv2
    output = args.output_dir or ROOT/"results/video_live"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    options = dict(vars(args), checkpoint=str(args.checkpoint.resolve()), engine_cache=str(args.engine_cache.resolve()),
                   model_log=str(output/"model.log"))
    prompt, guide = video_prompt(args.state_mode, args.prompt_name)
    metadata = {"video": str(args.video.resolve()), "backend": args.backend, "checkpoint": options["checkpoint"],
        "engine_cache": options["engine_cache"], "precision": "INT4_AWQ_W4A16_group128" if args.backend == "edgellm" else "MOCK",
        "image_edge": args.image_edge, "prompt": prompt if args.state_mode != "separate" else None,
        "guided_decoding": guide if args.state_mode != "separate" else None,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt_name": args.prompt_name, "preprocess": args.preprocess, "transport": args.transport,
        "state_mode": args.state_mode, "path_mode": args.path_mode,
        "queries": query_settings(args.path_mode) if args.state_mode == "separate" else None,
        "query_policy": query_policy(args.path_mode) if args.state_mode == "separate" else None,
        "model_calls_per_result": (None if args.path_mode == ENSEMBLE_MODE else len(query_settings(args.path_mode))) if args.state_mode == "separate" else 1,
        "model_calls_max": len(query_settings(args.path_mode)) if args.state_mode == "separate" else 1,
        "image_tokens": 768, "max_new_tokens": 8 if args.state_mode == "separate" else 128,
        "temperature": 0, "seed": 1, "reuse_context": False,
        "rag_enabled": False, "decoder_requested": args.decoder, "start_seconds": args.start_seconds,
        "headless": args.headless, "policy": "original-speed playback; request newest displayed frame; one inference in flight"}
    if args.append_summary:
        metadata.update(append_summary=True, summary_prompt_template=APPEND_SUMMARY_TEMPLATE,
                        summary_max_new_tokens=SUMMARY_MAX_TOKENS, summary_guided_decoding=None,
                        summary_policy="same image and fixed base states; states are never replaced by summary",
                        model_calls_per_result=4, model_calls_max=4)
    context = mp.get_context("spawn")
    requests, replies = context.Queue(1), context.Queue()
    needs_frame, stop = context.Event(), context.Event()
    worker = None
    shared = None
    capture = None
    worker_started = False
    received, failures, displayed, late_skipped, loop_index = 0, 0, 0, 0, 0
    latest, last_result = None, None
    wall_started = None
    playback_finished = None
    exit_code = 0
    try:
        capture = open_video(args.video.resolve(), args.decoder)
        fps = capture.get(cv2.CAP_PROP_FPS)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not (0 < fps <= 240):
            raise RuntimeError(f"영상 FPS를 확인할 수 없습니다: {fps}")
        start_index = round(args.start_seconds*fps)
        if total > 0 and start_index >= total:
            raise ValueError("시작 시각이 영상 길이를 넘습니다.")
        if start_index and not capture.set(cv2.CAP_PROP_POS_FRAMES, start_index):
            raise RuntimeError("디코더가 시작 위치 이동을 지원하지 않습니다.")
        metadata.update(source_fps=fps, source_frames=total, decoder_actual=capture.getBackendName(),
            decoded_width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), decoded_height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if args.transport == "shared_memory":
            import numpy as np
            shape = (metadata["decoded_height"], metadata["decoded_width"], 3)
            shared = shared_memory.SharedMemory(create=True, size=shape[0]*shape[1]*shape[2])
            shared_frame = np.ndarray(shape, dtype=np.uint8, buffer=shared.buf)
            options.update(shared_frame_name=shared.name, shared_frame_shape=shape)
        worker = context.Process(target=infer_worker, args=(options, requests, replies, needs_frame, stop))
        print(f"영상: {args.video}\n모델 준비 중... 상세 로그: {output/'model.log'}", flush=True)
        worker.start()
        worker_started = True
        deadline = time.perf_counter()+args.load_timeout
        while True:
            try:
                status = replies.get(timeout=.2)
                if status["kind"] == "fatal":
                    raise RuntimeError(status["error"])
                if status["kind"] == "ready":
                    metadata.update(status)
                    break
            except queue.Empty:
                if not worker.is_alive():
                    raise RuntimeError(f"추론 프로세스 종료 ({worker.exitcode}); model.log 확인")
                if time.perf_counter() > deadline:
                    raise TimeoutError("모델 로딩 제한 시간 초과; model.log 확인")
        (output/"session.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"준비 완료 ({metadata['load_seconds']:.1f}s). 영상 {fps:g}fps. Q / Esc / Ctrl+C로 종료.\n"
              f"결과: {output/'responses.jsonl'}", flush=True)
        if args.backend == "mock":
            print("MOCK 검증 모드: 모델 추론과 성능 측정 결과가 아닙니다.", flush=True)
        if not args.headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, args.display_width, round(args.display_width*9/16))
            cv2.moveWindow(WINDOW, 0, 0)
            metadata["display_ready"] = True
            (output/"session.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        wall_started = loop_started = time.perf_counter()
        next_index = start_index
        with (output/"responses.jsonl").open("w", encoding="utf-8") as stream:
            while True:
                now = time.perf_counter()
                if args.duration and now-wall_started >= args.duration:
                    break
                if not worker.is_alive():
                    raise RuntimeError(f"추론 프로세스 종료 ({worker.exitcode}); model.log 확인")
                while True:
                    try:
                        item = replies.get_nowait()
                    except queue.Empty:
                        break
                    if item["kind"] == "fatal":
                        raise RuntimeError(item["error"])
                    if item["kind"] == "result":
                        received += 1
                        failures += not item["success"]
                        last_result = write_result(item, stream, latest, wall_started, received)
                        progress = {"results": received, "failures": failures,
                            "displayed_frames": displayed, "last_frame_index": item["frame_index"],
                            "last_video_seconds": item["video_seconds"], "latest_video_seconds": latest["video_seconds"] if latest else None,
                            "headless": args.headless, "backend": args.backend}
                        (output/"live_status.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
                due_index = start_index+int((now-loop_started)*fps)
                if next_index <= due_index:
                    # 표시가 늦은 프레임만 건너뛰어 영상 속도가 추론 속도로 느려지지 않게 한다.
                    while next_index < due_index:
                        if not capture.grab():
                            break
                        next_index += 1
                        late_skipped += 1
                    ok, frame = capture.read()
                    if not ok:
                        if args.loop:
                            if not capture.set(cv2.CAP_PROP_POS_FRAMES, start_index):
                                raise RuntimeError("영상 반복 재생 위치 이동 실패")
                            loop_index += 1
                            loop_started = time.perf_counter()
                            next_index = start_index
                            latest = None
                            continue
                        break
                    latest = {"frame_index": next_index, "video_seconds": next_index/fps,
                              "loop_index": loop_index, "captured_monotonic": time.perf_counter(), "frame": frame}
                    next_index += 1
                    displayed += 1
                    if not args.headless:
                        preview = draw_frame(frame, latest, last_result, args.display_width, args.backend == "mock")
                        if last_result and not (output/"preview.jpg").exists():
                            cv2.imwrite(str(output/"preview.jpg"), preview)
                if latest is not None and needs_frame.is_set():
                    needs_frame.clear()
                    packet = dict(latest)
                    if shared is not None:
                        if latest["frame"].shape != shared_frame.shape:
                            raise ValueError("영상 프레임 크기가 공유 버퍼와 다릅니다.")
                        np.copyto(shared_frame, latest["frame"])
                        del packet["frame"]
                    else:
                        packet["frame"] = latest["frame"].copy()
                    try:
                        requests.put_nowait(packet)
                    except queue.Full:
                        # 한 건만 처리하는 정책에서 큐가 차면 버퍼 소유권을 보장할 수 없다.
                        raise RuntimeError("한 건 처리 정책을 벗어난 중복 프레임 요청")
                if not args.headless:
                    if cv2.waitKey(1) & 0xff in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                else:
                    time.sleep(.002)
            # 처리 중인 한 건은 회수해 종료 직전 응답도 로그에 남긴다.
            playback_finished = time.perf_counter()
            stop.set()
            finish_deadline = time.perf_counter()+10
            while worker.is_alive() and time.perf_counter() < finish_deadline:
                try:
                    item = replies.get(timeout=.1)
                    if item["kind"] == "result":
                        received += 1
                        failures += not item["success"]
                        last_result = write_result(item, stream, latest, wall_started, received)
                except queue.Empty:
                    pass
    except KeyboardInterrupt:
        print("\n종료 중...", flush=True)
    except Exception as error:
        exit_code = 1
        metadata["error"] = f"{type(error).__name__}: {error}"
        print(f"실행 실패: {metadata['error']}", file=sys.stderr, flush=True)
    finally:
        stop.set()
        if worker_started:
            worker.join(timeout=3)
            if worker.is_alive():
                metadata["worker_forced_stop"] = True
                worker.terminate()
                worker.join(timeout=3)
            metadata["worker_exit_code"] = worker.exitcode
            if worker.exitcode not in (0, None) and not metadata.get("worker_forced_stop"):
                exit_code = 1
        if capture is not None:
            capture.release()
        if shared is not None:
            shared.close()
            shared.unlink()
        if not args.headless:
            cv2.destroyAllWindows()
        # 큰 프레임의 큐 전송을 기다리다 종료가 멈추는 경우를 방지한다.
        requests.cancel_join_thread()
        requests.close()
        replies.close()
        metadata.update(results=received, failures=failures, displayed_frames=displayed,
            late_skipped_frames=late_skipped,
            playback_wall_seconds=(playback_finished or time.perf_counter())-wall_started if wall_started else 0,
            shutdown_seconds=time.perf_counter()-playback_finished if playback_finished else None,
            final_video_seconds=latest["video_seconds"] if latest else None)
        (output/"session.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"종료: 표시 {displayed}프레임, 추론 결과 {received}건, 실패 {failures}건. 로그: {output}", flush=True)
    return exit_code or int(failures > 0 or received == 0)


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
