"""항목 간 지시 간섭을 확인하기 위한 단일 항목 분류 후보다."""

from src.path_queries import CANDIDATES, path_setting
from src.refined_state import REFINED_MODE, DETAIL_MODE, WORD_BIASES
from src.path_selected import PATH_ONLY_MODE, PATH_ONLY_PROMPT, PATH_ONLY_LABELS, PATH_ONLY_BIASES
from src.prompt512 import MODES as PROMPT512_MODES, settings as prompt512_settings
import hashlib
from functools import lru_cache
import json
from pathlib import Path

ENSEMBLE_MODE = "path_ensemble_v1"
BINARY_MODE = "path_binary_v1"
PATH_MODES = ("obstruction", "continuation", "simple", "legacy_word", ENSEMBLE_MODE, BINARY_MODE, REFINED_MODE, DETAIL_MODE) + tuple(CANDIDATES) + PROMPT512_MODES + (PATH_ONLY_MODE,)

QUERIES = (
    ("people", """Is a person visible anywhere in this warehouse image?
A recognizable partial person counts. Use only visible evidence.
Return ONLY one word: yes if a person is identifiable, no if no person is observed in assessable regions, unknown if image quality or ambiguous evidence prevents assessment.
Do not describe the image.""", {"yes": "present", "no": "not_observed", "unknown": "unknown"}),
    ("equipment", """Is transport equipment visible anywhere in this warehouse image?
Look for forklifts, pallet jacks, hand pallet trucks, wheeled transport carts, AMRs or transport vehicles. Recognizable partially occluded transport equipment counts.
Fixed machines, racks, boxes and pallets alone are not transport equipment.
Return ONLY one word: yes if transport equipment is identifiable, no if none is observed in assessable regions, unknown if a possible carrier cannot be identified reliably.
Use only visible evidence. Do not describe the image.""", {"yes": "present", "no": "not_observed", "unknown": "unknown"}),
    ("path", """Assess the visible onward floor passage in this warehouse image.
Return ONLY one state word:
clear: an open passage visibly continues ahead or beside objects.
blocked: identifiable people, equipment or cargo obstruct the onward passage and no open continuation is visible.
unavailable: blur, darkness or occlusion prevents assessment without an identifiable blocking object.
unknown: the passage or evidence is ambiguous.
An object beside an open passage does not block it. Empty foreground alone does not establish an open continuation. Do not assume a route through a distant wall or stored goods.
Judge visible obstruction only. Do not infer movement, physical clearance or safety.""",
     {"clear": "clear", "blocked": "blocked_suspected", "unavailable": "unavailable", "unknown": "unknown"}),
)

PATH_CONTINUATION = (
    "path", """Can you identify an open floor passage continuing forward through this warehouse scene?
Answer ONLY one word:
yes: an open passage visibly continues ahead, including a passage beside visible objects.
no: identifiable people, transport equipment or cargo obstruct the onward passage, and no open continuation can be identified.
unavailable: blur, darkness or occlusion prevents assessment without an identifiable blocking object.
unknown: no travel passage is identifiable or the evidence is ambiguous.
Inspect the continuation beyond the nearby floor. An isolated patch of empty foreground is insufficient. Objects standing beside an open passage do not close it. Do not assume the route must cross stored goods or a distant wall.
Assess visible passage only, not physical clearance, movement or safety.""",
    {"yes": "clear", "no": "blocked_suspected", "unavailable": "unavailable", "unknown": "unknown"})

PATH_SIMPLE = (
    "path", """Look at the floor and the space ahead. Is there a visible open passage continuing through the scene, including beside objects?
Answer only yes, no, unavailable, or unknown.
Answer no only when visible people, equipment or cargo obstruct the onward passage and no open continuation is visible.
Use unavailable if blur or darkness prevents assessment, and unknown if the passage is ambiguous.
Do not judge safety or physical clearance.""",
    {"yes": "clear", "no": "blocked_suspected", "unavailable": "unavailable", "unknown": "unknown"})

PATH_BINARY = (
    "path", """Look at the floor and the space ahead in this warehouse image.
Return ONLY clear or blocked.
clear: a connected open floor passage visibly continues from the foreground ahead or beside objects.
blocked: people, transport equipment, cargo, racks, workbenches or a wall interrupt or end the onward space, and no connected open passage is visible beside them.
A view ending at the face of stored goods, a rack, a workbench or a wall is blocked when no onward or side passage is visible.
People or equipment beside an open passage do not block it. A distant vehicle alone does not establish blockage if an open passage continues beside it.
An isolated patch of empty foreground is insufficient for clear. Inspect the visible floor connection.
Use visible evidence only. Do not infer hidden routes, movement, distance, physical clearance or safety. No explanation.""",
    {"clear": "clear", "blocked": "blocked_suspected"})


def query_settings(path_mode="obstruction"):
    """차단 질문과 열린 통로 질문의 표현 효과를 별도 조건으로 보존한다."""
    if path_mode == PATH_ONLY_MODE:
        return prompt512_settings("prompt512_equipment_v1", QUERIES, PATH_BINARY)[:2] + (("path", PATH_ONLY_PROMPT, PATH_ONLY_LABELS),)
    if path_mode in PROMPT512_MODES:
        return prompt512_settings(path_mode, QUERIES, PATH_BINARY)
    if path_mode in (BINARY_MODE, REFINED_MODE, DETAIL_MODE):
        return QUERIES[:2] + (PATH_BINARY,)
    if path_mode == ENSEMBLE_MODE:
        _, route_prompt, route_labels = path_setting("floor_connection")
        _, near_prompt, near_labels = path_setting("central_obstacle")
        return QUERIES[:2] + (("path_route", route_prompt, route_labels), ("path_near", near_prompt, near_labels))
    if path_mode in CANDIDATES:
        return QUERIES[:2] + (path_setting(path_mode),)
    if path_mode == "legacy_word":
        from scripts.test_edgellm import output_settings
        prompt, _ = output_settings(True, "path_word", path_assessment="visible_scene", omit_visibility=True)
        return QUERIES[:2] + (("path", prompt, {v: v for v in
            ("clear", "blocked_suspected", "unavailable", "unknown")}),)
    if path_mode not in ("obstruction", "continuation", "simple"):
        raise ValueError("지원하지 않는 경로 질문입니다.")
    return (QUERIES if path_mode == "obstruction" else
            QUERIES[:2] + ((PATH_CONTINUATION if path_mode == "continuation" else PATH_SIMPLE),))


def query_policy(path_mode):
    """표시·검산에서도 실제 적용한 출력 결합과 보정값을 확인할 수 있게 한다."""
    if path_mode == PATH_ONLY_MODE:
        return {"version": PATH_ONLY_MODE, "fusion": "direct_mapping", "word_biases": {"path": dict(PATH_ONLY_BIASES)} if PATH_ONLY_BIASES else {}}
    if path_mode in (REFINED_MODE, DETAIL_MODE):
        return {"version": path_mode, "fusion": "direct_mapping",
                "word_biases": {field: dict(bias) for field, bias in WORD_BIASES.items()}}
    return ({"version": ENSEMBLE_MODE, "fusion": "any_blocked_else_both_clear_else_unavailable_or_unknown",
             "word_biases": {"path_route": {"clear": 1.0}}, "short_circuit": "path_route_blocked"} if path_mode == ENSEMBLE_MODE else
            {"version": "single_path_query", "fusion": "direct_mapping", "word_biases": {}})


@lru_cache(maxsize=8)
def word_token_id(bundle_dir, word):
    """토큰 번호를 하드코딩하지 않고 사용 중인 엔진 토크나이저에서 한 번 읽는다."""
    document = json.loads((Path(bundle_dir)/"tokenizer.json").read_text(encoding="utf-8"))
    token_id = document["model"]["vocab"].get(word)
    if type(token_id) is not int:
        raise ValueError("보정 단어가 단일 토큰이 아닙니다: " + word)
    return token_id


def query_image_edges(path_mode, default_edge):
    """장비 상세 모드는 사람·경로 입력을 유지하고 장비의 전체 화면만 크게 만든다."""
    return {field: max(default_edge,640) if path_mode==DETAIL_MODE and field=='equipment' else default_edge
            for field,_,_ in query_settings(path_mode)}


def prepare_queries(model, path_mode):
    """토크나이저 읽기는 모델 준비 단계에서 끝내고 프레임별 재읽기를 피한다."""
    for biases in query_policy(path_mode)["word_biases"].values():
        for word in biases:
            word_token_id(str(model.bundle_dir), word)


def states_from_calls(calls, path_mode):
    """모델의 미판정과 실패를 열린 통로로 바꾸지 않고 각 원문을 해석한다."""
    queries = query_settings(path_mode)
    if (path_mode == ENSEMBLE_MODE and len(calls) == 3 and calls[2].get("response") == "blocked"):
        queries = queries[:3]
    if len(calls) != len(queries):
        raise ValueError("필요한 모델 응답 수가 다릅니다.")
    values = {}
    for call, (field, _, labels) in zip(calls, queries):
        if call["field"] != field or call["finish_reason"] != "stop" or call["response"] not in labels:
            raise ValueError("질의와 응답이 일치하지 않습니다.")
        values[field] = labels[call["response"]]
    if path_mode == ENSEMBLE_MODE:
        paths = (values["path_route"], values.get("path_near", "unknown"))
        if "blocked_suspected" in paths:
            path = "blocked_suspected"
        elif all(v == "clear" for v in paths):
            path = "clear"
        elif "unavailable" in paths:
            path = "unavailable"
        else:
            path = "unknown"
        return {"people": values["people"], "equipment": values["equipment"], "path": path}
    return values


def infer_queries(model, sampling_params, uri, path_mode="obstruction", prompt_context=None):
    """같은 프레임의 시각 임베딩을 재사용하고 실행한 모든 질의의 원문을 보존한다.

    prompt_context: {field: 문장}. 해당 질의 앞에 문장을 붙인다. None이면 기존 질의와 기록이 그대로다.
    """
    import time
    calls = []
    policy = query_policy(path_mode)
    for field, prompt, labels in query_settings(path_mode):
        tick = time.perf_counter()
        context = (prompt_context or {}).get(field)
        if context:
            prompt = context + "\n" + prompt
        call_uri = uri[field] if isinstance(uri,dict) else uri
        word_bias = policy["word_biases"].get(field, {})
        bias = {word_token_id(str(model.bundle_dir), word): value for word, value in word_bias.items()}
        options = {"logit_bias": bias} if bias else {}
        reply = model.chat([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": call_uri}}, {"type": "text", "text": prompt}]}],
            sampling_params(max_tokens=8, temperature=0, top_k=-1, seed=1, reuse_context=False,
                            guided_decoding=("regex", "("+"|".join(labels)+")"), **options))
        calls.append({"field": field, "response": reply.text, "finish_reason": reply.finish_reason,
                      "generated_tokens": len(reply.token_ids), "prompt_tokens": reply.prompt_tokens,
                      "word_bias": word_bias, "logit_bias": bias,
                      "image_uri_sha256": hashlib.sha256(call_uri.encode()).hexdigest(),
                      "inference_ms": (time.perf_counter()-tick)*1000})
        if context:
            calls[-1]["prompt_context_sha256"] = hashlib.sha256(context.encode()).hexdigest()
        if reply.finish_reason != "stop" or reply.text not in labels:
            raise ValueError("단일 항목 응답이 정상 종료되지 않았습니다: " + repr(calls))
        if path_mode == ENSEMBLE_MODE and field == "path_route" and labels[reply.text] == "blocked_suspected":
            break
    return states_from_calls(calls, path_mode), calls
