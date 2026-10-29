"""경로가 차단으로 판정된 프레임에만 차단 원인을 묻고, 상태 조합으로 AMR 상황을 정한다.

모델은 정해진 단어 하나만 고른다. 상황 분류·이벤트·문장은 프로그램 규칙으로 만들어
모델 출력끼리 모순되지 않게 한다. 상황 정의는 내부 개발용이며 ACS 규격이 아니다.
"""
import hashlib
import time

BLOCKER_PROMPT = (
    "The floor path ahead in this warehouse image appears blocked.\n"
    "What is the nearest thing blocking the visible floor path?\n"
    "person: a person stands on the floor path.\n"
    "equipment: a forklift, pallet jack, cart, AMR or other transport vehicle is on the floor path.\n"
    "cargo: boxes, pallets, packed goods or other loose items are placed on the floor path.\n"
    "structure: a wall, closed door, shutter, rack, barrier or fixed machine closes the path.\n"
    "unclear: the blocking thing cannot be identified from the image.\n"
    "If several apply, choose the one closest to the camera.\n"
    "Return ONLY one word: person, equipment, cargo, structure or unclear."
)
BLOCKER_LABELS = ("person", "equipment", "cargo", "structure", "unclear")

# 상황마다 ACS 대응이 달라지도록 나눈 내부 분류. 대응 자체는 ACS가 결정한다.
SITUATIONS = ("CLEAR", "ATTENTION", "TEMP_BLOCKED", "STATIC_BLOCKED", "ROUTE_CLOSED", "UNCERTAIN")
BLOCKER_SITUATION = {"person": "TEMP_BLOCKED", "equipment": "TEMP_BLOCKED", "cargo": "STATIC_BLOCKED",
                     "structure": "ROUTE_CLOSED", "unclear": "UNCERTAIN"}


def infer_blocker(model, sampling_params, uri):
    """3항목과 같은 이미지·샘플링 조건으로 원인 하나를 고르게 한다. 보정값은 쓰지 않는다."""
    tick = time.perf_counter()
    reply = model.chat([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": BLOCKER_PROMPT}]}],
        sampling_params(max_tokens=8, temperature=0, top_k=-1, seed=1, reuse_context=False,
                        guided_decoding=("regex", "(" + "|".join(BLOCKER_LABELS) + ")")))
    call = {"field": "blocker", "response": reply.text, "finish_reason": reply.finish_reason,
            "generated_tokens": len(reply.token_ids), "prompt_tokens": reply.prompt_tokens,
            "image_uri_sha256": hashlib.sha256(uri.encode()).hexdigest(),
            "inference_ms": (time.perf_counter() - tick) * 1000}
    if reply.finish_reason != "stop" or reply.text not in BLOCKER_LABELS:
        raise ValueError("차단 원인 응답이 정상 종료되지 않았습니다: " + repr(call))
    return reply.text, call


def situation(states, blocker=None):
    """3상태와 차단 원인으로 상황 하나를 정한다. 판단할 수 없으면 정상으로 바꾸지 않는다."""
    if not states:
        return "UNCERTAIN"
    if states["path"] == "clear":
        if "unknown" in (states["people"], states["equipment"]):
            return "UNCERTAIN"
        return "ATTENTION" if "present" in (states["people"], states["equipment"]) else "CLEAR"
    if states["path"] == "blocked_suspected":
        return BLOCKER_SITUATION.get(blocker, "UNCERTAIN")
    return "UNCERTAIN"
