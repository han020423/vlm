"""기존 상태 판정과 독립적으로 이동 공간의 객체와 점유 정도를 질의한다."""

import hashlib
from itertools import combinations
import time


OBJECT_PROMPT = """Identify objects occupying the visible forward travel area
in this warehouse image.

The area is the apparent floor passage extending from the
foreground into the scene, including portions occupied or
obscured by objects. It is not the entire image.
Do not restrict it to only the remaining empty floor.
Objects beside the passage do not count unless they extend into it.

Select all visibly supported categories:
person: an identifiable person.
equipment: a forklift, pallet jack, transport cart, AMR,
or transport vehicle.
cargo: boxes, pallets, loads, or loose materials.
fixed: racks, fixed machines, workbenches, walls, or closed doors.
other: an identifiable occupying object outside these categories.

Return ONLY selected labels separated by commas, in this order:
person,equipment,cargo,fixed,other

Return none if the area is assessable and no occupying object
is observed.
Return unknown if the area or object-area relationship cannot
be assessed reliably.
Do not combine none or unknown with other labels.

Use visible evidence only. Do not infer hidden objects,
motion, distance, physical clearance, or safety.
No explanation."""

OCCUPANCY_PROMPT = """Assess object occupancy of the visible forward travel area
in this warehouse image.

The area is the apparent floor passage extending from the
foreground into the scene, including portions occupied or
obscured by objects. It is not the entire image.
Do not restrict it to only the remaining empty floor.
Objects beside the passage do not count unless they extend into it.

Return ONLY one word:
none: the area is assessable and no occupying object is observed.
partial: objects occupy or obscure part of the area,
while a substantial part remains visibly open.
extensive: objects occupy or obscure most of the apparent
onward travel area.
unknown: the area or degree of occupancy cannot be assessed reliably.

Judge occupancy of the travel area, not object size in the
whole image. Blur, darkness, or an unclear camera view alone
does not establish extensive occupancy.

This is a visual occupancy assessment, not proof that the
robot can or cannot pass.
Do not infer hidden routes, motion, distance, physical clearance,
or safety. No explanation."""

CATEGORIES = ("person", "equipment", "cargo", "fixed", "other")
OBJECT_LABELS = tuple(
    ",".join(selected)
    for count in range(1, len(CATEGORIES) + 1)
    for selected in combinations(CATEGORIES, count)
) + ("none", "unknown")
QUERIES = (
    ("travel_area_objects", OBJECT_PROMPT, OBJECT_LABELS, 24),
    ("occupancy", OCCUPANCY_PROMPT, ("none", "partial", "extensive", "unknown"), 8),
)


def parse_answer(field, text):
    """판단 불가와 무관찰을 구분하고 허용된 원문만 해석한다."""
    definition = next((item for item in QUERIES if item[0] == field), None)
    if definition is None or text not in definition[2]:
        raise ValueError(f"허용되지 않은 이동 공간 응답: {field}={text!r}")
    if field == "travel_area_objects":
        # 빈 목록은 무관찰, null은 판단 불가이며 후처리에서 같은 값으로 바꾸지 않는다.
        return None if text == "unknown" else [] if text == "none" else text.split(",")
    return text


def consistency_flags(states, objects, occupancy):
    """모순 후보만 기록하며 기존 상태나 추가 판정을 바꾸지 않는다."""
    flags = []
    if objects == [] and occupancy in ("partial", "extensive"):
        flags.append("no_objects_but_occupied")
    if objects and occupancy == "none":
        flags.append("objects_but_no_occupancy")
    if objects and "person" in objects and states.get("people") == "not_observed":
        flags.append("person_in_area_but_not_in_scene")
    if objects and "equipment" in objects and states.get("equipment") == "not_observed":
        flags.append("equipment_in_area_but_not_in_scene")
    return flags


def infer_additions(model, sampling_params, uri):
    """같은 이미지에 독립된 두 질문을 보내고 실패해도 원문과 시간을 남긴다."""
    values, calls = {}, []
    for field, prompt, labels, max_tokens in QUERIES:
        started = time.perf_counter()
        call = {"field": field, "success": False,
                "image_uri_sha256": hashlib.sha256(uri.encode()).hexdigest()}
        try:
            reply = model.chat(
                [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": uri}},
                    {"type": "text", "text": prompt}]}],
                sampling_params(max_tokens=max_tokens, temperature=0, top_k=-1, seed=1,
                                reuse_context=False,
                                guided_decoding=("regex", "(" + "|".join(labels) + ")")),
            )
            call.update(response=reply.text, finish_reason=reply.finish_reason,
                        generated_tokens=len(reply.token_ids), prompt_tokens=reply.prompt_tokens)
            if reply.finish_reason != "stop":
                raise ValueError("이동 공간 응답이 정상 종료되지 않았습니다.")
            values[field] = parse_answer(field, reply.text)
            call["success"] = True
        except Exception as error:
            # 실험 중 추가 질의 실패는 원문과 함께 남기고 이미 얻은 기존 세 상태를 보존한다.
            call["error"] = f"{type(error).__name__}: {error}"
        call["inference_ms"] = (time.perf_counter() - started) * 1000
        calls.append(call)
    return values, calls
