"""개발용 시멘틱 JSON을 검증하고 합의한 이벤트로 변환한다.

모델 추론·정답 주석·ACS 통신과 분리하며, 형식 검증이 내용 정확도를 보장하지 않는다.
"""

import json
import hashlib
import re
import time
from pathlib import Path


SCHEMA_VERSION = "semantic-dev-0.1"
STATUS_SCHEMA_VERSION = "semantic-status-dev-0.1"
MINIMAL_SCHEMA_VERSION = "semantic-minimal-dev-0.1"
MINIMAL_NO_VISIBILITY_SCHEMA_VERSION = "semantic-minimal-no-visibility-dev-0.1"
PATH_LOWER50_FOCUS_INSTRUCTION = (
    " Focus path assessment on the lower 50% of the image; use the upper half only "
    "as context for object identification and spatial continuity."
)
CATEGORIES = (
    "person", "pallet_jack", "forklift", "amr", "material_handling_equipment",
    "cart", "pallet", "box", "cargo", "rack", "container", "door", "sign",
    "industrial_equipment", "other", "unknown",
)
POSITIONS = (
    "left", "center", "right", "center_left", "center_right", "foreground",
    "background", "unknown",
)
RELATIONS = (
    "holding", "on", "in", "behind", "in_front_of", "left_of", "right_of",
    "overlapping",
)
EVENT_NAMES = {
    "person_presence": "사람 출현",
    "person_equipment_coexistence": "사람·운반장비 동시 존재",
    "visibility_degraded": "시야 저하",
    "path_blocked_suspected": "이동경로 차단 의심",
    "path_visibility_unavailable": "이동경로 확인 불가",
}
TRANSPORT_CATEGORIES = {
    "pallet_jack", "forklift", "amr", "material_handling_equipment", "cart",
}


class SemanticValidationError(ValueError):
    """원본 응답을 보존하면서 파싱·검증 오류 유형을 구분한다."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def build_semantic_prompt(forward_view=False):
    """모든 모델에 동일하게 적용할 영어 관찰 Prompt를 만든다.

    정답 파일과 이미지 번호를 참조하지 않는다. 경로 판단은 호출자가 명시한
    개발용 전방 시야 가정이 있을 때만 요청하며 실제 이동 가능 여부는 요구하지 않는다.
    """
    path_instruction = (
        "For this development test, treat the image as a forward driving view. "
        "Report blocked_suspected only when a visible person/object occupies the "
        "prospective forward space and an onward path cannot be identified. "
        "Report unavailable when that path cannot be assessed due to occlusion, "
        "blur or darkness; otherwise clear or unknown. This is not physical "
        "traversability or a motion command."
        if forward_view else
        "No driving view or path region is provided. Always set path.status to unknown."
    )
    return (
        "Analyze this warehouse image using only visible evidence. Return ONLY one "
        "JSON object, no commentary or markdown. Do not infer movement, intent, "
        "hidden objects, distance, safety or exact equipment identity when unclear. "
        "Use generic material_handling_equipment if the vehicle subtype is unclear. "
        "List at most 6 main objects with unique ids, and at most 4 visible relations.\n"
        "Categories: " + ", ".join(CATEGORIES) + ".\n"
        "Positions: " + ", ".join(POSITIONS) + ".\n"
        "Relations: " + ", ".join(RELATIONS) + ".\n"
        "people is present if a listed person is clearly visible, not_observed if "
        "none is seen in readable regions, or unknown if important regions cannot "
        "be assessed. visibility is limited only when blur/darkness/haze restricts "
        "main object identification; otherwise clear or unknown. Use short reasons "
        "and a summary of at most 20 words. " + path_instruction + "\n"
        'Required shape: {"objects":[{"id":"o1","category":"person",'
        '"position":"center"}],"relations":[],"people":"present",'
        '"visibility":{"status":"clear","reason":""},'
        '"path":{"status":"unknown","reason":""},"summary":"..."}. '
        "The shape example is NOT evidence of a person. Empty object/relation lists "
        "are allowed. Each relation has subject, relation and object, referencing "
        "listed ids. Path statuses: clear, blocked_suspected, unavailable, unknown."
    )


def add_semantic_arguments(parser):
    """기존 실행 파일에 필요한 선택 옵션만 추가한다."""
    parser.add_argument("--semantic", action="store_true",
                        help="내부 개발용 시멘틱 JSON 검증과 이벤트 변환을 사용합니다.")
    parser.add_argument("--forward-view", action="store_true",
                        help="개발 시험에서 전방 주행 시야로 가정합니다. 실제 카메라 검증이 아닙니다.")
    parser.add_argument("--semantic-profile", choices=("full", "status", "minimal"), default="full",
                        help="status는 장비 종류·근거 포함, minimal은 근거 없는 4개 고정 상태 비교용입니다.")


def semantic_schema_version(profile, omit_visibility=False):
    """출력 프로필별 버전을 한 곳에서 선택하여 결과 메타데이터를 일치시킨다."""
    if omit_visibility:
        if profile != "minimal":
            raise ValueError("시야 생략은 minimal 프로필에만 적용합니다.")
        return MINIMAL_NO_VISIBILITY_SCHEMA_VERSION
    return {"full": SCHEMA_VERSION, "status": STATUS_SCHEMA_VERSION,
            "minimal": MINIMAL_SCHEMA_VERSION}[profile]


def build_minimal_prompt(forward_view=False, omit_visibility=False, scene_path=False, prompt_variant="original"):
    """선택 실험에서 시야만 생략하며 나머지 정의·개발용 경로 가정은 유지한다."""
    path_instruction = (
        "For this development test only, treat the image as a forward driving view. "
        "path: blocked_suspected if a visible person/object occupies forward space "
        "and an onward path cannot be identified; unavailable if that space cannot "
        "be assessed due to occlusion, blur or darkness; otherwise clear or unknown. "
        "This is not physical traversability or a motion command."
        if forward_view else "No driving view or path region is provided: path must be unknown."
    )
    if scene_path:
        # 경로 ROI 미지정 자체를 미판정 근거로 삼지 않고 영상상 막힘만 평가한다.
        path_instruction = (
            "path: assess whether the visible onward travel space is blocked. "
            "blocked_suspected if identifiable people, equipment or cargo visibly obstruct "
            "the travel space and no open continuation can be identified; clear if an open "
            "onward route is visibly identifiable; unavailable if blur, darkness or occlusion "
            "prevents route assessment without enough evidence to identify a blocking object; "
            "unknown if no travel space is identifiable or evidence is insufficient. "
            "An object beside the route or its presence alone does not imply blockage. "
            "Assess visible obstruction only, not physical traversability, safety or a motion command."
        )
    if prompt_variant not in ("original", "equipment_path_v1", "path_only_v1", "path_lower50_v1"):
        raise ValueError("지원하지 않는 프롬프트 버전입니다.")
    equipment_instruction = (
        "equipment: present if transport equipment (pallet jack, forklift, AMR, "
        "cart or other transport vehicle) is visible; not_observed if none is seen "
        "in readable regions; unknown if its presence cannot be assessed. Fixed "
        "racks/machines, boxes and pallets alone are not transport equipment.\n"
    )
    if prompt_variant == "equipment_path_v1":
        if not scene_path:
            raise ValueError("장비·경로 수정 실험은 visible_scene 경로 평가에만 사용합니다.")
        # 부분 장비 누락과 적재물 오탐을 함께 줄이며, 특정 평가 이미지의 답은 넣지 않는다.
        equipment_instruction = (
            "equipment: inspect the whole image, including edges, background and partly "
            "occluded objects, for pallet jacks, forklifts, AMRs, carts or transport vehicles. "
            "present requires recognizable transport components: a fork or lifting mast, "
            "a jack handle with its base, a vehicle body, or wheels attached to a transport "
            "frame. An identifiable partial carrier counts even when loaded or distant. "
            "Boxes, pallets, storage containers, fixed racks/machines, a frame or wheels "
            "alone are insufficient. not_observed if no identifiable carrier is seen in "
            "assessable regions; unknown if a possible carrier cannot be distinguished "
            "reliably. Do not invent a carrier beneath cargo.\n"
        )
        path_instruction = (
            "path: judge visible obstruction independently of equipment/people presence "
            "and the visibility label. Look beyond empty foreground floor. clear if a "
            "visible open travel space continues ahead or beside an object. blocked_suspected "
            "if identifiable people, equipment or cargo visibly occlude the onward travel "
            "space and no open continuation is visible; a small isolated floor gap is not "
            "an open continuation. An object beside an open route does not block it. "
            "For an otherwise open floor area, a distant wall, storage face or closed door "
            "alone does not establish blockage; do not assume the route must cross it. "
            "unavailable if darkness, blur or occlusion prevents route assessment without "
            "enough evidence of a blocking object. unknown if no travel space can be "
            "identified or evidence is insufficient. Do not turn an unassessable region "
            "into clear. Assess visible obstruction only, not physical traversability, "
            "safety or a motion command."
        )
    if prompt_variant in ("path_only_v1", "path_lower50_v1"):
        if not scene_path:
            raise ValueError("경로 단독 수정은 visible_scene 평가에서만 사용합니다.")
        # 물체 존재만으로 차단하는 오탐과 빈 전경만으로 열림 처리하는 차단 누락을 구분한다.
        # 정답 번호·예시 답안을 넣지 않고 사람·장비 정의와 출력 형식은 유지한다.
        path_instruction = (
            "path: judge the visible onward travel space, not the presence of objects. "
            "clear if a visible open floor passage continues ahead or alongside people, "
            "equipment or cargo. blocked_suspected only if identifiable people, equipment "
            "or cargo close the onward passage and no open continuation is visible. "
            "An object beside an open passage is not a blockage. Do not assume the route "
            "must cross racks, stored goods or a wall behind an open floor area. "
            "A small isolated patch of empty foreground is not sufficient evidence of "
            "an open continuation. unavailable if blur, darkness or occlusion prevents "
            "assessment and an identifiable blocking object is not established; "
            "unknown if no travel space is identifiable or evidence is insufficient. "
            "Judge visible obstruction only, not physical traversability, safety or a motion command."
        )
        if prompt_variant == "path_lower50_v1":
            # 입력 이미지를 자르지 않고 직전 문구에 주목 영역 지시만 추가한다.
            path_instruction += PATH_LOWER50_FOCUS_INSTRUCTION
    return (
        "Observe this warehouse image. Return ONLY a JSON object with "
        + ("three string values, keys in order: people, equipment, path. No arrays, " if omit_visibility else
           "four string values, keys in order: people, equipment, visibility, path. No arrays, ") +
        "reason, explanation or extra keys. Use visible evidence only; do not guess "
        "hidden objects, movement, intent, distance or safety.\n"
        "people: present if a person is clearly visible; not_observed if none is "
        "seen in readable regions; unknown if important regions cannot be assessed.\n"
        + equipment_instruction
        + ("" if omit_visibility else
           "visibility: limited if blur, darkness or haze restricts main object "
           "identification; otherwise clear or unknown. ") + path_instruction
    )


def minimal_json_schema(forward_view=False, omit_visibility=False):
    """선택한 3/4개 열거형 문자열만 제한하며 시각 판단의 사실성은 보장하지 않는다."""
    properties = {
        "people": {"type": "string", "enum": ["present", "not_observed", "unknown"]},
        "equipment": {"type": "string", "enum": ["present", "not_observed", "unknown"]},
        "visibility": {"type": "string", "enum": ["clear", "limited", "unknown"]},
        "path": {"type": "string", "enum": ["clear", "blocked_suspected", "unavailable", "unknown"]
                 if forward_view else ["unknown"]},
    }
    if omit_visibility:
        properties.pop("visibility")
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


# 전송 표현만 줄인다. 내부 상태·이벤트의 의미와 unknown을 그대로 유지한다.
COMPACT_STATE_CODES = {
    "people": {"N": "not_observed", "P": "present", "U": "unknown"},
    "equipment": {"N": "not_observed", "P": "present", "U": "unknown"},
    "visibility": {"C": "clear", "L": "limited", "U": "unknown"},
    "path": {"C": "clear", "B": "blocked_suspected", "X": "unavailable", "U": "unknown"},
}


def build_compact_prompt(forward_view=False, short=False):
    """출력 인코딩 변경과 지시문 축약을 별도 조건으로 비교한다."""
    heading = (
        "Observe this warehouse image. Return ONLY four uppercase letters, in order: "
        "people, equipment, visibility, path. No JSON, spaces, reason or explanation. "
        "people/equipment: P=present, N=not_observed, U=unknown. "
        "visibility: C=clear, L=limited, U=unknown. "
        "path: C=clear, B=blocked_suspected, X=unavailable, U=unknown. "
        "Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.\n"
    )
    if not short:
        # 출력 지시만 교체하며 기존 네 상태의 판정 정의는 바꾸지 않는다.
        return heading + build_minimal_prompt(forward_view).split("\n", 1)[1]
    path = (
        "Development-only forward view: path B if a visible person/object occupies forward space "
        "and no onward path is identifiable; X if occlusion, blur or darkness prevents assessment; "
        "otherwise C or U. Not physical traversability or a motion command."
        if forward_view else "No driving view/path region: path U only."
    )
    return heading + (
        "people: P clearly visible; N none in readable regions; U important regions unassessable.\n"
        "equipment: P visible pallet jack, forklift, AMR, cart or transport vehicle; "
        "N none in readable regions; U presence unassessable. "
        "Fixed racks/machines, boxes and pallets alone are not transport equipment.\n"
        "visibility: L blur/darkness/haze restricts main object identification; otherwise C or U. " + path
    )


def parse_compact_response(response, forward_view=False):
    """정확한 4개 코드만 해독하며 여분 문장·잘못된 코드는 보수하지 않는다."""
    if not isinstance(response, str) or len(response.strip()) != 4:
        raise SemanticValidationError("SCHEMA_MISMATCH", "상태 코드는 네 글자 문자열이어야 합니다.")
    data = {}
    for (field, codes), code in zip(COMPACT_STATE_CODES.items(), response.strip()):
        if code not in codes:
            raise SemanticValidationError("SCHEMA_MISMATCH", "%s 상태 코드가 잘못되었습니다." % field)
        data[field] = codes[code]
    # 전방 영상이 아닌 경우 path=unknown 제한까지 기존 스키마로 재검증한다.
    return parse_minimal_response(json.dumps(data), forward_view)


def build_values_prompt(forward_view=False, scene_path=False, prompt_variant="original"):
    """축약 코드 대신 원래 상태 단어를 사용하고 키·괄호만 생략한다."""
    return (
        "Observe this warehouse image. Return ONLY four space-separated state values, "
        "in order: people, equipment, visibility, path. No keys, JSON, arrays, reason "
        "or explanation. Use visible evidence only; do not guess hidden objects, "
        "movement, intent, distance or safety.\n"
        + build_minimal_prompt(forward_view, scene_path=scene_path, prompt_variant=prompt_variant).split("\n", 1)[1]
    )


def parse_values_response(response, forward_view=False):
    """네 상태 단어를 검증해 기존 최소 관찰로 해독한다. 임의 문장 해석은 하지 않는다."""
    if not isinstance(response, str):
        raise SemanticValidationError("SCHEMA_MISMATCH", "상태 값은 문자열이어야 합니다.")
    values = response.strip().split(" ")
    if len(values) != 4:
        raise SemanticValidationError("SCHEMA_MISMATCH", "상태 단어 네 개가 한 칸씩 구분되어야 합니다.")
    return parse_minimal_response(json.dumps(dict(zip(COMPACT_STATE_CODES, values))), forward_view)


MINIMAL_FIELD_KEYS = {"p": "people", "e": "equipment", "v": "visibility", "r": "path"}


def build_keyed_prompt(forward_view=False, scene_path=False, prompt_variant="original", omit_visibility=False):
    """네 판정 정의는 유지하고 출력에만 짧은 필드명을 붙인다."""
    return (
        ("Observe this warehouse image. Return ONLY three key=value pairs separated by semicolons, "
         "in order: p=people; e=equipment; r=path. Use the original state words " if omit_visibility else
         "Observe this warehouse image. Return ONLY four key=value pairs separated by semicolons, "
         "in order: p=people; e=equipment; v=visibility; r=path. Use the original state words ") +
        "as values. No spaces, JSON, arrays, reason or explanation. Use visible evidence only; "
        "do not guess hidden objects, movement, intent, distance or safety.\n"
        + build_minimal_prompt(forward_view, omit_visibility=omit_visibility, scene_path=scene_path,
                               prompt_variant=prompt_variant).split("\n", 1)[1]
    )


def build_keyed_codes_prompt(forward_view=False, scene_path=False, prompt_variant="original"):
    """필드 표시는 남기고 전송 상태만 코드화하며 판정 정의는 그대로 붙인다."""
    legend = " ".join(field + ": " + ", ".join(code + "=" + state for code, state in codes.items()) + "."
                      for field, codes in COMPACT_STATE_CODES.items())
    return (
        "Observe this warehouse image. Return ONLY four key=code pairs separated by semicolons, "
        "in order: p=people; e=equipment; v=visibility; r=path. Use uppercase state codes. "
        + legend + " No spaces, JSON, arrays, reason or explanation. Use visible evidence only; "
        "do not guess hidden objects, movement, intent, distance or safety.\n"
        + build_minimal_prompt(forward_view, scene_path=scene_path, prompt_variant=prompt_variant).split("\n", 1)[1]
    )


def parse_keyed_response(response, forward_view=False, codes=False, omit_visibility=False):
    """정해진 필드 순서·구분자만 해독하고 상태와 경로 제약은 기존 파서로 검증한다."""
    if not isinstance(response, str):
        raise SemanticValidationError("SCHEMA_MISMATCH", "필드 구분 응답은 문자열이어야 합니다.")
    parts = response.strip().split(";")
    fields = {k: f for k, f in MINIMAL_FIELD_KEYS.items() if not omit_visibility or f != "visibility"}
    if len(parts) != len(fields):
        raise SemanticValidationError("SCHEMA_MISMATCH", "필드 구분 응답의 항목 수가 선택한 프로필과 다릅니다.")
    data = {}
    for (short_key, field), part in zip(fields.items(), parts):
        prefix = short_key + "="
        if not part.startswith(prefix):
            raise SemanticValidationError("SCHEMA_MISMATCH", "필드명 또는 순서가 잘못되었습니다.")
        value = part[len(prefix):]
        if codes:
            if value not in COMPACT_STATE_CODES[field]:
                raise SemanticValidationError("SCHEMA_MISMATCH", "%s 필드의 상태 코드가 잘못되었습니다." % field)
            value = COMPACT_STATE_CODES[field][value]
        data[field] = value
    return parse_minimal_response(json.dumps(data), forward_view, omit_visibility)


def parse_keyed_codes_response(response, forward_view=False):
    """코드화한 필드 응답을 기존 네 상태로 복원하고 동일한 파서 제약을 적용한다."""
    return parse_keyed_response(response, forward_view, codes=True)


def build_status_prompt(forward_view=False):
    """긍정 예시나 정답 정보 없이 짧은 관찰 상태만 요청한다."""
    path_instruction = (
        "Treat this image as a forward driving view FOR THIS DEVELOPMENT TEST ONLY. "
        "path: blocked_suspected only if a visible person/object occupies forward "
        "space and an onward path cannot be identified; unavailable if that space "
        "cannot be assessed because of occlusion, blur or darkness; otherwise clear "
        "or unknown. This is not physical traversability or a motion command."
        if forward_view else
        "No driving view or path region is provided: path must be unknown."
    )
    return (
        "Observe this warehouse image. Return ONLY a JSON object with these keys "
        "in order: people, equipment, visibility, path, reason. Use visible evidence "
        "only; do not guess hidden objects, movement, intent, distance or safety.\n"
        "people: present if a person is clearly visible; not_observed if none is "
        "seen in readable regions; unknown if important regions cannot be assessed.\n"
        "equipment: a list of visible transport types from pallet_jack, forklift, "
        "amr, material_handling_equipment, cart. Use material_handling_equipment "
        "when a transport vehicle is visible but its subtype is unclear. Use [] "
        "if none is seen in readable regions, or [\"unknown\"] if equipment "
        "presence cannot be assessed. Fixed racks/machines are not transport.\n"
        "visibility: limited if blur, darkness or haze restricts main object "
        "identification; otherwise clear or unknown. " + path_instruction + "\n"
        "reason: at most 12 English words describing visible evidence for uncertain "
        "or abnormal states; an empty string is allowed otherwise. No object IDs, "
        "relations, summary or extra keys."
    )


def status_json_schema(forward_view=False):
    """짧은 상태에서도 불확실·음성을 분리하는 문법을 반환한다."""
    # 문법은 타입·열거값을 제약하며 중복·조합은 후처리로 검증한다. 사실성은 별도 평가한다.
    properties = {
        "people": {"type": "string", "enum": ["present", "not_observed", "unknown"]},
        "equipment": {"type": "array", "maxItems": len(TRANSPORT_CATEGORIES),
                      "items": {"type": "string", "enum": sorted(TRANSPORT_CATEGORIES) + ["unknown"]}},
        "visibility": {"type": "string", "enum": ["clear", "limited", "unknown"]},
        "path": {"type": "string", "enum": ["clear", "blocked_suspected", "unavailable", "unknown"]
                 if forward_view else ["unknown"]},
        "reason": {"type": "string", "maxLength": 120},
    }
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def semantic_json_schema(forward_view=False):
    """GGUF 서버의 문법 제약을 만든다. 객체 식별·관계 사실 여부는 강제하지 않는다.

    문법으로 교차 필드 일관성을 보장할 수 없으므로 생성 후 검증도 계속 수행한다.
    """
    def record(properties):
        return {"type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False}

    def choice(values):
        return {"type": "string", "enum": list(values)}

    short_text = {"type": "string", "maxLength": 120}
    object_schema = record({"id": {"type": "string", "minLength": 1, "maxLength": 12},
                            "category": choice(CATEGORIES), "position": choice(POSITIONS)})
    relation_schema = record({"subject": {"type": "string", "minLength": 1, "maxLength": 12},
                              "relation": choice(RELATIONS),
                              "object": {"type": "string", "minLength": 1, "maxLength": 12}})
    return record({
        "objects": {"type": "array", "items": object_schema, "maxItems": 6},
        "relations": {"type": "array", "items": relation_schema, "maxItems": 4},
        "people": choice(("present", "not_observed", "unknown")),
        "visibility": record({"status": choice(("clear", "limited", "unknown")), "reason": short_text}),
        "path": record({"status": choice(("clear", "blocked_suspected", "unavailable", "unknown")
                                         if forward_view else ("unknown",)), "reason": short_text}),
        "summary": {"type": "string", "minLength": 1, "maxLength": 160},
    })


def resolve_semantic_arguments(args, parser):
    """기존 기본 동작을 유지하고 구조화 모드에서만 Prompt와 토큰 상한을 선택한다."""
    if args.forward_view and not args.semantic:
        parser.error("--forward-view는 --semantic과 함께 사용해야 합니다.")
    if args.semantic_profile != "full" and not args.semantic:
        parser.error("--semantic-profile %s는 --semantic과 함께 사용해야 합니다." % args.semantic_profile)
    if args.semantic and args.prompt is None:
        build_prompt = {"full": build_semantic_prompt, "status": build_status_prompt,
                        "minimal": build_minimal_prompt}[args.semantic_profile]
        args.prompt = build_prompt(args.forward_view)
    if args.max_new_tokens is None:
        args.max_new_tokens = 384 if args.semantic and args.semantic_profile == "full" else 128
    if args.max_new_tokens <= 0:
        parser.error("최대 생성 토큰 수는 양수여야 합니다.")
    return args


def _unique_keys(pairs):
    # 중복 키를 마지막 값으로 조용히 덮으면 상충하는 관찰을 정상 결과로 오인한다.
    document = {}
    for key, value in pairs:
        if key in document:
            raise SemanticValidationError("DUPLICATE_KEY", "중복 JSON 키: %s" % key)
        document[key] = value
    return document


def _reject_constant(value):
    raise SemanticValidationError("INVALID_JSON", "JSON 상수로 허용되지 않음: %s" % value)


def _keys(value, required, label):
    if not isinstance(value, dict) or set(value) != set(required):
        raise SemanticValidationError("SCHEMA_MISMATCH", "%s의 필수 키·추가 키가 맞지 않습니다." % label)


def _text(value, label, allow_empty=False):
    if not isinstance(value, str) or len(value) > 500 or (not allow_empty and not value.strip()):
        raise SemanticValidationError("SCHEMA_MISMATCH", "%s는 길이 500 이하의 문자열이어야 합니다." % label)


def load_observation_json(response):
    """관찰 JSON을 엄격하게 읽는다. 형식 보수 없이 허용된 바깥 래퍼만 제거한다."""
    if not isinstance(response, str) or not response.strip():
        raise SemanticValidationError("EMPTY_RESPONSE", "시멘틱 응답이 비어 있습니다.")
    candidate = response.strip()
    candidate = re.sub(r"^<think>\s*</think>\s*", "", candidate, count=1)
    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", candidate, flags=re.DOTALL)
    if fenced:
        candidate = fenced.group(1).strip()
    try:
        return json.loads(candidate, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    except json.JSONDecodeError as error:
        raise SemanticValidationError("INVALID_JSON", "JSON 파싱 실패: %s" % error) from error


def parse_semantic_response(response, forward_view=False):
    """전체 응답의 형식·일관성을 검증한다. 내용 정확도를 보장하지 않는다."""
    data = load_observation_json(response)
    _keys(data, ("objects", "relations", "people", "visibility", "path", "summary"), "관찰")
    if not isinstance(data["objects"], list) or len(data["objects"]) > 6:
        raise SemanticValidationError("SCHEMA_MISMATCH", "objects는 최대 6개인 배열이어야 합니다.")
    object_ids = set()
    for item in data["objects"]:
        _keys(item, ("id", "category", "position"), "객체")
        _text(item["id"], "객체 ID")
        if item["id"] in object_ids:
            raise SemanticValidationError("DUPLICATE_OBJECT_ID", "객체 ID가 중복되었습니다.")
        object_ids.add(item["id"])
        if not isinstance(item["category"], str) or item["category"] not in CATEGORIES:
            raise SemanticValidationError("SCHEMA_MISMATCH", "허용되지 않은 객체 범주입니다.")
        if not isinstance(item["position"], str) or item["position"] not in POSITIONS:
            raise SemanticValidationError("SCHEMA_MISMATCH", "허용되지 않은 이미지 기준 위치입니다.")
    if not isinstance(data["relations"], list) or len(data["relations"]) > 4:
        raise SemanticValidationError("SCHEMA_MISMATCH", "relations는 최대 4개인 배열이어야 합니다.")
    for item in data["relations"]:
        _keys(item, ("subject", "relation", "object"), "관계")
        if (not isinstance(item["subject"], str) or not isinstance(item["object"], str)
                or item["subject"] not in object_ids or item["object"] not in object_ids
                or item["subject"] == item["object"]):
            raise SemanticValidationError("INVALID_RELATION", "관계가 존재하는 서로 다른 객체 ID를 참조해야 합니다.")
        if not isinstance(item["relation"], str) or item["relation"] not in RELATIONS:
            raise SemanticValidationError("INVALID_RELATION", "허용되지 않은 관계입니다.")
    if not isinstance(data["people"], str) or data["people"] not in ("present", "not_observed", "unknown"):
        raise SemanticValidationError("SCHEMA_MISMATCH", "사람 관찰 상태가 잘못되었습니다.")
    has_person = any(item["category"] == "person" for item in data["objects"])
    if has_person != (data["people"] == "present"):
        raise SemanticValidationError("INCONSISTENT_PEOPLE", "사람 객체와 사람 관찰 상태가 상충합니다.")
    for field, allowed in (
        ("visibility", ("clear", "limited", "unknown")),
        ("path", ("clear", "blocked_suspected", "unavailable", "unknown")),
    ):
        _keys(data[field], ("status", "reason"), field)
        if not isinstance(data[field]["status"], str) or data[field]["status"] not in allowed:
            raise SemanticValidationError("SCHEMA_MISMATCH", "%s 상태가 잘못되었습니다." % field)
        _text(data[field]["reason"], field + " 근거", allow_empty=True)
    if data["visibility"]["status"] == "limited" and not data["visibility"]["reason"].strip():
        raise SemanticValidationError("MISSING_EVIDENCE", "시야 저하의 근거가 필요합니다.")
    if data["path"]["status"] in ("blocked_suspected", "unavailable") and not data["path"]["reason"].strip():
        raise SemanticValidationError("MISSING_EVIDENCE", "이동경로 이벤트의 근거가 필요합니다.")
    if not forward_view and data["path"]["status"] != "unknown":
        raise SemanticValidationError("PATH_CONTEXT_VIOLATION", "전방 시야 가정 없이 이동경로를 판정했습니다.")
    _text(data["summary"], "장면 요약")
    return data


def convert_events(observation, forward_view=False):
    """검증된 관찰에서 내부 이벤트를 만든다. ACS 명령이나 안전 판정은 만들지 않는다."""
    person_ids = [item["id"] for item in observation["objects"] if item["category"] == "person"]
    equipment_ids = [item["id"] for item in observation["objects"] if item["category"] in TRANSPORT_CATEGORIES]
    people = observation["people"]
    coexistence = "unknown" if people == "unknown" else (
        "present" if person_ids and equipment_ids else "not_observed"
    )
    visibility = {"clear": "not_observed", "limited": "present", "unknown": "unknown"}[observation["visibility"]["status"]]
    path = observation["path"]["status"]
    # 시야 저하로 경로 이벤트를 자동 생성하지 않고 별도의 경로 관찰과 문맥을 요구한다.
    blocked = "unknown" if not forward_view else {
        "clear": "not_observed", "blocked_suspected": "present", "unavailable": "unknown", "unknown": "unknown",
    }[path]
    unavailable = "unknown" if not forward_view else {
        "clear": "not_observed", "blocked_suspected": "not_observed", "unavailable": "present", "unknown": "unknown",
    }[path]
    assessments = {
        "person_presence": people, "person_equipment_coexistence": coexistence,
        "visibility_degraded": visibility, "path_blocked_suspected": blocked,
        "path_visibility_unavailable": unavailable,
    }
    reasons = {
        "person_presence": "사람 객체가 확인됨.",
        "person_equipment_coexistence": "사람과 운반장비 객체가 같은 이미지에서 확인됨.",
        "visibility_degraded": observation["visibility"]["reason"],
        "path_blocked_suspected": observation["path"]["reason"],
        "path_visibility_unavailable": observation["path"]["reason"],
    }
    events = []
    for event_type, state in assessments.items():
        if state != "present":
            continue
        item = {"type": event_type, "name": EVENT_NAMES[event_type], "evidence": reasons[event_type]}
        if event_type == "person_presence":
            item["object_ids"] = person_ids
        elif event_type == "person_equipment_coexistence":
            item["object_ids"] = person_ids + equipment_ids
        if event_type.startswith("path_"):
            item["suggested_action"] = "request_operator_review"
        events.append(item)
    partial = people == "unknown" or observation["visibility"]["status"] != "clear"
    partial = partial or (forward_view and path in ("unknown", "unavailable", "blocked_suspected"))
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis_status": "partial" if partial else "ok",
        **observation,
        "ai_events": events,
        "event_assessments": assessments,
        "context": {"forward_view_assumed": bool(forward_view), "schema_scope": "internal_development",
                    "rag_used": False, "acs_connected": False},
    }


def parse_status_response(response, forward_view=False):
    """짧은 JSON의 타입·상태·근거를 검증하며 잘린 응답을 보수하지 않는다."""
    data = load_observation_json(response)
    _keys(data, ("people", "equipment", "visibility", "path", "reason"), "짧은 관찰")
    schema = status_json_schema(forward_view)
    for field in ("people", "visibility", "path"):
        if not isinstance(data[field], str) or data[field] not in schema["properties"][field]["enum"]:
            raise SemanticValidationError("SCHEMA_MISMATCH", "%s 상태가 잘못되었습니다." % field)
    equipment = data["equipment"]
    allowed = TRANSPORT_CATEGORIES | {"unknown"}
    if (not isinstance(equipment, list) or len(equipment) > len(TRANSPORT_CATEGORIES)
            or any(not isinstance(item, str) or item not in allowed for item in equipment)
            or len(equipment) != len(set(equipment))
            or ("unknown" in equipment and len(equipment) != 1)):
        raise SemanticValidationError("SCHEMA_MISMATCH", "운반장비 목록·unknown 조합이 잘못되었습니다.")
    reason = data["reason"]
    if not isinstance(reason, str) or len(reason) > 120 or len(reason.split()) > 12:
        raise SemanticValidationError("SCHEMA_MISMATCH", "근거는 120자·12단어 이하여야 합니다.")
    if (data["visibility"] == "limited" or data["path"] in ("blocked_suspected", "unavailable")) and not reason.strip():
        raise SemanticValidationError("MISSING_EVIDENCE", "시야·이동경로 이벤트의 근거가 필요합니다.")
    return data


def convert_status_events(observation, forward_view=False):
    """상태로 판정 가능한 이벤트만 만든다. 요청하지 않은 객체·관계는 채우지 않는다."""
    people, equipment = observation["people"], observation["equipment"]
    coexistence = "unknown" if people == "unknown" else (
        "not_observed" if people == "not_observed" or equipment == [] else
        "unknown" if equipment == ["unknown"] else "present"
    )
    path = observation["path"]
    assessments = {
        "person_presence": people,
        "person_equipment_coexistence": coexistence,
        "visibility_degraded": {"clear": "not_observed", "limited": "present", "unknown": "unknown"}[observation["visibility"]],
        "path_blocked_suspected": "unknown" if not forward_view else {
            "clear": "not_observed", "blocked_suspected": "present", "unavailable": "unknown", "unknown": "unknown"}[path],
        "path_visibility_unavailable": "unknown" if not forward_view else {
            "clear": "not_observed", "blocked_suspected": "not_observed", "unavailable": "present", "unknown": "unknown"}[path],
    }
    events = []
    for event, state in assessments.items():
        if state == "present":
            entry = {"type": event, "name": EVENT_NAMES[event], "evidence": observation["reason"]}
            if event.startswith("path_"):
                entry["suggested_action"] = "request_operator_review"
            events.append(entry)
    return {
        "schema_version": STATUS_SCHEMA_VERSION, "output_profile": "status",
        "analysis_status": "partial" if "unknown" in assessments.values() or observation["visibility"] == "limited" else "ok",
        **observation, "objects": None, "relations": None, "summary": None,
        "ai_events": events, "event_assessments": assessments,
        "context": {"forward_view_assumed": bool(forward_view), "schema_scope": "internal_development_diagnostic",
                    "rag_used": False, "acs_connected": False,
                    "omitted_fields": ["objects", "relations", "summary"]},
    }


def parse_minimal_response(response, forward_view=False, omit_visibility=False):
    """선택한 3/4개 상태를 엄격히 검증하며 생략한 상태를 임의로 채우지 않는다."""
    data = load_observation_json(response)
    schema = minimal_json_schema(forward_view, omit_visibility)
    _keys(data, schema["required"], "최소 관찰")
    for field, rule in schema["properties"].items():
        if not isinstance(data[field], str) or data[field] not in rule["enum"]:
            raise SemanticValidationError("SCHEMA_MISMATCH", "%s 상태가 잘못되었습니다." % field)
    return data


def convert_minimal_events(observation, forward_view=False, omit_visibility=False):
    """기존 이벤트 상태 계산만 재사용하며 생략한 장비 종류·문장 근거를 생성하지 않는다."""
    # 기존 변환기의 장비 목록은 존재 상태 계산에만 사용한다. 가상 범주를 결과에 노출하지 않는다.
    equipment = {"present": ["material_handling_equipment"], "not_observed": [],
                 "unknown": ["unknown"]}[observation["equipment"]]
    # 내부 계산 재사용용 unknown은 시야 관측이 아니다. 생략 실험에서는 결과·이벤트에서 제거한다.
    expanded = dict(observation, equipment=equipment, reason="")
    if omit_visibility:
        expanded["visibility"] = "unknown"
    result = convert_status_events(expanded, forward_view)
    result.update(observation)
    result.pop("reason")
    result.update(schema_version=semantic_schema_version("minimal", omit_visibility), output_profile="minimal")
    result["context"]["omitted_fields"] = ["objects", "relations", "summary", "equipment_types", "reason"]
    result["context"]["text_evidence_available"] = False
    if omit_visibility:
        result.pop("visibility")
        result["event_assessments"].pop("visibility_degraded")
        result["context"]["omitted_fields"].append("visibility")
        result["context"]["visibility_assessed"] = False
        result["analysis_status"] = "partial" if "unknown" in result["event_assessments"].values() else "ok"
    for event in result["ai_events"]:
        event["evidence"] = None
        event["evidence_source"] = "state_only_no_text_evidence"
    return result


def attach_semantic_result(result, forward_view=False, profile="full", omit_visibility=False):
    """원본 결과를 보존하고 후처리 시간·구조화 성공·전체 성공을 별도로 기록한다."""
    if profile not in ("full", "status", "minimal"):
        raise ValueError("허용되지 않은 시멘틱 출력 프로필: %s" % profile)
    started = time.perf_counter()
    result["inference_success"] = bool(result["success"])
    result["vlm_latency_ms"] = result.get("latency_ms")
    result["semantic_success"] = False
    result["semantic_error_type"] = None
    result["semantic_error"] = None
    result["semantic_forward_view_assumed"] = bool(forward_view)
    result["semantic_profile"] = profile
    result["omit_visibility"] = bool(omit_visibility)
    schema_version = semantic_schema_version(profile, omit_visibility)
    try:
        if not result["inference_success"]:
            raise SemanticValidationError("INFERENCE_FAILED", "모델 추론 실패로 관찰을 생성할 수 없습니다.")
        if result.get("finish_reason") == "length":
            raise SemanticValidationError("TRUNCATED_RESPONSE", "생성 상한에 도달한 응답은 완성된 관찰로 취급하지 않습니다.")
        result["image_sha256"] = hashlib.sha256(Path(result["image"]).read_bytes()).hexdigest()
        parse = {"full": parse_semantic_response, "status": parse_status_response,
                 "minimal": parse_minimal_response}[profile]
        encoding = result.get("response_encoding", "json")
        if encoding != "json":
            if profile != "minimal" or encoding not in ("codes", "values", "keyed", "keyed_codes"):
                raise SemanticValidationError("SCHEMA_MISMATCH", "허용되지 않은 응답 인코딩입니다.")
            parse = {"codes": parse_compact_response, "values": parse_values_response,
                     "keyed": parse_keyed_response, "keyed_codes": parse_keyed_codes_response}[encoding]
        convert = {"full": convert_events, "status": convert_status_events,
                   "minimal": convert_minimal_events}[profile]
        if omit_visibility:
            if encoding not in ("json", "keyed"):
                raise SemanticValidationError("SCHEMA_MISMATCH", "시야 생략은 JSON과 필드+단어 출력만 지원합니다.")
            observation = parse(result["response"], forward_view, omit_visibility=True)
            structured = convert_minimal_events(observation, forward_view, True)
        else:
            observation = parse(result["response"], forward_view)
            structured = convert(observation, forward_view)
        structured["frame_id"] = Path(result["image"]).name
        result["structured_result"] = structured
        result["semantic_success"] = True
    except (SemanticValidationError, OSError) as error:
        if isinstance(error, OSError):
            error = SemanticValidationError("IMAGE_READ_FAILED", "이미지 해시 확인 실패: %s" % error)
        result["semantic_error_type"] = error.code
        result["semantic_error"] = str(error)
        # 실패를 빈 객체·이벤트 배열로 나타내면 정상 장면으로 오인할 수 있다.
        result["structured_result"] = {
            "schema_version": schema_version, "analysis_status": "failed",
            "objects": None, "relations": None, "ai_events": None, "event_assessments": None,
            "error": {"type": error.code, "message": str(error)},
        }
    result["postprocess_latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
    result["pipeline_success"] = result["inference_success"] and result["semantic_success"]
    if result["vlm_latency_ms"] is not None:
        result["latency_ms"] = round(result["vlm_latency_ms"] + result["postprocess_latency_ms"], 3)
    result["pipeline_latency_ms"] = result.get("latency_ms")
    return result
