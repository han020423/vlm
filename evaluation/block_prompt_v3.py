"""막힘 확인 v3(시험용): 깊이가 통로 안이라고 표시한 물체가 실제로 직진을 막는지 모델에게 한 번 더 묻는다.

v2와 입력(사진·번호 박스·탐지 글)은 같고, 바뀐 것은 앞머리와 답 형식뿐이다.
- v2: "깊이가 막혔다고 판단했다. 무엇이 막나" → 막힘을 전제로 원인만.
- v3: "깊이가 통로 안이나 가장자리에서 물체를 찾았다. 실제로 막나" → blocks_path(yes/no) + 원인.
2026-10-30 노트북 기록에서 깊이 판정 오탐(통로 가장자리 기둥, 4m 끝의 벽) 34/169장을 거를 수 있는지 보기 위한 것.
"""
from evaluation import block_prompt_v2 as V2

HEAD_V2 = """The robot's depth sensor has found that the travel path is blocked. Your job is to explain what blocks it."""
HEAD_V3 = """The robot's depth sensor marked objects inside or at the edge of the travel path. Some marks only touch the side edge of the green area or stand at its far end and do not really block it.
Your job is to decide whether the robot can drive straight ahead through the green area, and if not, what blocks it."""

RETURN_V2 = V2.PROMPT_V2[V2.PROMPT_V2.index('Return ONLY a JSON object'):]
RETURN_V3 = """Return ONLY a JSON object with these keys:
"blocks_path": "yes" if a marked object stands inside the green area so the robot cannot drive straight through, "no" if the marked objects are only beside the green area, touch only its side edge, or stand at or beyond its far end,
"main_cause": the nearest thing blocking the green area, one of "person", "vehicle", "cargo", "structure", "floor_hazard", "other", or "none" when blocks_path is "no",
"objects": a list of {{"mark": number, "category": one of "person", "vehicle", "cargo", "structure", "floor_hazard", "other", "name": one short English noun}}.
Categories: person = people, standing or sitting; vehicle = mobile robots (AMR), forklifts, carts, pallet jacks;
cargo = boxes, pallets, stacked goods; structure = walls, doors, stairs, pillars, racks;
floor_hazard = low or flat items lying on the floor, such as mats, plates, cables; other = plants, desks, chairs and other furniture.
Use visible evidence and the findings. Do not guess movement, intent or safety."""

assert V2.PROMPT_V2.count(HEAD_V2) == 1
PROMPT_V3 = V2.PROMPT_V2.replace(HEAD_V2, HEAD_V3).replace(RETURN_V2, RETURN_V3)
KEYS_V3 = {'blocks_path': ('yes', 'no'),
           'main_cause': ('person', 'vehicle', 'cargo', 'structure', 'floor_hazard', 'other', 'none')}


def build(frame_dir, item_id):
    """기록 한 장 → (512px BGR 이미지, v3 프롬프트). 이미지는 v2와 같다."""
    img, text_v2 = V2.build(frame_dir, item_id)
    assert text_v2.count(HEAD_V2) == 1
    return img, text_v2.replace(HEAD_V2, HEAD_V3).replace(RETURN_V2, RETURN_V3)
