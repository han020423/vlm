"""확정110장 비교용 최소 장비 수정과 통로 연결 프롬프트다."""

EQUIPMENT_MODE = 'prompt512_equipment_v1'
PATH_MODE = 'prompt512_path_v1'
BOTH_MODE = 'prompt512_both_v1'
MODES = (EQUIPMENT_MODE, PATH_MODE, BOTH_MODE)

EQUIPMENT_ADDITION = """Wheels or casters alone do not establish transport equipment.
Distinguish a cart for carrying goods from a workstation or a frame for holding parts."""

PATH_PROMPT = """Assess the visible floor passage from the foreground.
Return ONLY clear or blocked.

clear: an open floor passage visibly connects from the foreground
and continues ahead or turns beside an obstacle.
blocked: an obstacle ends or interrupts that passage,
with no visible connected continuation ahead or to either side.

Empty floor beyond an obstacle counts only if its connection
to the foreground is visible.
Objects beside a connected passage do not block it.
Do not infer a hidden route. No explanation."""


def settings(mode, original, binary_path):
    """기존 사람 질문·허용값은 유지하고 지정한 항목만 바꾼다."""
    if mode not in MODES:
        raise ValueError(mode)
    person, equipment = original[:2]
    if mode in (EQUIPMENT_MODE, BOTH_MODE):
        field, prompt, labels = equipment
        anchor = 'Return ONLY one word:'
        assert prompt.count(anchor) == 1
        equipment = (field, prompt.replace(anchor, EQUIPMENT_ADDITION + '\n' + anchor), labels)
    path = binary_path
    if mode in (PATH_MODE, BOTH_MODE):
        path = (binary_path[0], PATH_PROMPT, binary_path[2])
    return person, equipment, path
