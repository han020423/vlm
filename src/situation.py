"""큰 VLM 상황 판단(정상/이상) 질의. Jetson 4B 노드(scripts/jetson_situation.py)와 IPC 이벤트 처리가 쓴다.

프롬프트는 11/09 Jetson INT4 4B 시험에서 고른 범용 판단(evaluation/run_status_vlm.py STEP_GENERAL)과 같은 글이다.
사진 3장(오래된 것부터), 끝 장에 번호 상자(1 = 앞길 0.3~2.5m·폭 0.9m 안 가장 가까운 물체, 2~4 = 4m 안 다른 가까운 물체).
대상이 있으면 종류·거리·크기를 참고값(Sensor hints)으로 넣고, 없으면 사진만 묻는다.
"""
import json
import math
import re

NORMAL = 'People, forklifts and robots pass through aisles. Goods are stored on racks and in marked areas.'
HEAD = f"""You are a site analyst for a mobile robot in a logistics site. You advise. You do not control the robot.
Normal here: {NORMAL}

"""
TAIL_TEMPLATE = """
Ignore these when you judge:
- objects far behind the target
- objects at the image edge that are not in the way
- signs, posters and frames on walls
- floor paint and lane markings

Work in this order:
1. see: what the target is and what is around it.
2. implication: what the facts and images together mean.
3. situation: what is happening around the target. Say whether people or equipment are working there, moving through, or whether it is left in the way or is part of the building.
4. expected: clears_soon, stays or unknown.
{STATUS}

Answer with this JSON only, with exactly these keys:
{"see":"<max 15 words>","implication":"<max 15 words>","situation":"<max 15 words>","expected":"<one value>","status":"normal or abnormal"}

Do not write about the robot in see, implication or situation.
Say only what is visible or measured. If you cannot tell, say so."""
# 5번 status 줄. amr: 11/09 오후 사용자 기준(사람·짐·장비 위험 + AMR을 멈추게·막게·걸리게·망가지게 하는 것, 바닥에 있으면 안 되는 것, 움직임 없어도 이상).
# 11/09 오전 general·amr_pass는 11/16 지웠다(general 원문은 evaluation/run_status_vlm.STEP_GENERAL).
STATUS_LINES = {'amr': '5. status: compare the scene with normal work here. Answer abnormal if a person should check it now: something could hurt a person or damage goods or equipment, or something could stop, block, trip or damage a mobile robot moving along the way ahead. Look for anything fallen, dropped, broken, spilled, leaking, tilted, burning or smoking; anything on the floor that does not belong there, such as cables, hoses, liquid, a puddle, debris or dropped goods; anything tilted or leaning that could fall into the way; a person who looks hurt, stuck or in danger; or something left or set up across the way ahead, such as cones, barriers, a parked vehicle or goods. Examples: a person lying on the floor, goods scattered on the floor, a puddle or leak, a leaning stack, smoke, a barrier across the aisle. These are examples, not a full list. If your see or implication mentions such a thing, answer abnormal, even if nothing is moving. Otherwise answer normal. People working or walking past, vehicles moving through, and goods stored on racks or pallets beside the way are normal.'}
# amr_cable(11/13 시험): amr에서 '바닥에 있으면 안 되는 것' 예시의 cables를 빼고, 평평하게 깔린 전선은 정상이라는 한 줄을 더함.
# 11/13 노트북 시험 4B 이상 19번 중 10번이 바닥 전선(6번은 카메라 자체 줄)이었다.
STATUS_LINES['amr_cable'] = STATUS_LINES['amr'].replace('such as cables, hoses, liquid', 'such as hoses, liquid') + (
    ' Cables or wires lying flat on the floor are normal, unless they are tangled, looped up, or stretched across the way ahead'
    ' where the robot or a person could catch them.')
# amr_strict(11/17 사용자 '이상이 너무 쉽게 나옴'): 사람이 지금 와서 조치해야 할 때만 이상. 11/16·11/17 노트북 시험 이상 22번
# (바닥의 작은 물건·받침대·기둥·감긴 전선 등)을 사용자는 모두 정상으로 봄. 비교 전이라 기본값은 아직 amr_cable.
STATUS_LINES['amr_strict'] = ('5. status: compare the scene with normal work here. Answer abnormal only if a person should come and act now'
    ' because of a clear danger or a closed way: a person lying on the floor, fallen, hurt, stuck or in danger; goods fallen or scattered'
    ' across the floor; a spill, puddle or leak; smoke or fire; a stack, rack or load tilted and about to fall; or the way ahead fully closed'
    ' by a barrier, cones, a parked vehicle or goods, with no space left to pass. Everything else is normal, even if it is on the floor or near'
    ' the way: small items left on the floor, cables or hoses, single boxes, stands, kiosks, pillars, furniture, equipment, platforms, carts or'
    ' robots standing in place, and people working, sitting or walking past. If you are not sure, answer normal.')
# amr_strict2(11/17): amr_strict가 흩어진 짐·물 쏟아짐·기운 적재·차단 줄을 놓쳐서(위험 장면 비교) "애매하면 정상"과 "그 밖은 바닥에 있어도 정상"을 빼고
# 흩어진 물건(여러 개)·바닥의 액체·가로지른 차단을 분명히 적음. 하나만 놓인 작은 물건·받침대·기둥·전선 등은 계속 정상.
STATUS_LINES['amr_strict2'] = ('5. status: compare the scene with normal work here. Answer abnormal if a person should come and act now:'
    ' a person lying on the floor, fallen, hurt, stuck or in danger; goods, boxes or many items fallen or scattered on the floor; any liquid'
    ' on the floor, such as a spill, puddle or leak; smoke or fire; a stack, rack or load tilted or leaning and about to fall; or a barrier,'
    ' cones, a chain or a parked vehicle set across the way ahead. These are normal: a single small item on the floor, cables or hoses,'
    ' stands, kiosks, pillars, furniture, equipment or platforms standing in place, carts or robots standing still, and people working,'
    ' sitting or walking past.')
# amr_strict3(11/17 사용자 '쓰러진 의자는 이상이 맞지'): amr_strict2 + 넘어진 의자·가구·장비·카트는 이상.
STATUS_LINES['amr_strict3'] = STATUS_LINES['amr_strict2'].replace(
    ' smoke or fire;', ' a chair, furniture, equipment or a cart knocked over or lying on its side; smoke or fire;')
assert STATUS_LINES['amr_strict3'] != STATUS_LINES['amr_strict2']
# amr_strict4(11/17): amr_strict3이 see에 'Chair lying on side'라고 쓰고도 normal로 답함(11/13 #57) → amr에 있던 '내 설명에 이상 항목이 있으면 이상' 줄을 되살림.
STATUS_LINES['amr_strict4'] = STATUS_LINES['amr_strict3'].replace(
    ' These are normal:', ' If your see, implication or situation describes one of these, answer abnormal. These are normal:')
assert STATUS_LINES['amr_strict4'] != STATUS_LINES['amr_strict3']
HINTS = 'Sensor hints. They can be wrong or incomplete. Use them as hints, and rely on the images for what is happening:'
KEYS = ('see', 'implication', 'situation', 'expected', 'status')
STATUS = ('normal', 'abnormal')
# 앞길(대상)과 번호 상자 범위: 실제 기록 시험(evaluation/real_event_prepare.py)과 같다.
HALF_W, MIN_Z, MAX_Z, NEAR_Z, MARKS = .45, .3, 2.5, 4., 4
NAMES = {'obstacle': 'unknown obstacle', 'AMR': 'mobile robot', 'palletjack': 'pallet jack'}
# 2B 분류(이름 없는 물체 category)를 후보로만 붙인다. structure는 괄호를 붙이지 않는다(11/11 비교: 붙여도 나아지지 않음).
# 사람은 YOLO 박스로 먼저 빼므로 2B가 보는 건 주로 일부, 차량은 현장에서 주로 AMR이라 그렇게 적는다(11/11).
CATEGORY_HINTS = {'person': 'possibly part of a person', 'vehicle': 'possibly a vehicle or robot', 'item': 'possibly an item'}


def kind(obj, category_hint=False):
    c = obj.get('class_id', 'obstacle')
    if c.startswith('registered:'):
        return c.replace('registered:', 'registered ')
    name = NAMES.get(c, c)
    hint = CATEGORY_HINTS.get(obj.get('category')) if category_hint and c == 'obstacle' else None
    return f'{name} ({hint})' if hint else name


def _iou(a, b):
    """중심·크기 박스 IoU."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0., min(ax2, bx2) - max(ax1, bx1)) * max(0., min(ay2, by2) - max(ay1, by1))
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.


def attach_categories(objects, results, stamp_ns, max_age_s=3., min_iou=.3, max_dz_m=.5):
    """2B 결과(results: [(stamp_ns, named)])의 category를 같은 물체에 붙인 사본 목록.

    같은 프레임 결과면 id로, 아니면 max_age_s 안 결과 중 시각이 가까운 것부터 박스 IoU ≥ min_iou이고 거리 차 ≤ max_dz_m인 것으로 잇는다.
    물체 노드의 id(d<n>)는 프레임마다 새로 매기므로 다른 프레임끼리는 id를 쓰지 않는다."""
    near = sorted((r for r in results if abs(r[0] - stamp_ns) <= max_age_s * 1e9), key=lambda r: abs(r[0] - stamp_ns))
    out = []
    for o in objects or []:
        o = dict(o)
        if o.get('class_id') == 'obstacle' and _xz(o):
            for stamp, named in near:
                hit = [n for n in named if n.get('id') == o.get('id')] if stamp == stamp_ns else [
                    n for n in named if _iou(n['bbox'], o['bbox']) >= min_iou and n.get('distance_m') is not None
                    and abs(n['distance_m'] - _xz(o)[1]) <= max_dz_m]
                if hit:
                    o['category'] = max(hit, key=lambda n: _iou(n['bbox'], o['bbox']))['category']
                    break
        out.append(o)
    return out


def _xz(obj):
    p = obj.get('position')
    if not p or len(p) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (p[0], p[2])):
        return None
    return p[0], p[2]


def pick(objects, drop_structure=False):
    """(대상 또는 None, 번호 순 물체 목록). 대상은 앞길 안 가장 가까운 물체, 나머지는 4m 안 가까운 순.
    drop_structure면 2B가 structure(건물 일부)라고 한 물체는 대상·번호에서 뺀다. 11/11 비교에서 이상 판정만 늘어
    실행 노드에서는 쓰지 않는다(비교 스크립트 evaluation/run_situation_category_ablation.py 재현용으로만 남김)."""
    placed = [(_xz(o)[1], o) for o in objects or [] if _xz(o) and not (drop_structure and o.get('category') == 'structure')]
    ahead = sorted([(z, o) for z, o in placed if abs(_xz(o)[0]) <= HALF_W and MIN_Z <= z <= MAX_Z], key=lambda t: t[0])
    if not ahead:
        return None, []
    target = ahead[0][1]
    near = sorted([(z, o) for z, o in placed if o is not target and z <= NEAR_Z], key=lambda t: t[0])
    return target, [target] + [o for _, o in near[:MARKS - 1]]


def size_m(obj, camera_k, scale):
    """박스(전송 사진 픽셀)와 거리로 근사한 폭·높이(m). scale = camera_k 기준 폭 / 전송 사진 폭."""
    z = _xz(obj)[1]
    _, _, w, h = obj['bbox']
    return round(w * scale / camera_k[0] * z, 1), round(h * scale / camera_k[4] * z, 1)


def build_prompt(gap_s, marked, camera_k=None, scale=1., status='amr_cable', category_hint=False):
    """marked: pick()의 번호 순 목록(비면 대상 없음). camera_k가 있으면 대상 크기를 넣는다. status: STATUS_LINES 키.
    category_hint면 이름 없는 물체에 2B 분류를 후보로 붙인다(kind)."""
    tail = TAIL_TEMPLATE.replace('{STATUS}', STATUS_LINES[status])
    if not marked:
        return HEAD + f"Images: 3 frames, oldest first, {gap_s} seconds apart. The target is the nearest thing in the way ahead.\n" + tail
    target = marked[0]
    images = (f"Images: 3 frames, oldest first, {gap_s} seconds apart. In the last frame, the numbered markers show objects. "
              "Object 1 is the target, the nearest object on the way ahead.\n")
    line = f"- Target 1: {kind(target, category_hint)}, {round(_xz(target)[1], 1)} m ahead"
    if camera_k:
        w, h = size_m(target, camera_k, scale)
        line += f", about {w} m wide and {h} m tall"
    others = '; '.join(f'object {n}: {kind(o, category_hint)}, {round(_xz(o)[1], 1)} m' for n, o in enumerate(marked[1:], 2)) or 'none'
    return HEAD + images + f"{HINTS}\n{line}.\n- Other nearby objects: {others}.\n" + tail


# 막힘 질문 새 판(12/23, 설정 jetson.situation_block_prompt = stop_fact). 기본 scene = 지금 그대로(막힘 질문도 평소 질문 build_prompt).
# 12/21 AMR-02 로봇 테스트: 사람 앞 1.5 m 감속 정지인데 4B가 "not blocking path"(로봇이 이미 멈춘 걸 모르고 사진만 보고 막힘 여부를 다시 판단),
# 다른 막힘은 "Target 1 ahead; objects 2, 3, 4 nearby"(번호로만 부름). 그래서
# 1) 맨 앞에 정지 사실(정지 종류·앞/뒤·거리·멈춘 뒤 시간, IPC <prefix>/block_context), 2) 막힘 여부는 묻지 않고 대상이 무엇을 하나·곧 비킬까(사진에 근거가 있을 때만)·
# 직원이 할 일, 3) 번호 대신 이름, 넘겨준 이름이 사진과 다르면 사진을 따르고 다르다고 말하게. 답 키·5번 status 줄(이상 판단)은 평소 질문과 같다.
BLOCK_PROMPTS = ('scene', 'stop_fact')
STOP_HOW = {'deceleration': 'slowed down and stopped', 'emergency': 'made a sudden stop'}
READABLE = {'our_amr': 'mobile robot', 'AMR': 'mobile robot', 'obstacle': 'unknown object', 'palletjack': 'pallet jack'}
CAUSE_MATCH_M = .7  # 정지 거리와 번호 상자 1 거리가 이만큼 안이면 상자 1을 멈춘 원인으로 적는다
# 12/23 다듬기(다듬기 장면 d01~d05에서 한 번, 그 뒤 고정): 1차 글은 "Robot stopped due to …"처럼 사실만 되풀이하고, 할 일이 거의 다
# "Worker should wait for clearance", expected 33/33 stays, 이름이 틀린 장면(의자를 forklift로)에서 틀린 이름을 따라갔다.
# 2번째(같은 다듬기 장면): 1번째 글에서 abnormal이 5개 중 4개(지금 판 1개) — 할 일을 물으니 status 줄의 '사람이 와서 조치'와 겹침 →
# status 줄 뒤에 '정지와 3번 조언은 이상의 근거가 아님' 한 줄, 로봇 언급은 see·implication에서만 막음(situation은 할 일이라 로봇이 나와도 됨).
# 그래서 멈춘 사실을 다시 쓰지 말 것, 이름은 자주 틀리니 사진으로 부를 것, 할 일은 무엇이냐(사람·고정된 것·다른 로봇·안 보임)에 따라 예시를 줌.
BLOCK_TAIL_TEMPLATE = """
Detector names are often wrong. Look at each box in the image and call the object by what you see, such as "the person" or "the chair".
If what you see differs from the detector name, say so, for example "a chair, not a forklift". Never write box numbers, "target" or "object 1".
The stop is already known. Do not write about the robot in see and implication. Add only what the images show.

Ignore these:
- objects far behind the thing that stopped the robot
- signs, posters and frames on walls
- floor paint and lane markings

Work in this order:
1. see: what stopped the robot and what it is doing now.
2. implication: whether it will move out of the way soon. A fixed thing such as furniture, a kiosk, a wall or a stand stays until someone moves it. A person or a vehicle can move; say what in the images shows whether it will. If the images show no reason, say you cannot tell.
3. situation: what a worker should do now. For a person, ask them to step aside. For a fixed thing, move it away or send the robot another way. For another robot or cart, move it or check why it is there. If nothing is visible, check the floor and the sensors around the robot.
4. expected: clears_soon if the images show it moving away or about to move, stays if it is a fixed thing or left in place, unknown if it can move but the images do not show it.
{STATUS} The stop and the advice in step 3 are not reasons for abnormal.

Answer with this JSON only, with exactly these keys:
{"see":"<max 15 words>","implication":"<max 15 words>","situation":"<max 15 words>","expected":"<one value>","status":"normal or abnormal"}

Say only what is visible or measured. If you cannot tell, say so."""


# stop_fact2(12/28, 사용자 "ㄱㄱ"): 12/28 17시 로봇 테스트(젯슨 INT4, stop_fact) 답 8개가 모두 "Robot stopped at large box … / Check if box is movable
# or needs clearing"처럼 메모 꼴·로봇 정지 되풀이·상자 번호. 그래서 1) 로봇이 멈췄다·정지해 있다를 어느 칸에도 쓰지 말 것, see는 원인 물체와 모습만,
# 2) situation은 직원에게 하는 짧은 명령문 하나, 3) 칸마다 완전한 짧은 문장 하나·세미콜론 금지. 나머지(5번 status 줄 포함)는 stop_fact와 같다.
BLOCK_TAIL2_TEMPLATE = BLOCK_TAIL_TEMPLATE
for _old, _new in (
        ('The stop is already known. Do not write about the robot in see and implication. Add only what the images show.',
         'The stop is already known. Never write that the robot stopped, halted, is stationary or is waiting, in any field. '
         'In see, describe only the thing that stopped the robot and how it looks. Add only what the images show.\n'
         'Write see, implication and situation each as one short complete sentence. Do not use semicolons.'),
        ('3. situation: what a worker should do now. For a person, ask them to step aside. For a fixed thing, move it away or send the robot another way.'
         ' For another robot or cart, move it or check why it is there. If nothing is visible, check the floor and the sensors around the robot.',
         '3. situation: one short instruction to a worker, such as "Please move the box aside.", "Ask the people to clear the way." or'
         ' "Check behind the robot." For a person, ask them to step aside. For a fixed thing, ask to move it aside or to send the robot another way.'
         ' For another robot or cart, ask to move it. If nothing is visible, ask to check the floor and the sensors around the robot.'
         ' Do not write "check if it is movable" or "needs clearing".')):
    assert BLOCK_TAIL2_TEMPLATE.count(_old) == 1, _old
    BLOCK_TAIL2_TEMPLATE = BLOCK_TAIL2_TEMPLATE.replace(_old, _new)
BLOCK_PROMPTS = BLOCK_PROMPTS + ('stop_fact2',)


def readable(obj, category_hint=False):
    """새 막힘 질문에서 부르는 이름(번호 대신). 등록 이름은 밑줄을 띄어 쓰고 our_amr·AMR은 mobile robot. 2B 분류 후보는 kind와 같게 붙인다."""
    c = obj.get('class_id', 'obstacle')
    base = c.replace('registered:', '', 1)
    name = READABLE.get(base, base.replace('_', ' '))
    hint = CATEGORY_HINTS.get(obj.get('category')) if category_hint and c == 'obstacle' else None
    return f'{name} ({hint})' if hint else name


def _named(target, near):
    """stop_fact2: 상자 번호 대신 객체탐지 이름 중심('a black chair 1.4 m ahead (the detector's name, …)')."""
    name = readable(target)
    return f"{'an' if name[:1] in 'aeiou' else 'a'} {name} {near} m ahead (the detector's name, which can be wrong; box 1 in the last frame)"


def stop_sentence(fact, target, last_ns=None, version='stop_fact'):
    """정지 사실 문장. fact: IPC block_context(stop 'deceleration'|'emergency'|None, direction 'front'|'rear'|None, distance_m, stop_ns) 또는 None.
    target: 번호 상자 1(앞길 안 가장 가까운 물체) 또는 None. last_ns: 끝 장 촬영 시각(멈춘 뒤 몇 초인지).
    version stop_fact2(12/28): 'the thing in box 1'을 객체탐지 이름 중심 문장으로(_named). 판단 갈래는 stop_fact와 같다."""
    known = fact is not None  # 정지 사실 없음(예전 IPC·path_block) = 앞길 막힘으로 멈춤
    fact = fact or {}
    how = STOP_HOW.get(fact.get('stop'), 'stopped')
    d, side = fact.get('distance_m'), fact.get('direction') if known else 'front'
    near = round(_xz(target)[1], 1) if target is not None else None
    if version == 'stop_fact2':
        if side == 'rear':
            cause = (f'because of something {d} m behind it' if d is not None else 'because of something behind it') + \
                ('. The cause is behind the robot and is not in the images. The things in the images did not stop it.'
                 ' In see, say the cause is behind the robot and cannot be seen. In situation, ask to check behind the robot')
        elif side is None:
            cause = 'because something came close to it. The sensors did not say where' + \
                (f'. The nearest detected thing is {_named(target, near)}' if target is not None else '')
        elif target is not None and (d is None or abs(d - near) <= CAUSE_MATCH_M):
            cause = f'because of {_named(target, near)}'
        elif d is not None:
            cause = f'because of something {d} m ahead' + (f'. The nearest detected thing is {_named(target, near)}' if target is not None else '')
        else:
            cause = 'because something is in the way ahead'
    elif side is None:  # 정지 신호는 왔는데 정지 거리 안의 라이다·카메라 값이 없음: 방향을 지어내지 않는다
        cause = 'because something came close to it. The sensors did not say where'
        if target is not None:
            cause += f'. The nearest detected thing ahead is in box 1, {near} m ahead. The detector calls it a {readable(target)}, which can be wrong'
    elif side == 'rear':
        # 12/23 3차(사용자 "뒤쪽 정지 문장만"): 예전 'If nothing ahead explains the stop…'은 앞 물체를 원인으로 볼 여지를 남겼다 →
        # 원인은 뒤에 있고 사진에 없다, 사진 속 물체는 원인 아님, see는 안 보인다·situation은 로봇 뒤 확인. 앞쪽 정지 글은 v3 그대로
        cause = (f'because of something {d} m behind it' if d is not None else 'because of something behind it') + \
            ('. The cause is behind the robot and is not in the images. The things in the images did not stop it.'
             ' In see, say the cause is behind the robot and cannot be seen. In situation, say to check behind the robot')
    elif target is not None and (d is None or abs(d - near) <= CAUSE_MATCH_M):
        # 12/23 평가 뒤 고침: 'the cart in box 1'처럼 이름을 참인 사실로 쓰면 이름이 틀린 장면에서 4B가 틀린 이름을 따라감(사진 따름 지금 판 4/7 → 2.5/7)
        cause = f'because of the thing in box 1, {near} m ahead. The detector calls it a {readable(target)}, which can be wrong'
    elif d is not None:
        cause = f'because of something {d} m ahead'
        if target is not None:
            cause += f'. The nearest detected thing ahead is in box 1, {near} m ahead. The detector calls it a {readable(target)}, which can be wrong'
    else:
        cause = 'because something is in the way ahead'
    text = f'The robot has already {how} {cause}.'
    stop_ns = fact.get('stop_ns')
    if stop_ns and last_ns:
        held = max(0., (last_ns - stop_ns) / 1e9)
        text += ' The last frame was taken when it stopped.' if held < .5 else f' It had been stopped for {held:.0f} s when the last frame was taken.'
    return text


def build_block_prompt(gap_s, marked, fact=None, last_ns=None, camera_k=None, scale=1., status='amr_strict4', category_hint=False, version='stop_fact'):
    """막힘 질문 새 판(stop_fact·stop_fact2). marked: pick()의 번호 순 목록, fact: stop_sentence의 정지 사실(없으면 '멈췄다'만). 그 밖은 build_prompt와 같다."""
    tail = BLOCK_TAIL2_TEMPLATE if version == 'stop_fact2' else BLOCK_TAIL_TEMPLATE
    text = HEAD + "Fact from the robot's sensors. It is true:\n" + stop_sentence(fact, marked[0] if marked else None, last_ns, version) + \
        '\nThe robot will not move until the way is free. Do not judge whether the way is blocked.\n\n'
    text += f'Images: 3 frames, oldest first, {gap_s} seconds apart. The first frames can be from before the robot stopped.\n'
    if marked:
        lines = []
        for n, o in enumerate(marked, 1):
            line = f'- box {n}: {readable(o, category_hint)}, {round(_xz(o)[1], 1)} m' + (' ahead' if n == 1 else '')
            if n == 1 and camera_k:
                w, h = size_m(o, camera_k, scale)
                line += f', about {w} m wide and {h} m tall'
            lines.append(line)
        text += ('In the last frame, numbered boxes show where objects are. The numbers only show where they are.\n'
                 "Object names from the robot's detector. They can be wrong:\n" + '\n'.join(lines) + '\n')
    else:
        text += 'No object was detected in the way ahead. It may be low, thin, glass or at the image edge.\n'
    return text + tail.replace('{STATUS}', STATUS_LINES[status])


def draw_marks(frame, marked):
    """끝 장(BGR, 전송 사진 픽셀)에 번호 상자를 그린 사본."""
    import cv2
    out = frame.copy()
    for n, o in enumerate(marked, 1):
        cx, cy, w, h = o['bbox']
        x1, y1, x2, y2 = (int(round(v)) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 40, 255), 3)
        cv2.rectangle(out, (x1, y1), (x1 + 22, y1 + 24), (40, 40, 255), -1)
        cv2.putText(out, str(n), (x1 + 5, y1 + 19), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
    return out


def parse(reply):
    """(답 dict 또는 None, 'ok'/'no_json'/'bad_json'/'missing_keys'/'bad_status')."""
    m = re.search(r'\{.*\}', reply, re.S)
    if not m:
        return None, 'no_json'
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return None, 'bad_json'
    if not isinstance(obj, dict) or not all(k in obj for k in KEYS):
        return obj if isinstance(obj, dict) else None, 'missing_keys'
    if obj['status'] not in STATUS:
        return obj, 'bad_status'
    return obj, 'ok'


STOP_WORDS = {'a', 'an', 'the', 'on', 'in', 'at', 'of', 'to', 'and', 'or', 'with', 'is', 'are', 'no', 'not', 'near', 'by',
              'floor', 'warehouse', 'aisle', 'ahead', 'movement', 'moving', 'still', 'motionless', 'cleared', 'left'}


def words(answer):
    """보이는 것·상황 문장의 내용 단어(소문자, 흔한 말 제외, 끝 s 제거)."""
    text = ' '.join(str((answer or {}).get(k, '')) for k in ('see', 'situation')).lower()
    return {w.rstrip('s') for w in re.findall(r'[a-z]+', text) if w not in STOP_WORDS and len(w) > 2}


def same_scene(a, b, min_overlap=.25):
    """두 답의 내용 단어가 min_overlap(자카드) 이상 겹치면 같은 이상으로 본다."""
    wa, wb = words(a), words(b)
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= min_overlap


class EventGate:
    """일정 간격으로 오는 판단에서 같은 이상은 이벤트를 한 번만 내보낸다.

    이상이 처음 나오면 보낸다. 보낸 뒤에는 정상이 clear_n번 연속 나오거나 repeat_s초가 지나거나,
    이상 내용(보이는 것·상황 문장)이 마지막으로 보낸 이벤트와 달라지면 다시 보낸다.
    판단 실패(답 없음)는 정상으로 세지 않는다.
    """
    def __init__(self, clear_n=3, repeat_s=60.):
        self.clear_n, self.repeat_s = clear_n, repeat_s
        self.active, self.sent_at, self.normals, self.sent_answer = False, None, 0, None

    def update(self, status, now, answer=None):
        """status: 'normal'/'abnormal'/None, answer: 모델 답 dict. 이벤트를 보낼 차례면 True."""
        if status == 'normal':
            self.normals += 1
            if self.active and self.normals >= self.clear_n:
                self.active = False
            return False
        if status != 'abnormal':
            return False
        self.normals = 0
        if self.active and now - self.sent_at < self.repeat_s and (answer is None or same_scene(answer, self.sent_answer)):
            return False
        self.active, self.sent_at, self.sent_answer = True, now, answer
        return True
