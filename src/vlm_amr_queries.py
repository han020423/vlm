"""AMR 운영용 VLM 질의 v1 (reports/vlm_prompt_config_v1_2026-10-26.md).

A1은 path512_v2 경로 질의를 그대로 쓴다(src.fast_queries.query_settings('path512_v2')).
B2의 {POS}는 amr 탐지 박스·깊이로 만든 위치 문구다(position_phrase).
실행 범위(2026-10-26 사용자 승인): A1 + C1 + B2(가장 가까운 사람 1명). B1은 보류라 실행하지 않는다.
vlm_path(2026-11-05 사용자 지시): A1과, 물체 결과가 있으면 이름 없는 가까운 물체의 카테고리를 묻는다. 사람·장비는 amr·물체 노드 결과를 쓴다.
  ask_path=False(2026-11-12 사용자 지시 '경로 빼봐', launch path_question:=off)면 A1을 묻지 않고 path는 None이다. 막힘은 깊이 막힘(D)이 본다.
  memory(CategoryMemory, 11/13, launch category_once:=on)가 있으면 추적 번호마다 분류를 한 번만 묻는다.
v2(2026-10-27 사용자 승인): A1 + P(통로를 칠한 사진으로 경로 안 사람 yes/no). 바닥 위험물(C1)은 보류라 넣지 않는다.
"""
import hashlib
import math
import time

QUERY_SET = 'vlm_amr_v1'
QUERY_SET_PATH = 'vlm_path'
PATH_MODE = 'path512_v2'

C1 = """Look at the floor in the passage ahead.
Is there liquid, debris, a cable, a hose or fallen goods lying on it?
Do not count floor markings, shadows or reflections.
Return ONLY one word:
yes: such an item is visible on the passage floor.
no: the passage floor is visible and no such item is on it.
unknown: the passage floor itself cannot be seen.
No explanation."""

# in_path 정의는 2026-10-26 수정안(보고서 9·10장: 40장 35→37, 새 기록 33장 5→14).
B2 = """Look at the person {POS}.
Where is the person relative to the floor passage the camera is facing?
Return ONLY one word:
in_path: the person stands on the open floor straight ahead of the camera.
beside: the person is at the edge of the passage, outside it but within a step.
away: the person is clearly outside the passage.
Judge position only. Do not guess movement or intent. No explanation."""

B1 = """Look at the object {POS}.
What is it? Answer with ONE common English noun.
Use only visible evidence. No other words."""

# v2 경로 안 사람(P): 사진에 진행 통로(src.corridor, 폭 1.5m × 앞 0.3~4m)를 초록으로 칠해 묻는다.
# 2026-10-27 141장(범위 B 정답) 81%, 출력 보정 없음(보고서 18-1절, 평가 이름 MIXXB).
PERSON_PATH = """The green area on the floor is the robot's travel path: the floor strip straight ahead of the camera, about 1.5 m wide and up to about 4 m ahead.
In the image, this strip starts at the bottom of the image and narrows toward the image center.
People in the background beyond the far end of the green area are outside the path.
Is any person standing inside the green area?
Return ONLY one word:
yes: at least one person's feet are inside the green area.
no: no person's feet are inside the green area.
Judge position only. No explanation."""

GUIDES = {'C1': ('regex', '(yes|no|unknown)'), 'B2': ('regex', '(in_path|beside|away)'), 'B1': ('regex', '[a-z]{2,20}'),
          'P': ('regex', '(yes|no)')}
QUERY_SET_V2 = 'vlm_amr_v2'
FLOOR_HAZARD = ('yes', 'no', 'unknown')
PERSON_POSITION = ('in_path', 'beside', 'away')
# person.status: ok(B2 실행) / no_person(amr 결과에 사람 없음) / unavailable(amr 결과 미수신)
PERSON_STATUS = ('ok', 'no_person', 'unavailable')


def position_phrase(center_x, image_width, distance_m=None):
    """박스 가로 중심의 3등분 위치 + 0.5m 단위 거리. 거리가 없으면 위치만."""
    ratio = center_x / image_width if image_width else 0.5
    side = 'left' if ratio < 1 / 3 else ('right' if ratio > 2 / 3 else 'center')
    words = f'at the {side} of the image'
    if isinstance(distance_m, (int, float)) and math.isfinite(distance_m) and distance_m > 0:
        words += f', about {max(0.5, round(distance_m * 2) / 2):.1f} m away'
    return words


def _distance(obj):
    z = (obj.get('position') or [None, None, None])[2]
    return z if isinstance(z, (int, float)) and math.isfinite(z) and z > 0 else None


def choose_person(objects):
    """amr 사람 박스 중 가장 가까운 1명. 거리가 없으면 큰 박스(가까울 가능성) 순."""
    persons = [o for o in objects or [] if o.get('class_id') == 'person']
    if not persons:
        return None
    return sorted(persons, key=lambda o: (_distance(o) is None, _distance(o) or 0.0,
                                          -(o['bbox'][2] * o['bbox'][3])))[0]


def infer_v1(model, sampling_params, uri, objects, detections_status, image_width):
    """한 프레임에 A1·C1, 사람이 있으면 B2를 묻는다.

    objects: IPC가 전송 이미지 픽셀로 바꾼 amr 박스 목록(bbox=[중심x, 중심y, 폭, 높이], position=[x,y,z] m).
    반환: (amr_queries 결과 항목, 질의 원문 기록 목록)
    """
    from src.fast_queries import query_settings, query_policy, word_token_id
    calls = []

    def ask(query, prompt, guide, word_bias=None):
        tick = time.perf_counter()
        bias = {word_token_id(str(model.bundle_dir), w): v for w, v in (word_bias or {}).items()}
        options = {'logit_bias': bias} if bias else {}
        reply = model.chat([{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': uri}}, {'type': 'text', 'text': prompt}]}],
            sampling_params(max_tokens=8, temperature=0, top_k=-1, seed=1, reuse_context=False,
                            guided_decoding=guide, **options))
        calls.append({'query': query, 'response': reply.text, 'finish_reason': reply.finish_reason,
                      'generated_tokens': len(reply.token_ids), 'prompt_tokens': reply.prompt_tokens,
                      'word_bias': word_bias or {}, 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                      'inference_ms': (time.perf_counter() - tick) * 1000})
        if reply.finish_reason != 'stop':
            raise ValueError(f'{query} 응답이 정상 종료되지 않았습니다: {reply.finish_reason}')
        return reply.text

    _, a1_prompt, a1_labels = [q for q in query_settings(PATH_MODE) if q[0] == 'path'][0]
    a1 = ask('A1', a1_prompt, ('regex', '(' + '|'.join(a1_labels) + ')'),
             query_policy(PATH_MODE)['word_biases'].get('path'))
    if a1 not in a1_labels:
        raise ValueError('A1 응답이 허용 단어가 아닙니다: ' + repr(a1))
    c1 = ask('C1', C1, GUIDES['C1'])
    if c1 not in FLOOR_HAZARD:
        raise ValueError('C1 응답이 허용 단어가 아닙니다: ' + repr(c1))
    target = choose_person(objects) if detections_status == 'ok' else None
    if detections_status != 'ok':
        person = {'status': 'unavailable'}
    elif target is None:
        person = {'status': 'no_person'}
    else:
        pos = position_phrase(target['bbox'][0], image_width, _distance(target))
        b2 = ask('B2', B2.replace('{POS}', pos), GUIDES['B2'])
        if b2 not in PERSON_POSITION:
            raise ValueError('B2 응답이 허용 단어가 아닙니다: ' + repr(b2))
        person = {'status': 'ok', 'answer': b2, 'target_id': target.get('id'), 'position_phrase': pos,
                  'distance_m': _distance(target)}
    entry = {'query_set': QUERY_SET, 'path': a1_labels[a1], 'floor_hazard': c1, 'person': person,
             'detections_status': detections_status,
             'persons_detected': sum(o.get('class_id') == 'person' for o in objects or [])}
    return entry, calls


def _ask(model, sampling_params, calls, query, uri, prompt, guide, word_bias=None):
    from src.fast_queries import word_token_id
    tick = time.perf_counter()
    bias = {word_token_id(str(model.bundle_dir), w): v for w, v in (word_bias or {}).items()}
    options = {'logit_bias': bias} if bias else {}
    reply = model.chat([{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': uri}}, {'type': 'text', 'text': prompt}]}],
        sampling_params(max_tokens=8, temperature=0, top_k=-1, seed=1, reuse_context=False,
                        guided_decoding=guide, **options))
    calls.append({'query': query, 'response': reply.text, 'finish_reason': reply.finish_reason,
                  'generated_tokens': len(reply.token_ids), 'prompt_tokens': reply.prompt_tokens,
                  'word_bias': word_bias or {}, 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                  'image_uri_sha256': hashlib.sha256(uri.encode()).hexdigest(),
                  'inference_ms': (time.perf_counter() - tick) * 1000})
    if reply.finish_reason != 'stop':
        raise ValueError(f'{query} 응답이 정상 종료되지 않았습니다: {reply.finish_reason}')
    return reply.text


def corridor_png(frame, floor):
    """512px 프레임(BGR)에 진행 통로를 칠한 PNG 바이트. floor: floor_plane 메시지(dict)."""
    import cv2
    from src.corridor import corridor_polygon, draw_corridor
    poly = corridor_polygon(floor['camera_k'], floor)
    over = draw_corridor(frame, poly, frame.shape[1] / float(floor['image_width']))
    ok, encoded = cv2.imencode('.png', over, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError('통로 그림 PNG 인코딩 실패')
    return encoded.tobytes()


# 이름 없는 물체 잘라낸 사진 질문(2026-11-05 시험 D_veh2: results/vlm_crop_kind_20261105, results/vlm_crop_1104_20261105). 답은 카테고리 하나.
# 11/10: item 줄에 'including their legs, stands and frames' 추가(책상 다리·거치대를 structure로 답하던 것). 11/04 확인용 242→254/290,
# 11/10 102/122 그대로(evaluation/run_crop_prompt_1110.py, results/b2_prompt_20261110).
NAME_WORDS = ('person', 'vehicle', 'item', 'structure')
NAME_PROMPT = """Look at the object in the center of this image.
What kind of thing is it? Choose ONE word:
person: a person or part of a person, such as legs, arms, hands or clothing.
vehicle: a mobile robot (AMR), forklift, cart or other machine on wheels.
item: boxes, pallets, racks, desks, chairs, monitors, machines or anything else placed in the space, including their legs, stands and frames.
structure: part of the building, such as a wall, door, pillar or fence.
{FACTS}Use only visible evidence. No other words."""
NAME_GUIDE = ('regex', '(' + '|'.join(NAME_WORDS) + ')')
NAME_MAX_M, NAME_MIN_PX, NAME_LIMIT, NAME_PAD = 3.0, 32, 3, .2


class CategoryMemory:
    """IPC 추적 번호별 2B 분류 기억(2026-11-13 사용자 지시 '물체 번호당 한 번만 묻기', launch category_once:=on).
    처음 asks번 답의 다수결(같은 수면 먼저 나온 답)로 정하고 다시 묻지 않는다. forget_s초 동안 안 보인 번호는 잊는다
    (amr을 다시 켜 번호를 처음부터 다시 써도 섞이지 않게). 나눈 조각(o12-1)과 추적 번호가 아닌 것(d·f 등)은 매번 묻는다.
    근거: 11/12 17:20 실시간 기록 2B 분류 735번 → 1번만 묻기 166번, 번호별 다수결과 같음 162/166."""
    def __init__(self, asks=1, forget_s=10., agree=None):
        # asks: 최대로 묻는 횟수, agree: 같은 답이 이만큼 모이면 일찍 정한다(기본 asks). 예: asks 3·agree 2 = 두 번 같으면 끝, 다르면 3번째로 다수결.
        self.asks, self.forget_s = max(1, int(asks)), float(forget_s)
        self.agree = max(1, min(self.asks, int(agree or self.asks)))
        self.answers, self.seen = {}, {}

    @staticmethod
    def stable(obj_id):
        s = str(obj_id)
        return s[:1] == 'o' and s[1:].isdigit()

    def decided(self, obj_id, stamp_ns):
        """정해진 분류 또는 None. 본 시각을 남기고 오래 안 보인 번호를 지운다."""
        for key in [k for k, t in self.seen.items() if (stamp_ns - t) / 1e9 > self.forget_s]:
            self.seen.pop(key, None)
            self.answers.pop(key, None)
        if not self.stable(obj_id):
            return None
        self.seen[obj_id] = stamp_ns
        got = self.answers.get(obj_id, [])
        best = max(got, key=lambda word: (got.count(word), -got.index(word))) if got else None
        if best is None or (len(got) < self.asks and got.count(best) < self.agree):
            return None
        return best

    def add(self, obj_id, word, stamp_ns):
        if self.stable(obj_id):
            self.answers.setdefault(obj_id, []).append(word)
            self.seen[obj_id] = stamp_ns


def name_targets(objects):
    """이름 없는 물체(class obstacle) 중 NAME_MAX_M 이내, 박스 짧은 변 NAME_MIN_PX 이상을 가까운 순으로 NAME_LIMIT개."""
    near = []
    for o in objects or []:
        d = _distance(o)
        if o.get('class_id') == 'obstacle' and d is not None and d <= NAME_MAX_M and min(o['bbox'][2], o['bbox'][3]) >= NAME_MIN_PX:
            near.append((d, o))
    return [o for _, o in sorted(near, key=lambda item: item[0])[:NAME_LIMIT]]


def object_facts(obj, floor, width, height):
    """박스와 거리·바닥 평면으로 만든 깊이 사실 한 줄. 바닥 정보가 없으면 None. width·height는 전송 사진 크기."""
    from src.corridor import valid_plane
    if floor is None or not valid_plane(floor):
        return None
    k, n, d = floor['camera_k'], floor['normal'], float(floor['d'])
    s = float(floor['image_width']) / width
    z = _distance(obj)
    cx, cy, w, h = obj['bbox']
    x = (cx * s - k[2]) * z / k[0]
    above = lambda v: n[0] * x + n[1] * (v - k[5]) * z / k[4] + n[2] * z + d
    h0, h1 = above((cy + h / 2) * s), above((cy - h / 2) * s)
    edge = cx - w / 2 <= 2 or cx + w / 2 >= width - 2 or cy - h / 2 <= 2 or cy + h / 2 >= height - 2
    return (f'Depth sensor: about {z:.1f} m ahead, from {max(0., h0):.2f} to {max(0., h1):.2f} m above the floor, about {w * s * z / k[0]:.1f} m wide'
            + (', touching the floor' if h0 < .08 else ', not touching the floor') + (', cut off at the image edge' if edge else '') + '.')


def crop_png(frame, bbox):
    """박스 둘레에 NAME_PAD 여유를 두고 자른 PNG 바이트(크기는 바꾸지 않음)."""
    import cv2
    h, w = frame.shape[:2]
    cx, cy, bw, bh = bbox
    x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
    px, py = bw * NAME_PAD, bh * NAME_PAD
    ok, encoded = cv2.imencode('.png', frame[max(0, int(round(y1 - py))):min(h, int(round(y2 + py))),
                                             max(0, int(round(x1 - px))):min(w, int(round(x2 + px)))], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError('물체 사진 PNG 인코딩 실패')
    return encoded.tobytes()


def infer_path(model, sampling_params, uri, frame=None, objects=None, status='off', floor=None, ask_path=True, memory=None, stamp_ns=0):
    """한 프레임에 A1(경로)을 묻고(ask_path), 물체 결과가 있으면 이름 없는 가까운 물체 이름을 묻는다.
    memory(CategoryMemory)가 있으면 분류가 정해진 추적 번호는 묻지 않고 기억한 분류를 넣는다(asked=False). stamp_ns는 프레임 시각.

    A1 프롬프트·보정은 path512_v2 경로 질의와 같다. status는 물체 결과 상태(ok/unavailable/off).
    반환: (amr_queries 결과 항목, 질의 기록).
    """
    import base64
    from src.fast_queries import query_settings, query_policy
    calls = []
    path = None
    if ask_path:
        _, a1_prompt, a1_labels = [q for q in query_settings(PATH_MODE) if q[0] == 'path'][0]
        a1 = _ask(model, sampling_params, calls, 'A1', uri, a1_prompt, ('regex', '(' + '|'.join(a1_labels) + ')'),
                  query_policy(PATH_MODE)['word_biases'].get('path'))
        if a1 not in a1_labels:
            raise ValueError('A1 응답이 허용 단어가 아닙니다: ' + repr(a1))
        path = a1_labels[a1]
    entry = {'query_set': QUERY_SET_PATH, 'path': path, 'objects_status': status, 'named': []}
    if status == 'ok':
        h, w = frame.shape[:2]
        for o in name_targets(objects):
            facts = object_facts(o, floor, w, h)
            word = memory.decided(o['id'], stamp_ns) if memory is not None else None
            asked = word is None
            if asked:
                prompt = NAME_PROMPT.replace('{FACTS}', facts + '\n' if facts else '')
                png = crop_png(frame, o['bbox'])
                word = _ask(model, sampling_params, calls, 'NAME', 'data:image/png;base64,' + base64.b64encode(png).decode(), prompt, NAME_GUIDE)
                if word not in NAME_WORDS:
                    raise ValueError('카테고리 응답이 허용 단어가 아닙니다: ' + repr(word))
                if memory is not None:
                    memory.add(o['id'], word, stamp_ns)
            entry['named'].append({'id': o['id'], 'category': word, 'distance_m': round(_distance(o), 2), 'bbox': o['bbox'], 'facts': facts,
                                   'asked': asked})
    return entry, calls


def infer_v2(model, sampling_params, uri, frame, floor):
    """한 프레임에 A1(경로, 원본 사진)과 P(경로 안 사람, 통로를 칠한 사진)를 묻는다.

    floor: 최신 바닥 평면 메시지(dict) 또는 None(amr 바닥 정보 없음 → P를 묻지 않음).
    반환: (amr_queries 결과 항목, 질의 원문 기록 목록)
    """
    import base64
    from src.fast_queries import query_settings, query_policy
    from src.corridor import valid_plane
    calls = []
    _, a1_prompt, a1_labels = [q for q in query_settings(PATH_MODE) if q[0] == 'path'][0]
    a1 = _ask(model, sampling_params, calls, 'A1', uri, a1_prompt, ('regex', '(' + '|'.join(a1_labels) + ')'),
              query_policy(PATH_MODE)['word_biases'].get('path'))
    if a1 not in a1_labels:
        raise ValueError('A1 응답이 허용 단어가 아닙니다: ' + repr(a1))
    if floor is None or not valid_plane(floor):
        person = {'status': 'unavailable'}
    else:
        png = corridor_png(frame, floor)
        p = _ask(model, sampling_params, calls, 'P', 'data:image/png;base64,' + base64.b64encode(png).decode(),
                 PERSON_PATH, GUIDES['P'])
        if p not in ('yes', 'no'):
            raise ValueError('P 응답이 허용 단어가 아닙니다: ' + repr(p))
        person = {'status': 'ok', 'in_path': p, 'floor_source': floor.get('source'),
                  'floor_stamp_ns': floor.get('stamp_ns'), 'corridor_png_sha256': hashlib.sha256(png).hexdigest()}
    entry = {'query_set': QUERY_SET_V2, 'path': a1_labels[a1], 'person_in_path': person}
    return entry, calls


def response_text(entry):
    """로그·GUI용 한 줄 요약."""
    if entry['query_set'] == QUERY_SET_PATH:
        categories = ','.join(n['category'] for n in entry.get('named', []))
        return f"path={entry['path'] or 'off'}" + (f';categories={categories}' if categories else '')
    if entry['query_set'] == QUERY_SET_V2:
        p = entry['person_in_path']
        return f"path={entry['path']};person_in_path={p['in_path'] if p['status'] == 'ok' else p['status']}"
    person = entry['person']
    who = person['answer'] if person['status'] == 'ok' else person['status']
    return f"path={entry['path']};floor={entry['floor_hazard']};person={who}"
