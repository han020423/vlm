"""IPC 통합 화면 그리기(ROS 없음): Jetson 물체 박스·이름·거리, 깊이 겹쳐 보기, 물체 목록.

물체는 ipc_vlm.detections_json 형식: {id, class_id, score, bbox[중심x, 중심y, 폭, 높이], position[x, y, z]}.
좌표는 전송 영상(512) 기준이고 scale로 화면 크기에 맞춘다.
"""
from collections import deque
import math
from pathlib import Path
import time
import zlib

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_PATHS = ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
              '/usr/share/fonts/truetype/nanum/NanumGothic.ttf', 'C:/Windows/Fonts/malgun.ttf')
COLORS = dict(person=(0, 150, 255), registered=(200, 0, 220), obstacle=(255, 140, 0), other=(0, 180, 60))
KOREAN = {'person': '사람', 'obstacle': '장애물'}


class Rate:
    """최근 window초 동안의 초당 횟수. tick은 여러 스레드에서 불러도 된다(deque 추가는 원자적)."""
    def __init__(self, window=3.0):
        self.window, self.times = window, deque(maxlen=512)

    def tick(self):
        self.times.append(time.monotonic())

    def value(self):
        now = time.monotonic()
        recent = [t for t in list(self.times) if now - t <= self.window]
        return len(recent) / self.window


def load_font(size=14):
    """(글꼴, 한글 가능 여부). 한글 글꼴이 없으면 기본 글꼴과 영어 이름을 쓴다."""
    for path in FONT_PATHS:
        if Path(path).exists():
            return ImageFont.truetype(path, size), True
    return ImageFont.load_default(), False


def distance(obj):
    z = (obj.get('position') or [None, None, None])[2]
    return z if z is not None and math.isfinite(z) and z > 0 else None


def kind(class_id):
    if class_id in ('person', 'obstacle'):
        return class_id
    return 'registered' if str(class_id).startswith('registered:') else 'other'


def is_yolo(class_id, obj_id=None):
    """amr YOLO 박스(사람·차량 등)인지. 깊이 장애물(obstacle)과 등록 이름(registered:)이 아니면 YOLO다.
    obj_id를 주면 번호로도 가린다: amr YOLO 번호는 t<n>(추적)·f<n>(추적 전). 11/16부터 YOLO에도 등록 이름이
    붙으면 class_id가 registered:<이름>으로 바뀌므로 번호가 더 정확하다."""
    if obj_id is not None and str(obj_id)[:1] in ('t', 'f') and str(obj_id)[1:].isdigit():
        return True
    return kind(class_id) in ('person', 'other')


def rescale(objects, s):
    """박스·중심 좌표에 s를 곱한 사본(카메라 화소 → 전송 영상 좌표 등)."""
    return [dict(o, bbox=[v * s for v in o['bbox']]) for o in objects or []]


def label(class_id, korean=True):
    name = str(class_id).split(':', 1)[1] if str(class_id).startswith('registered:') else str(class_id)
    return KOREAN.get(name, name) if korean else name


def score_text(obj, korean=True):
    """상자 글씨 점수(11/17, amr 창과 같음): YOLO 검출 점수, 등록 이름 유사도, 등록 이름이 붙은 YOLO는 원래 종류·점수를 괄호로.
    깊이 장애물(obstacle)은 점수가 늘 1.0이라 쓰지 않는다."""
    score = obj.get('score')
    if score is None or str(obj.get('class_id')) == 'obstacle':
        return ''
    text = f' {score:.2f}'
    yolo = obj.get('yolo')
    if yolo and yolo[0] is not None:
        text += f' ({label(yolo[0], korean)} {float(yolo[1]):.2f})'
    return text


# amr 창과 같은 색·글씨(11/18 사용자 요청, amr_vision/preview.py). 색은 RGB(amr은 BGR이지만 아래 두 색은 같음).
AMR_YOLO, AMR_REGISTERED = (0, 230, 0), (255, 0, 255)
# 장애물 색(amr BGR → RGB). 11/20 사용자: 등록 이름 보라와 헷갈리는 분홍(200,130,255)은 뺐다.
AMR_PALETTE = [c[::-1] for c in ((255, 170, 90), (90, 150, 255), (80, 200, 240), (230, 220, 90),
                                 (150, 160, 255), (230, 230, 90), (60, 110, 230))]


def amr_kind(o):
    if is_yolo(o.get('class_id'), o.get('id')):
        return 'yolo'
    return 'registered' if str(o.get('class_id')).startswith('registered:') else 'obstacle'


def amr_colors(objects):
    """id → RGB(분할 색칠과 상자가 같은 색). 11/20 사용자 규칙: 등록 이름은 YOLO 물체라도 보라, 이름 없는 YOLO는 초록,
    장애물은 번호마다 고정된 팔레트 색(프레임마다 목록 순서가 바뀌어도 같은 물체는 같은 색)."""
    out = {}
    for o in objects:
        if str(o.get('class_id')).startswith('registered:'):
            out[o.get('id')] = AMR_REGISTERED
        elif amr_kind(o) == 'yolo':
            out[o.get('id')] = AMR_YOLO
        else:
            out[o.get('id')] = AMR_PALETTE[zlib.crc32(str(o.get('id')).encode()) % len(AMR_PALETTE)]
    return out


def amr_label(o, category=None):
    """amr 창 글씨(preview.entry_label과 같음). YOLO = "종류 점수 [(원래 YOLO 종류 점수)] ID:번호 거리",
    등록 이름 = "registered:<이름> 유사도 거리", 장애물 = 거리만. 거리는 원점에서 위치까지(m).
    category(11/20): 이름 없는 장애물의 2B 분류(item·structure·vehicle·person, 보류면 끝에 ?)를 거리 앞에 붙인다(VLM 창만)."""
    p = o.get('position') or []
    dist = math.sqrt(sum(v * v for v in p)) if len(p) == 3 and all(v is not None and math.isfinite(v) for v in p) else None
    k, name = amr_kind(o), ''
    if k == 'obstacle' and category:
        name = category
    if k != 'obstacle':
        name = f"{o.get('class_id')} {float(o.get('score') or 0.):.2f}"
        if k == 'yolo':
            yolo = o.get('yolo')
            if yolo and yolo[0] is not None:
                name += f' ({yolo[0]} {float(yolo[1]):.2f})'
            oid = str(o.get('id') or '')
            if oid[:1] == 't' and oid[1:].isdigit():
                name += f' ID:{oid[1:]}'
    return ' '.join(x for x in (name, f'{dist:.1f}m' if dist is not None else '') if x)


def amr_text(draw, x, y, text, color, font):
    """amr 창처럼 검은 바탕에 물체 색 글씨(상자 왼쪽 위)."""
    if not text:
        return
    y = max(0, y - 20)
    left, top, right, bottom = draw.textbbox((x + 3, y + 1), text, font=font)
    draw.rectangle([left - 3, top - 1, right + 3, bottom + 1], fill=(0, 0, 0))
    draw.text((x + 3, y + 1), text, fill=color, font=font)


# 이름만 보기(names_ko, 12/22 사용자: ACS 사진도 12/21에 바꾼 객체탐지 화면처럼). 규칙·표는 amr 화면과 같다
# (amr_detection amr_vision/display.py의 VOICE_NAMES·WHAT_KO·SCREEN_KO·UNKNOWN_KO를 그대로 옮김. 고칠 때는 두 곳을 같이 고친다).
STYLES = ('detail', 'names_ko')
VOICE_NAMES = {'kiosk': 'kiosk', 'black_chair': 'black chair', 'our_amr': 'another AMR', 'AMR': 'another AMR',
               'forklift': 'forklift', 'cart': 'cart', 'palletjack': 'pallet jack', 'person': 'person'}
WHAT_KO = {'person': '사람', 'kiosk': '키오스크', 'black chair': '검은 의자', 'another AMR': '다른 AMR', 'forklift': '지게차',
           'cart': '카트', 'pallet jack': '핸드 파렛트', 'chair': '의자', 'box': '상자', 'pallet': '파렛트', 'desk': '책상',
           'table': '탁자', 'rack': '선반', 'door': '문', 'obstacle': '장애물'}
UNKNOWN_KO = '물건'
SCREEN_KO = {'AMR': 'AMR', 'our_amr': 'AMR'}  # 화면·사진에서만 "AMR"(음성은 "다른 AMR")
BLOCK_KO, BLOCK_EN = '장애물', 'obstacle'    # 이름 없는 막은 물체


def object_name(class_id, yolo_class=None):
    """이름만 보기에 쓸 이름의 원래 값(영어). 등록 이름이 붙었으면 그 이름, 아니면 YOLO 종류. 이름 없는 장애물이면 None."""
    if not class_id or class_id == 'obstacle':
        return None
    class_id = str(class_id)
    if class_id.startswith('registered:'):
        return class_id.split(':', 1)[1] or yolo_class or None
    return class_id


def korean_name(name):
    """한글 이름: SCREEN_KO에 있으면 그것, 아니면 상태 안내와 같은 이름. 표에 없으면 '물건'."""
    return SCREEN_KO.get(name) or WHAT_KO.get(VOICE_NAMES.get(name, name), UNKNOWN_KO)


def entry_name(o):
    """물체(detections_json 형식)의 영어 이름 또는 None(이름 없는 깊이 장애물)."""
    return object_name(o.get('class_id'), (o.get('yolo') or [None])[0])


def is_named(o):
    """이름 있는 물체(YOLO 종류 또는 등록 이름)인지. 이름만 보기에서는 이것만 그린다."""
    return entry_name(o) is not None


def name_label(o, korean=True):
    """이름만 보기 글씨: 한글 이름만(신뢰도·거리·번호 없음). 한글 글꼴이 없으면(korean 거짓) 영어 이름만. 이름 없으면 빈 글씨."""
    name = entry_name(o)
    if name is None:
        return ''
    return korean_name(name) if korean else name


def name_text(image, draw, x, y, text, color, font):
    """검은 바탕에 물체 색 글씨를 상자 왼쪽 위 (x, y) 바로 위에 쓴다(amr 화면 display.TextPainter.label과 같은 자리).
    글꼴 크기와 무관하게 맞추고, 사진 밖으로 나가지 않게 당긴다."""
    if not text:
        return
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    pad = 3
    bw, bh = right - left + 2 * pad, bottom - top + 2 * pad
    bx, by = max(0, min(x, image.width - bw)), max(0, min(y - bh - 1, image.height - bh))
    draw.rectangle([bx, by, bx + bw - 1, by + bh - 1], fill=(0, 0, 0))
    draw.text((bx + pad - left, by + pad - top), text, fill=color, font=font)


def overlay_names(image, objects, scale2d=1., boxes3d=None, k=None, scale3d=1., font=None, korean=True, skip_labels=()):
    """이름만 보기(names_ko): 이름 있는 물체만 상자(3D 상자가 있으면 12모서리, 없으면 사각형) + 한글 이름만. 그린 수를 돌려준다.
    색은 화면과 같다(YOLO 초록, 등록 이름 보라). 3 m 밖 물체도 같은 굵기로 그린다. skip_labels: 글씨를 안 쓸 번호(막힘 상자가 대신 씀)."""
    draw = ImageDraw.Draw(image)
    shown = [o for o in objects or [] if is_named(o)]
    colors = amr_colors(shown)
    for o in shown:
        uv = box_corners(boxes3d[o['id']], k, scale3d) if boxes3d and k is not None and o.get('id') in boxes3d else None
        if uv is None:
            cx, cy, w, h = (v * scale2d for v in o['bbox'])
            draw.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], outline=colors[o.get('id')], width=2)
        else:
            for a, b in EDGES:
                draw.line([tuple(uv[a]), tuple(uv[b])], fill=colors[o.get('id')], width=2)
    # 글씨는 상자 선을 다 그린 뒤에(다른 물체 선에 가리지 않게), YOLO 글씨를 맨 위에. 3D 상자여도 글씨는 2D 상자 왼쪽 위(amr 화면과 같음).
    for o in sorted(shown, key=lambda o: is_yolo(o.get('class_id'), o.get('id'))):
        if o.get('id') in skip_labels:
            continue
        cx, cy, w, h = (v * scale2d for v in o['bbox'])
        name_text(image, draw, cx - w / 2, cy - h / 2, name_label(o, korean), colors[o.get('id')], font)
    return len(shown)


def overlay(image, objects, scale, names=True, far=False, near_m=3.0, font=None, korean=True, colors=None, cats=None):
    """PIL RGB 영상에 물체 박스를 그린다(제자리). far가 거짓이면 near_m 밖 박스는 그리지 않는다. 그린 수를 돌려준다.
    색·글씨는 amr 창과 같다(colors: amr_colors 결과, 없으면 이 목록으로 만듦)."""
    draw = ImageDraw.Draw(image)
    colors = colors or amr_colors(objects)
    count = 0
    for o in objects:
        d = distance(o)
        is_near = d is not None and d <= near_m
        # 거리를 모르는 YOLO 박스(사람 등)는 숨기지 않는다.
        if not far and d is not None and not is_near:
            continue
        cx, cy, w, h = (v * scale for v in o['bbox'])
        box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
        color = colors.get(o.get('id'), AMR_PALETTE[0])
        draw.rectangle(box, outline=color, width=2 if is_near or d is None else 1)
        count += 1
        if names:
            amr_text(draw, max(0, box[0]), max(0, box[1]), amr_label(o, (cats or {}).get(o.get('id'))), color, font)
    return count


SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float32)
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count('1') == 1]


def box_corners(box, k, scale=1.):
    """amr 3D 상자(중심, 회전 행렬(열 = 상자 축), 크기, 원본 광학 좌표 m) → 화면 화소 8점. 카메라 앞 0.2 m 안쪽 점이 있으면 None.
    amr 창(preview.box_corners_px)과 같은 계산."""
    center, rot, size = box
    corners = center + (SIGNS * (size / 2)) @ rot.T
    if (corners[:, 2] <= .2).any():
        return None
    return np.stack([corners[:, 0] * k[0] / corners[:, 2] + k[2], corners[:, 1] * k[4] / corners[:, 2] + k[5]], 1) * scale


def overlay3d(image, objects, boxes, k, scale3d, scale2d, names=True, far=False, near_m=3.0, font=None, korean=True, colors=None,
              cats=None):
    """3D 상자가 있는 물체는 12모서리로, 없는 물체(점 부족·너무 가까움)는 overlay처럼 사각형으로 그린다(11/18).
    objects bbox는 전송 영상 좌표(scale2d로 화면), 3D 상자는 원본 카메라 K 기준(scale3d로 화면)."""
    draw = ImageDraw.Draw(image)
    colors = colors or amr_colors(objects)
    flat, count = [], 0
    for o in objects:
        uv = box_corners(boxes[o['id']], k, scale3d) if boxes and o.get('id') in boxes else None
        if uv is None:
            flat.append(o)
            continue
        d = distance(o)
        is_near = d is not None and d <= near_m
        if not far and d is not None and not is_near:
            continue
        color = colors.get(o.get('id'), AMR_PALETTE[0])
        for a, b in EDGES:
            draw.line([tuple(uv[a]), tuple(uv[b])], fill=color, width=2 if is_near or d is None else 1)
        count += 1
        if names:
            # amr 창처럼 글씨는 2D 상자 왼쪽 위
            cx, cy, w, h = (v * scale2d for v in o['bbox'])
            amr_text(draw, max(0, cx - w / 2), max(0, cy - h / 2), amr_label(o, (cats or {}).get(o.get('id'))), color, font)
    return count + overlay(image, flat, scale2d, names=names, far=far, near_m=near_m, font=font, korean=korean, colors=colors, cats=cats)


def segment_blend(picture, grid, objects, far=False, near_m=3.0, alpha=.45, show=None):
    """amr 칸 번호 영상(값 v = objects[v-1], detections 순서)으로 물체 영역을 종류 색으로 반투명 칠한다(BGR 영상, 11/18).
    amr 창의 3D 분할 색칠과 같은 뜻(칸 4 px). far가 거짓이면 near_m 밖 물체는 칠하지 않는다.
    show(물체 → 참/거짓)를 주면 참인 물체만 칠한다(이름만 보기: is_named). objects는 칸 번호 순서라 미리 걸러서 넘기면 안 된다."""
    lut = np.zeros((len(objects) + 1, 3), np.uint8)
    use = np.zeros(len(objects) + 1, bool)
    colors = amr_colors(objects)  # 상자와 같은 색(RGB → BGR)
    for i, o in enumerate(objects, 1):
        d = distance(o)
        if (far or d is None or d <= near_m) and (show is None or show(o)):
            lut[i], use[i] = colors[o.get('id')][::-1], True
    # 색·칠할 곳은 작은 칸 영상(160×120)에서 만들고 화면 크기로만 키운다(큰 영상에서 번호 찾기를 하지 않아 빠름).
    cells = np.where(grid <= len(objects), grid, 0)
    h, w = picture.shape[:2]
    color = cv2.resize(lut[cells], (w, h), interpolation=cv2.INTER_NEAREST)
    mask = cv2.resize(use[cells].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    blended = cv2.addWeighted(picture, 1 - alpha, color, alpha, 0)
    return np.where(mask[..., None], blended, picture)


class Trails:
    """YOLO 추적 물체(id t<번호>)가 지나온 박스 중심선. amr 창과 같이 최근 30개 점을 쓴다."""
    def __init__(self, length=30, keep_s=2.0):
        self.length, self.keep_s, self.last_at = length, keep_s, None
        self.paths = {}  # id → dict(points, seen, kind)

    def update(self, objects, at):
        """at(결과 수신 시각)이 바뀔 때만 점을 더한다. 화면 갱신이 물체 결과보다 잦아서다."""
        if at == self.last_at:
            return
        self.last_at = at
        for o in objects or []:
            if track_tag(o):
                path = self.paths.setdefault(o['id'], dict(points=deque(maxlen=self.length), seen=at, kind=kind(o['class_id'])))
                path['points'].append((o['bbox'][0], o['bbox'][1]))
                path['seen'] = at
        for key in [k for k, p in self.paths.items() if at - p['seen'] > self.keep_s]:
            del self.paths[key]

    def draw(self, image, scale):
        draw = ImageDraw.Draw(image)
        for path in self.paths.values():
            if len(path['points']) >= 2:
                draw.line([(x * scale, y * scale) for x, y in path['points']], fill=COLORS[path['kind']], width=2)


# 화면 보기 단축키: 영문·한글 입력 상태 모두 받는다.
VIEW_KEYS = dict(b='boxes', n='names', w='region', p='path', d='depth', f='far', o='box3d', l='segment', t='trails', s='save', c='cats')
VIEW_KEYS.update({'ㅠ': 'boxes', 'ㅜ': 'names', 'ㅈ': 'region', 'ㅔ': 'path', 'ㅇ': 'depth', 'ㄹ': 'far', 'ㅐ': 'box3d', 'ㅣ': 'segment',
                  'ㅅ': 'trails', 'ㄴ': 'save', 'ㅊ': 'cats'})


def view_key(char):
    """눌린 글자 → 보기 항목 이름. 해당 없으면 None."""
    return VIEW_KEYS.get((char or '').lower())


def track_tag(obj):
    """YOLO 추적 번호 표시. amr id가 t<번호>일 때만(f<순번>은 아직 추적 전, d·o는 물체 번호)."""
    oid = str(obj.get('id') or '')
    return f' #{oid[1:]}' if oid[:1] == 't' and oid[1:].isdigit() else ''


def direction(center_x, width):
    ratio = center_x / width if width else 0.5
    return '왼쪽' if ratio < 1 / 3 else ('오른쪽' if ratio > 2 / 3 else '가운데')


def object_rows(objects, image_width=512, limit=8, categories=None):
    """오른쪽 패널용 문장 목록(가까운 순, 거리 모르면 뒤로)과 전체 수. categories: id → 2B 분류 글자(이름 없는 물체에 괄호로)."""
    ordered = sorted(objects, key=lambda o: (distance(o) is None, distance(o) or 0.0))
    rows = []
    for o in ordered[:limit]:
        d = distance(o)
        cat = (categories or {}).get(o.get('id'))
        name = label(o['class_id']) + (f'({cat})' if cat and kind(o['class_id']) == 'obstacle' else '')
        rows.append(f"{name}{score_text(o)}{track_tag(o)}  {f'{d:.1f}m' if d is not None else '거리 없음'}  {direction(o['bbox'][0], image_width)}")
    return rows, len(objects)


def quat_matrix(x, y, z, w):
    """쿼터니언 → 회전 행렬(열 = 상자 x·y·z축의 광학 좌표). amr 벽 bbox.center.orientation은 상자 → 광학 회전."""
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float32)


def wall_boxes(msg):
    """amr 벽 Detection3DArray → [(중심, 회전 행렬, 크기)]."""
    out = []
    for d in msg.detections:
        b, q = d.bbox, d.bbox.center.orientation
        out.append((np.array([b.center.position.x, b.center.position.y, b.center.position.z], np.float32),
                    quat_matrix(q.x, q.y, q.z, q.w), np.array([b.size.x, b.size.y, b.size.z], np.float32)))
    return out


def region_masks(depth_mm, plane, walls, step=4, floor_m=0.05, wall_margin_m=0.05):
    """깊이와 amr 바닥 평면·벽 상자로 바닥·벽 영역을 칸(step 화소) 단위로 구한다. (바닥, 벽) 불 배열."""
    k = np.asarray(plane['camera_k'], np.float32)
    ratio = depth_mm.shape[1] / float(plane['image_width'])
    fx, fy, cx, cy = k[0] * ratio, k[4] * ratio, k[2] * ratio, k[5] * ratio
    z = depth_mm[step // 2::step, step // 2::step].astype(np.float32) / 1000.0
    v, u = np.mgrid[0:z.shape[0], 0:z.shape[1]].astype(np.float32) * step + step // 2
    x, y = (u - cx) * z / fx, (v - cy) * z / fy
    n = np.asarray(plane['normal'], np.float32)
    height = n[0] * x + n[1] * y + n[2] * z + float(plane['d'])
    valid = z > 0
    wall = np.zeros(z.shape, bool)
    if walls:
        points = np.stack([x, y, z], -1)
        for center, rotation, size in walls:
            wall |= (np.abs((points - center) @ rotation) <= size / 2 + wall_margin_m).all(-1)
        wall &= valid
    return valid & (np.abs(height) <= floor_m) & ~wall, wall


def region_blend(picture, floor, wall, alpha=0.3):
    """BGR 화면에 바닥(초록)·벽(파랑) 영역을 반투명으로 칠한다."""
    # 색·칠할 곳은 칸 크기(바닥·벽 마스크 크기)에서 만들고 화면 크기로만 키운다(11/18: 14 ms → 약 3 ms).
    h, w = picture.shape[:2]
    color = np.zeros(floor.shape + (3,), np.uint8)
    color[floor] = (60, 200, 60)
    color[wall] = (230, 120, 30)
    mask = cv2.resize((floor | wall).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    if not mask.any():
        return picture
    color = cv2.resize(color, (w, h), interpolation=cv2.INTER_NEAREST)
    return np.where(mask[..., None], cv2.addWeighted(picture, 1 - alpha, color, alpha, 0), picture)


def depth_blend(picture, depth_mm, max_m=5.0, alpha=0.45):
    """BGR 화면에 깊이(mm)를 색으로 겹친다. 깊이 없는 곳은 원래 영상 그대로."""
    h, w = picture.shape[:2]
    d = cv2.resize(depth_mm, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 1000.0
    valid = d > 0
    level = (np.clip(d / max_m, 0, 1) * 255).astype(np.uint8)
    color = cv2.applyColorMap(255 - level, cv2.COLORMAP_JET)
    out = picture.copy()
    out[valid] = (alpha * color[valid] + (1 - alpha) * picture[valid]).astype(np.uint8)
    return out


def block_text(item):
    """막힘 상태 한 줄(화면 글자 패널). amr 판정(caution/blocked, 11/13)."""
    state = {'caution': '주의', 'blocked': '막힘'}.get(item.get('state'))
    if state is None:
        return '없음'
    near = item.get('nearest_m')
    names = ', '.join(str(o.get('class_id') or o['id']).replace('registered:', '') for o in item.get('objects') or [])
    text = f"{state} {item.get('held_s', 0):.1f}초 · 앞 {near:.2f} m" if near is not None else f"{state} {item.get('held_s', 0):.1f}초"
    text += f" · 틈 {item.get('widest_gap_m', 0):.2f} m" + (' · 사각 유지' if item.get('blind_hold') else '') + (' · 벽' if item.get('wall') else '')
    return text + (f' ({names})' if names else '')


def block_ids(item):
    """막은 물체 번호와 그 원래 물체 번호(나눈 물체 'o5-1'이면 'o5'도). 상자(bbox)가 있는 것만."""
    ids = {o.get('id') for o in (item or {}).get('objects') or [] if o.get('bbox')}
    return ids | {str(i).split('-')[0] for i in ids}


def block_name(o, by_id=None, korean=True):
    """이름만 보기에서 막힘 상자에 쓸 글씨: 막은 물체의 한글 이름, 이름이 없으면 '장애물'(한글 글꼴이 없으면 영어 이름 / obstacle).
    막은 물체 설명에 이름이 없으면 같은 번호의 amr 결과(by_id: 번호 → 물체) 이름을 쓴다."""
    same = (by_id or {}).get(o.get('id')) or (by_id or {}).get(str(o.get('id')).split('-')[0]) or {}
    return name_label(o, korean) or name_label(same, korean) or (BLOCK_KO if korean else BLOCK_EN)


def block_box(image, item, scale, font=None, name_only=False, korean=True, by_id=None):
    """막힘 대상 상자. 주의 노랑, 막힘 빨강. 막은 물체(objects)마다.
    name_only(이름만 보기, 12/22): 글씨를 "막힘 N초" 대신 막은 물체의 한글 이름만(이름 없으면 "장애물"), 검은 바탕에 상자 색으로 쓴다."""
    color = (255, 40, 40) if item.get('state') == 'blocked' else (255, 200, 0)
    label = {'caution': '주의 '}.get(item.get('state'), '막힘 ') + f"{item.get('held_s', 0):.0f}초"
    draw = ImageDraw.Draw(image)
    for o in [o for o in item.get('objects') or [] if o.get('bbox')]:
        x, y, w, h = (v * scale for v in o['bbox'])
        draw.rectangle([x - w / 2, y - h / 2, x + w / 2, y + h / 2], outline=color, width=5)
        if name_only:
            name_text(image, draw, x - w / 2, y - h / 2, block_name(o, by_id, korean), color, font)
        else:
            draw.text((x - w / 2 + 6, max(0, y - h / 2 - 24)), label, fill=color, font=font)


def render_scene(picture, objects=None, scale2d=1., font=None, korean=True, names=True, far=False, segment=True, box3d=True,
                 seg_objects=None, grid=None, boxes3d=None, k=None, scale3d=1., cats=None, depth_objects=None, trails=None,
                 block_item=None, block_scale=None, style='detail'):
    """IPC 화면 영상 위 그림(11/20): 분할 색칠 → 지나온 선 → 깊이 물체 상자 → amr 상자(3D 또는 사각형, 이름·2B 글씨) → 막힘 상자.
    화면(show_window)과 ACS 후처리 사진이 같이 쓴다. picture는 BGR(바닥·벽·깊이·통로는 부르는 쪽이 먼저 칠함, ACS 사진은 안 칠함).
    objects: 화면 좌표로 쓸 amr 상자(bbox는 scale2d를 곱하면 picture 화소), seg_objects: 칸 번호(grid)와 같은 순서의 amr 결과.
    boxes3d·k: amr 3D 상자와 원본 카메라 K(scale3d로 picture 화소). block_item: block_box 입력(scale은 block_scale, 기본 scale2d).
    style(12/22): detail(기본, IPC 화면 그대로) / names_ko(ACS 사진, 12/21 객체탐지 화면 규칙: 이름 있는 물체만 색칠·상자 + 한글 이름만.
    이름 없는 깊이 장애물, 점수·거리·번호·영어·2B 분류(cats)·지나온 선은 그리지 않고, 막힘 상자 글씨는 막은 물체 이름만).
    돌려줌: PIL RGB 영상."""
    if style not in STYLES:
        raise ValueError(f"style은 {'/'.join(STYLES)}만 지원합니다: {style}")
    if style == 'names_ko':
        if segment and grid is not None and seg_objects:
            picture = segment_blend(picture, grid, seg_objects, far=True, show=is_named)
        image = Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
        skip = block_ids(block_item)  # 막은 물체 이름은 막힘 상자가 쓴다(같은 이름을 두 번 겹쳐 쓰지 않게)
        overlay_names(image, depth_objects, scale2d, font=font, korean=korean, skip_labels=skip)
        overlay_names(image, objects, scale2d, boxes3d if box3d else None, k, scale3d, font=font, korean=korean, skip_labels=skip)
        if block_item:
            block_box(image, block_item, scale2d if block_scale is None else block_scale, font=font, name_only=True, korean=korean,
                      by_id={o.get('id'): o for o in list(depth_objects or []) + list(objects or [])})
        return image
    if segment and grid is not None and seg_objects:
        picture = segment_blend(picture, grid, seg_objects, far=far)
    image = Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
    if trails is not None:
        trails.draw(image, scale2d)
    if depth_objects:
        overlay(image, depth_objects, scale2d, names=names, far=far, font=font, korean=korean, cats=cats)
    if objects and box3d and boxes3d and k is not None:
        overlay3d(image, objects, boxes3d, k, scale3d, scale2d, names=names, far=far, font=font, korean=korean, cats=cats)
    elif objects:
        overlay(image, objects, scale2d, names=names, far=far, font=font, korean=korean, cats=cats)
    if block_item:
        block_box(image, block_item, scale2d if block_scale is None else block_scale, font=font)
    return image
