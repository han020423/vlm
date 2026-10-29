"""amr 인식 결과(/vlm_live/detections)를 VLM 입력용 짧은 영어 문장과 결과 JSON 항목으로 바꾼다.

ROS 메시지에 의존하지 않는다(dict 목록 입력). 박스 좌표는 VLM 전송 이미지 픽셀 기준이다.
문장은 고정 형식으로 만든다. 문장 형식을 바꾸면 결과의 object_context.text_sha256이 달라진다.
"""
import hashlib
import math

YOLO_WORDS = {'person': 'person', 'AMR': 'AMR', 'cart': 'cart', 'forklift': 'forklift', 'palletjack': 'pallet jack'}
CATEGORY_WORDS = {'transport_equipment': 'transport equipment', 'obstacle': 'obstacle', 'fixed_equipment': 'fixed equipment'}
MAX_OBJECTS = 6
CONTEXT_FIELDS = ('people', 'equipment', 'path')


def horizontal(center_x, width):
    """박스 중심이 이미지 가로 3등분 중 어디인지."""
    ratio = center_x / width if width else 0.5
    return 'left' if ratio < 1 / 3 else ('right' if ratio > 2 / 3 else 'center')


def distance_m(item):
    z = (item.get('position') or [None, None, None])[2]
    return z if isinstance(z, (int, float)) and math.isfinite(z) and z > 0 else None


def label_words(class_id, registry):
    if class_id in YOLO_WORDS:
        return YOLO_WORDS[class_id]
    if class_id.startswith('registered:'):
        name = class_id.split(':', 1)[1]
        info = registry.get(name, {})
        category = CATEGORY_WORDS.get(info.get('category'))
        description = info.get('description')
        detail = '; '.join(v for v in (category, description) if v)
        return f'registered object "{name}"' + (f' ({detail})' if detail else '')
    return 'unidentified obstacle'


def describe(objects, registry, image_width):
    """가까운 순 최대 MAX_OBJECTS개를 한 문장으로. objects가 빈 목록이면 '없음' 문장."""
    if not objects:
        return 'Depth and object detection found no obstacles in view.'
    ordered = sorted(objects, key=lambda o: (distance_m(o) is None, distance_m(o) or 0.0))[:MAX_OBJECTS]
    parts = []
    for o in ordered:
        d = distance_m(o)
        where = horizontal(o['bbox'][0], image_width) + (f' {d:.1f} m' if d is not None else '')
        parts.append(f'{where}: {label_words(o["class_id"], registry)}')
    return 'Depth and object detection found (may be incomplete): ' + '; '.join(parts) + '.'


def context_block(objects, registry, image_width, status):
    """질의 앞에 붙일 문장. status가 ok가 아니면 None(질의를 바꾸지 않음)."""
    if status != 'ok':
        return None
    return describe(objects, registry, image_width)


def result_entry(mode, status, queries, text, objects, gallery_version):
    """결과 JSON schema 2의 object_context 항목."""
    return dict(mode=mode, status=status, queries=list(queries), gallery_version=gallery_version,
                text=text, text_sha256=hashlib.sha256(text.encode()).hexdigest() if text else None,
                objects=[dict(id=o['id'], class_id=o['class_id'], score=o['score'], bbox=o['bbox'],
                              position=o.get('position')) for o in objects])
