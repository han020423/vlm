"""막힘 원인 분석 v2 입력: 객체탐지·깊이 결과를 최대한 넘긴다(시험용 초안, 사용자 확인 전).

막힘 여부는 프로그램(깊이: 통로 안 탐지 물체 있음)이 정하고, 모델에는 원인·옆 틈·요약만 묻는다.
넘기는 것: 통로 안 물체(번호 박스) — 종류 근거(등록 물체=외형 비교로 확인, YOLO 종류, 깊이만), 거리, 좌중우,
바닥 위 높이 범위 / 벽(파란 박스) — 옆벽·앞벽, 거리 범위. 등록 물체는 amr 기준값을 넘은 것(class_id registered:*)만.
"""
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REGISTRY = json.loads((ROOT / 'data/registry_photos_20261023/objects.json').read_text(encoding='utf-8'))
YOLO_WORDS = {'person': 'a person', 'AMR': 'a mobile robot (AMR)', 'cart': 'a cart', 'forklift': 'a forklift', 'palletjack': 'a pallet jack'}

PROMPT_V2 = """You are looking at the view of a mobile robot in an indoor facility.
The green area on the floor is the robot's travel path: about 1.5 m wide and up to about 4 m ahead of the camera.
The robot's depth sensor has found that the travel path is blocked. Your job is to explain what blocks it.

Sensor findings for this image:
{FINDINGS}

How to use the findings:
- "registered object" was confirmed by matching its appearance with photos of that exact object. Trust it.
- "object detector" labels are usually right but can be wrong.
- "depth only" means the sensor found a shape but no label; identify it from the image.
- Heights are measured from the floor. An object whose bottom is well above the floor (for example 0.7 m) is hanging over the floor, like a table top.
- Walls in blue boxes are flat vertical surfaces found by the depth sensor.

Return ONLY a JSON object with these keys:
"main_cause": the nearest thing blocking the green area, one of "person", "vehicle", "cargo", "structure", "floor_hazard", "other",
"side_gap": where open floor is visible beside the blocking thing so the robot could go around it, one of "left", "right", "both", "none", "unclear",
"objects": a list of {{"mark": number, "category": one of "person", "vehicle", "cargo", "structure", "floor_hazard", "other", "name": one short English noun}},
"summary": one short English sentence describing what blocks the travel path.
Categories: person = people, standing or sitting; vehicle = mobile robots (AMR), forklifts, carts, pallet jacks;
cargo = boxes, pallets, stacked goods; structure = walls, doors, stairs, pillars, racks;
floor_hazard = low or flat items lying on the floor, such as mats, plates, cables; other = plants, desks, chairs and other furniture.
Use visible evidence and the findings. Do not guess movement, intent or safety."""


def side(x):
    return 'left' if x < -.25 else 'right' if x > .25 else 'center'


def meters(v):
    return f'{max(.5, round(v * 2) / 2):.1f}'


def _height(det, clusters):
    """탐지 박스와 같은(또는 가장 많이 겹치는) 깊이 덩어리의 바닥 위 높이 범위."""
    b = det['box_xyxy']
    best, area = None, 0
    for c in clusters:
        cb = c['box_xyxy']
        w = max(0, min(b[2], cb[2]) - max(b[0], cb[0]))
        h = max(0, min(b[3], cb[3]) - max(b[1], cb[1]))
        if w * h > area:
            best, area = c, w * h
    return best['height_range_m'] if best and best.get('height_range_m') else None


def findings(scene, half_w=.75, near_z=.3, far_z=4.0):
    """(설명 줄들, 통로 안 물체[(번호, det)], 벽[(번호, wall)])."""
    marks = []
    for det in scene.get('detections') or []:
        p = det.get('position_xyz')
        if p and all(isinstance(v, float) and math.isfinite(v) for v in p) and abs(p[0]) <= half_w and near_z <= p[2] <= far_z:
            marks.append(det)
    marks.sort(key=lambda d: d['position_xyz'][2])
    lines = []
    for i, det in enumerate(marks, 1):
        x, _, z = det['position_xyz']
        cid = det['class_id']
        if cid.startswith('registered:'):
            name = cid.split(':', 1)[1]
            desc = (REGISTRY.get(name) or {}).get('description', name)
            what = f'registered object "{name}" ({desc})'
        elif cid in YOLO_WORDS:
            what = f'object detector: {YOLO_WORDS[cid]}'
        else:
            what = 'depth only, no label'
        hr = _height(det, scene.get('clusters') or [])
        hs = f', from {hr[0]:.2f} to {hr[1]:.2f} m above the floor' if hr else ''
        lines.append(f'Mark {i} (red): {what}; about {meters(z)} m ahead, {side(x)}{hs}.')
    walls = []
    for w in scene.get('walls') or []:
        n = w.get('normal') or [0, 0, 1]
        x, _, z = w['nearest_xyz']
        f0, f1 = w.get('forward_range_m') or [z, z]
        if abs(n[0]) > abs(n[2]):  # 법선이 옆을 향함 = 진행 방향과 나란한 옆벽
            text = f'side wall on the {"left" if x < 0 else "right"}, from {meters(f0)} to {meters(f1)} m ahead'
        else:
            text = f'wall facing the robot, about {meters(f0)} m ahead, {side(x)}'
        walls.append(w)
        lines.append(f'Wall W{len(walls)} (blue): {text}.')
    if not lines:
        lines.append('No labeled object inside the travel path; the blocking thing must be identified from the image.')
    return lines, list(enumerate(marks, 1)), list(enumerate(walls, 1))


def build(frame_dir, item_id):
    """기록 한 장 → (512px BGR 이미지, 프롬프트)."""
    import cv2
    from evaluation.floor_from_scene import optical_plane
    from src.corridor import corridor_polygon, draw_corridor
    scene = json.loads((Path(frame_dir) / f'{item_id}_scene.json').read_text())
    img = cv2.imread(str(Path(frame_dir) / f'{item_id}_rgb.png'))
    h, w = img.shape[:2]
    r = min(1., 512 / max(h, w))
    img = cv2.resize(img, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA) if r < 1 else img
    if scene.get('floor') and scene.get('camera_k'):
        img = draw_corridor(img, corridor_polygon(scene['camera_k'], optical_plane(scene)), r)
    lines, marks, walls = findings(scene)
    for i, wall in walls:
        b = [int(v * r) for v in wall['box_xyxy']]
        cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), (255, 128, 0), 2)
        cv2.putText(img, f'W{i}', (b[0] + 3, b[3] - 6), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 128, 0), 2)
    for i, det in marks:
        b = [int(v * r) for v in det['box_xyxy']]
        cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), (0, 0, 255), 2)
        cv2.putText(img, str(i), (b[0] + 3, b[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
    return img, PROMPT_V2.replace('{FINDINGS}', '\n'.join(lines))


if __name__ == '__main__':
    import sys
    import cv2
    d = ROOT / 'data/block_scenes_20261029/frames'
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for k in sys.argv[2:]:
        img, text = build(d, k)
        cv2.imwrite(str(out / f'{k}.png'), img)
        print(f'===== {k}\n' + text.split('Sensor findings for this image:\n')[1].split('\n\nHow to use')[0])
