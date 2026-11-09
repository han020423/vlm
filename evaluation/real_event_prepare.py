"""실제 촬영 기록에서 앞길에 물체가 있는 장면을 골라, 기록에 있는 측정값을 글로 만든다.

기록: 10/30, 11/04 노트북 걷기 기록. 조건: 1초 간격 3장, 끝 장 앞 통로(폭 0.9m, 앞 0.3~2.5m)에 물체가 있음, 사건끼리 10프레임 이상 간격.
측정값: 종류·등록 이름(amr), 거리(깊이), 폭·높이(박스와 거리로 근사), 움직임(amr 추적 번호, 3장 사이 0.3m), 옆길(좌우 0.9m 안 다른 물체), 근처 물체.
실행: python evaluation/real_event_prepare.py --out results/real_event_20261106
"""
import argparse
import glob
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = {'1030': 'data/laptop_live_20261030/amr_vision_records/20261030_134018_c69164ca', '1104': 'data/laptop_live_20261104/amr'}
HALF_W, SIDE_W, MIN_Z, MAX_Z, GAP = .45, .9, .3, 2.5, 10
NAMES = {'obstacle': 'unknown obstacle', 'AMR': 'mobile robot', 'palletjack': 'pallet jack'}


def pos(d):
    p = d.get('position_xyz')
    return p if p and p[0] is not None and p[2] is not None else None


def in_path(scene):
    rows = [d for d in scene.get('detections', []) if pos(d) and abs(pos(d)[0]) <= HALF_W and MIN_Z <= pos(d)[2] <= MAX_Z]
    return sorted(rows, key=lambda d: pos(d)[2])


def kind(d):
    c = d['class_id']
    return c.replace('registered:', 'registered ') if c.startswith('registered:') else NAMES.get(c, c)


def side_path(scene, target):
    z = pos(target)[2]
    left = right = True
    for d in scene.get('detections', []):
        p = pos(d)
        if p and d is not target and MIN_Z <= p[2] <= z + 1:
            if -HALF_W - SIDE_W <= p[0] < -HALF_W:
                left = False
            if HALF_W < p[0] <= HALF_W + SIDE_W:
                right = False
    return 'left and right' if left and right else 'left' if left else 'right' if right else 'none'


def moved(trio, target):
    key = target.get('obstacle_track_id') or target['id']
    seen = [d for s in trio for d in s.get('detections', []) if (d.get('obstacle_track_id') or d['id']) == key and pos(d)]
    if len(seen) < 2:
        return 'unknown'
    a, b = pos(seen[0]), pos(seen[-1])
    return 'yes' if ((a[0] - b[0]) ** 2 + (a[2] - b[2]) ** 2) ** .5 > .3 else 'no'


def size(d, scene):
    k = scene['camera_k']
    x1, y1, x2, y2 = d['box_xyxy']
    z = pos(d)[2]
    return round((x2 - x1) / k[0] * z, 1), round((y2 - y1) / k[4] * z, 1)


def draw(img, rows, width):
    r = 512 / width
    font = ImageFont.truetype('malgunbd.ttf', 18)
    pen = ImageDraw.Draw(img)
    for n, d in rows:
        box = [v * r for v in d['box_xyxy']]
        pen.rectangle(box, outline=(255, 40, 40), width=3)
        pen.rectangle([box[0], box[1], box[0] + 22, box[1] + 24], fill=(255, 40, 40))
        pen.text((box[0] + 5, box[1] + 1), str(n), fill='white', font=font)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    (a.out / 'images').mkdir(parents=True, exist_ok=True)
    events = []
    for name, folder in SESSIONS.items():
        paths = sorted(glob.glob(str(ROOT / folder / '*_scene.json')))
        scenes = [json.load(open(p, encoding='utf-8')) for p in paths]
        last = -GAP
        for i in range(len(scenes) - 2):
            trio = scenes[i:i + 3]
            if i - last < GAP or not in_path(trio[2]) or not all(s.get('rgb_file') and Path(paths[i + j]).with_name(s['rgb_file']).exists() for j, s in enumerate(trio)):
                continue
            last = i
            final = trio[2]
            target = in_path(final)[0]
            near = sorted([d for d in final.get('detections', []) if pos(d) and d is not target and pos(d)[2] <= 4], key=lambda d: pos(d)[2])[:3]
            rows = [(1, target)] + [(n, d) for n, d in enumerate(near, 2)]
            eid = f'{name}_{i:03d}'
            files = []
            for j, s in enumerate(trio):
                img = Image.open(Path(paths[i + j]).with_name(s['rgb_file'])).convert('RGB')
                w = img.width
                img = img.resize((512, round(img.height * 512 / w)), Image.BOX)
                # 번호는 끝 장의 물체 기준이라 끝 장에만 그린다.
                (draw(img, rows, w) if j == 2 else img).save(a.out / 'images' / f'{eid}_{j}.png')
                files.append(f'{eid}_{j}')
            width_m, height_m = size(target, final)
            events.append(dict(id=eid, session=name, frame=i + 2, files=files, gap_s=round((trio[2]['stamp_ns'] - trio[0]['stamp_ns']) / 2e9, 1),
                               target=dict(kind=kind(target), distance_m=round(pos(target)[2], 1), width_m=width_m, height_m=height_m, moved=moved(trio, target)),
                               side_path=side_path(final, target), floor=(final.get('floor') or {}).get('source'),
                               others=[f'object {n}: {kind(d)}, {round(pos(d)[2], 1)} m' for n, d in rows[1:]]))
    (a.out / 'events.json').write_text(json.dumps(events, indent=1, ensure_ascii=False), encoding='utf-8')
    print(len(events), [(e['id'], e['target']['kind'], e['target']['distance_m'], e['target']['moved'], e['side_path']) for e in events])


if __name__ == '__main__':
    main()
