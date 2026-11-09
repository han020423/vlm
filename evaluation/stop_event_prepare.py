"""멈춤 사건 시험 자료를 기록에서 고른다. 카메라가 거의 움직이지 않은 연속 프레임만 멈춘 로봇으로 본다.

조건: 약 3초 간격 3장, 카메라 움직임 작음, 첫 장과 끝 장 모두 앞 통로(폭 0.9m, 앞 0.3~2.5m)에 물체가 있음.
사건끼리는 20프레임 이상 띄우고 기록마다 최대 6건을 고른다. 사진은 512로 줄이고, 번호 표시본(marked)과 원본(plain)을 저장한다.
실행: python evaluation/stop_event_prepare.py --out results/stop_event_20261105
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = {'1030': 'data/laptop_live_20261030/amr_vision_records/20261030_134018_c69164ca', '1104': 'data/laptop_live_20261104/amr',
            **{f'1028{c}': f'data/laptop_records_20261028/{n}' for c, n in zip('abcd', ('20261028_113311_cfc42811', '20261028_130014_ddddd908', '20261028_130739_a060c362', '20261028_143753_b4b00c93'))}}
HALF_W, MIN_Z, MAX_Z, STEP, GAP, MAX_DIFF, PER_SESSION = .45, .3, 2.5, 3, 20, 10.0, 6


def in_path(scene):
    out = []
    for d in scene.get('detections', []):
        p = d.get('position_xyz')
        if p and p[2] is not None and abs(p[0]) <= HALF_W and MIN_Z <= p[2] <= MAX_Z:
            out.append(d)
    return sorted(out, key=lambda d: d['position_xyz'][2])


def small(path):
    return np.asarray(Image.open(path).convert('L').resize((64, 48)), dtype=np.float32)


def side(box, width):
    c = (box[0] + box[2]) / 2 / width
    return 'left' if c < .38 else 'right' if c > .62 else 'center'


def event_facts(scenes):
    rows, first = [], scenes[-1]
    tracks = {}
    for s in scenes:
        for d in s.get('detections', []):
            tracks.setdefault(d.get('obstacle_track_id') or d['id'], []).append(d)
    for d in sorted(first.get('detections', []), key=lambda d: (d.get('position_xyz') or [0, 0, 99])[2] if (d.get('position_xyz') or [0, 0, None])[2] is not None else 99):
        p = d.get('position_xyz')
        if not p or p[2] is None or p[2] > 4:
            continue
        seen = tracks.get(d.get('obstacle_track_id') or d['id'], [])
        moved = None
        if len(seen) > 1 and seen[0].get('position_xyz') and seen[0]['position_xyz'][2] is not None:
            moved = float(np.hypot(p[0] - seen[0]['position_xyz'][0], p[2] - seen[0]['position_xyz'][2])) > .3
        rows.append(dict(d, moved=moved))
    return rows[:5]


def draw(image, rows, width):
    r = 512 / width
    font = ImageFont.truetype('malgunbd.ttf', 18)
    pen = ImageDraw.Draw(image)
    for i, d in enumerate(rows, 1):
        box = [v * r for v in d['box_xyxy']]
        pen.rectangle(box, outline=(255, 40, 40), width=3)
        pen.rectangle([box[0], box[1], box[0] + 22, box[1] + 24], fill=(255, 40, 40))
        pen.text((box[0] + 5, box[1] + 1), str(i), fill='white', font=font)
    return image


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    (a.out / 'images').mkdir(parents=True, exist_ok=True)
    events = []
    for name, folder in SESSIONS.items():
        paths = sorted(glob.glob(str(ROOT / folder / '*_scene.json')))
        scenes = [json.load(open(p, encoding='utf-8')) for p in paths]
        grays = {}
        last = -GAP
        for i in range(len(scenes) - 2 * STEP):
            if i - last < GAP or sum(e['session'] == name for e in events) >= PER_SESSION:
                continue
            idx = (i, i + STEP, i + 2 * STEP)
            trio = [scenes[k] for k in idx]
            if not all(s.get('rgb_file') and Path(paths[k]).with_name(s['rgb_file']).exists() for k, s in zip(idx, trio)) or not (in_path(trio[0]) and in_path(trio[2])):
                continue
            for k in idx:
                grays.setdefault(k, small(Path(paths[k]).parent / scenes[k]['rgb_file']))
            diff = max(float(np.abs(grays[idx[0]] - grays[k]).mean()) for k in idx[1:])
            if diff > MAX_DIFF:
                continue
            target = in_path(trio[2])[0]
            rows = event_facts(trio)
            number = next((n for n, d in enumerate(rows, 1) if d['id'] == target['id']), None)
            if number is None:
                continue
            eid = f'{name}_{i:03d}'
            files = []
            for j, s in enumerate(trio):
                img = Image.open(Path(paths[idx[j]]).parent / s['rgb_file']).convert('RGB')
                w = img.width
                img = img.resize((512, round(img.height * 512 / w)), Image.BOX)
                img.save(a.out / 'images' / f'{eid}_{j}_plain.png')
                draw(img.copy(), rows, w).save(a.out / 'images' / f'{eid}_{j}_marked.png')
                files.append(f'{eid}_{j}')
            seconds = (trio[2]['stamp_ns'] - trio[0]['stamp_ns']) / 1e9
            events.append(dict(id=eid, session=name, frames=list(idx), files=files, gap_s=round(seconds / 2, 1), diff=round(diff, 1), target=number,
                               target_side=side(target['box_xyxy'], w),
                               facts=[dict(id=n, kind=d['class_id'], distance_m=round(d['position_xyz'][2], 1), height_m=None, moved=d['moved'],
                                           side=side(d['box_xyxy'], w)) for n, d in enumerate(rows, 1)]))
            last = i
    (a.out / 'events.json').write_text(json.dumps(events, indent=1, ensure_ascii=False), encoding='utf-8')
    print(len(events), [(e['id'], e['diff'], e['gap_s'], e['facts'][e['target'] - 1]['kind']) for e in events])


if __name__ == '__main__':
    main()
