"""최근 노트북 기록에서 등록 사진(임베딩 갤러리) 보충 후보를 모아 번호 붙인 확인용 사진판을 만든다. 갤러리는 바꾸지 않는다.

묶음
- name_<이름>: 실시간에서 그 등록 이름이 붙은 물체. 사람이 맞음(→ 정답 사진으로 추가) / 틀림(→ 헷갈리는 물체로 추가)을 고른다.
  점수가 기준 바로 위(0.61~0.67)인 것을 먼저 넣는다(맞으면 새 각도, 틀리면 오답 사례라 둘 다 쓸모가 큼).
- yolo_vehicle: YOLO가 AMR·forklift·cart·palletjack으로 잡은 물체(우리 AMR이 forklift로 잡히는 경우가 많음). 우리 AMR이면 our_amr 후보.
- near_miss: 11/13 점수 기록에서 1위 점수 0.55~0.61(기준 바로 아래)인 물체. 놓친 등록 물체이거나 헷갈리는 물체 후보.
같은 기록·같은 추적 번호는 1장만(박스가 가장 큰 프레임), 묶음마다 거리(1m 단위)가 고르게 섞이도록 최대 --per-group장.
출력: <out>/<묶음>.jpg(번호 붙은 사진판), <out>/index.json(번호 → 원본 프레임 경로·박스(512 좌표 xyxy)·점수·거리).
"""
import argparse
import collections
import glob
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
VEHICLES = ('AMR', 'forklift', 'cart', 'palletjack')
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'


def distance(o):
    z = (o.get('position') or [None] * 3)[2]
    return z if z is not None and math.isfinite(z) else None


def runs():
    seen = {}
    for path in sorted(glob.glob(str(ROOT / 'data/laptop_live_2026111*/ipc/ipc_*'))):
        p = Path(path)
        if (p / 'record/objects.jsonl').exists() and p.name not in seen:
            seen[p.name] = p
    return list(seen.values())


def collect(run):
    images = {int(p.name.split('_')[0]) for p in (run / 'record').glob('*_image.png')}
    best = {}
    for line in (run / 'record/objects.jsonl').open(encoding='utf-8'):
        row = json.loads(line)
        if row['stamp_ns'] not in images:
            continue
        for o in row['objects']:
            cls = o['class_id']
            if cls.startswith('registered:'):
                group = 'name_' + cls.split(':', 1)[1]
            elif cls in VEHICLES:
                group = 'yolo_vehicle'
            else:
                continue
            cx, cy, w, h = o['bbox']
            if min(w, h) < 24:
                continue
            key = (group, o['id'])
            item = dict(group=group, run=run.name, id=o['id'], stamp_ns=row['stamp_ns'], cls=cls, score=round(float(o['score']), 3),
                        distance_m=distance(o), box=[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                        frame=str((run / 'record' / f"{row['stamp_ns']}_image.png").relative_to(ROOT)))
            if key not in best or w * h > (best[key]['box'][2] - best[key]['box'][0]) * (best[key]['box'][3] - best[key]['box'][1]):
                best[key] = item
    return list(best.values())


def near_misses():
    path = ROOT / 'data/laptop_live_20261113_1429/jetson/scores_run.jsonl'
    run = ROOT / 'data/laptop_live_20261113_1429/ipc/ipc_20261113_142939_453648'
    if not path.exists():
        return []
    images = {int(p.name.split('_')[0]) for p in (run / 'record').glob('*_image.png')}
    best = {}
    for line in path.open(encoding='utf-8'):
        row = json.loads(line)
        if row['stamp_ns'] not in images:
            continue
        for o in row['objects']:
            name, score = max(o['scores'].items(), key=lambda x: x[1])
            if not 0.55 <= score < 0.61 or o.get('name'):
                continue
            box = [v * 512 / 640 for v in o['box']]  # 처리 좌표 640 → 기록 사진 512
            if min(box[2] - box[0], box[3] - box[1]) < 24:
                continue
            item = dict(group='near_miss', run=run.name, id=o['id'], stamp_ns=row['stamp_ns'], cls=f'top {name}', score=round(score, 3),
                        distance_m=o.get('distance_m'), box=box, frame=str((run / 'record' / f"{row['stamp_ns']}_image.png").relative_to(ROOT)))
            if o['id'] not in best or score > best[o['id']]['score']:
                best[o['id']] = item
    return list(best.values())


def spread(items, limit):
    """기준 바로 위 점수를 먼저, 거리 1m 칸을 돌아가며 고르게 limit개."""
    bins = collections.defaultdict(list)
    for it in sorted(items, key=lambda x: abs(x['score'] - 0.64)):
        d = it['distance_m']
        bins[int(d) if d is not None else 99].append(it)
    out = []
    while len(out) < limit and any(bins.values()):
        for k in sorted(bins):
            if bins[k] and len(out) < limit:
                out.append(bins[k].pop(0))
    return out


def sheet(items, path, start, pad=0.15):
    font = ImageFont.truetype(FONT, 14)
    tiles = []
    for n, it in enumerate(items, start):
        im = cv2.imread(str(ROOT / it['frame']))
        x1, y1, x2, y2 = it['box']
        # 여유: 박스 크기의 pad배, 최소 40화소. 잘린 사진 안에 박스 자리를 얇게 표시한다.
        px, py = max(40, (x2 - x1) * pad), max(40, (y2 - y1) * pad)
        cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        crop = im[cy1:int(y2 + py), cx1:int(x2 + px)].copy()
        cv2.rectangle(crop, (int(x1) - cx1, int(y1) - cy1), (int(x2) - cx1, int(y2) - cy1), (0, 0, 255), 1)
        k = 170 / max(crop.shape[:2])
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * k)), max(1, int(crop.shape[0] * k))))
        whole = cv2.resize(im, (180, 135))
        s = 180 / im.shape[1]
        cv2.rectangle(whole, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)), (0, 0, 255), 2)
        tile = np.full((360, 180, 3), 255, np.uint8)
        tile[2:2 + crop.shape[0], 5:5 + crop.shape[1]] = crop
        tile[178:313] = whole
        p = Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(p)
        dist = f"{it['distance_m']:.1f}m" if it['distance_m'] is not None else '거리?'
        d.text((4, 316), f"#{n} {it['cls'].replace('registered:', '')}", font=font, fill=(200, 0, 0))
        d.text((4, 336), f"{it['score']:.2f} {dist} {it['run'][4:12]}", font=font, fill=(0, 0, 0))
        tiles.append(np.array(p)[:, :, ::-1])
    while len(tiles) % 8:
        tiles.append(np.full((360, 180, 3), 255, np.uint8))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out', type=Path)
    ap.add_argument('--per-group', type=int, default=40)
    ap.add_argument('--pad', type=float, default=0.15, help='잘라 보일 때 박스 둘레 여유(박스 크기 배수)')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    items = [it for run in runs() for it in collect(run)] + near_misses()
    groups = collections.defaultdict(list)
    for it in items:
        groups[it['group']].append(it)
    index, start = {}, 1
    for group in sorted(groups):
        chosen = spread(groups[group], a.per_group)
        sheet(chosen, a.out / f'{group}.jpg', start, a.pad)
        for n, it in enumerate(chosen, start):
            index[n] = it
        print(group, 'all', len(groups[group]), 'shown', len(chosen), f'#{start}~#{start + len(chosen) - 1}')
        start += len(chosen)
    (a.out / 'index.json').write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
