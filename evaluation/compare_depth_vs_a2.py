"""IPC 기록 한 세션에서 amr 깊이 박스(예전)와 Jetson A2 박스(지금)를 같은 프레임으로 비교한다.

정답 없이 박스 수·큰 박스·작은 박스·겹침·프레임 간 유지율과 전후 사진으로 본다.
좌표는 둘 다 전송 영상(512) 기준 bbox[중심x, 중심y, 폭, 높이]. amr 쪽은 기록 meta의 detections를 그대로 쓴다.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ipc_view

W, H = 512.0, 384.0
LARGE, SMALL_PX, MATCH_IOU, DUPLICATE_IOA = 0.25, 32.0, 0.3, 0.7


def corners(o):
    cx, cy, w, h = o['bbox']
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], float)


def overlap(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def size(a):
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def iou(a, b):
    i = overlap(a, b)
    return i / (size(a) + size(b) - i + 1e-9)


def near(o, limit=3.0):
    d = ipc_view.distance(o)
    return d is not None and d <= limit


def matched(boxes, others, limit=MATCH_IOU):
    return [any(iou(b, o) >= limit for o in others) for b in boxes]


def duplicates(boxes):
    count = 0
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            small = min(size(a), size(b))
            count += small > 0 and overlap(a, b) / small >= DUPLICATE_IOA
    return count


def frame_stats(objects):
    boxes = [corners(o) for o in objects]
    return dict(all=len(boxes), near=sum(near(o) for o in objects),
                large=sum(size(b) / (W * H) >= LARGE for b in boxes),
                small=sum(min(b[2] - b[0], b[3] - b[1]) < SMALL_PX for b in boxes),
                duplicates=duplicates(boxes))


def summary(rows):
    return {k: round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0]}


def keep_rate(frames):
    kept = total = 0
    for previous, current in zip(frames, frames[1:]):
        a, b = [corners(o) for o in previous], [corners(o) for o in current]
        hit = matched(b, a)
        kept += sum(hit)
        total += len(hit)
    return round(kept / max(total, 1), 3)


def tile(image, objects, font, korean, title):
    picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ipc_view.overlay(picture, objects, picture.width / W, far=True, font=font, korean=korean)
    out = np.array(picture)[:, :, ::-1].copy()
    cv2.rectangle(out, (0, 0), (150, 22), (0, 0, 0), -1)
    cv2.putText(out, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('record', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pairs', type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    a2 = {}
    for line in (args.record / 'objects.jsonl').open(encoding='utf-8'):
        row = json.loads(line)
        a2[row['stamp_ns']] = row['objects']
    frames = []
    for path in sorted(args.record.glob('*_meta.json')):
        meta = json.load(path.open(encoding='utf-8'))
        if meta['stamp_ns'] in a2 and meta.get('detections') is not None:
            frames.append(dict(stamp=meta['stamp_ns'], amr=meta['detections'], a2=a2[meta['stamp_ns']],
                               image=path.with_name(path.name.replace('_meta.json', '_image.png'))))
    result = dict(frames=len(frames))
    for key in ('amr', 'a2'):
        result[key] = summary([frame_stats(f[key]) for f in frames])
        result[key]['keep_rate'] = keep_rate([f[key] for f in frames])
    only = dict(amr=0, a2=0, both=0)
    for f in frames:
        a = [corners(o) for o in f['amr'] if near(o)]
        b = [corners(o) for o in f['a2'] if near(o)]
        hit = matched(a, b)
        only['both'] += sum(hit)
        only['amr'] += len(hit) - sum(hit)
        only['a2'] += len(b) - sum(matched(b, a))
    result['near_match_per_frame'] = {k: round(v / len(frames), 2) for k, v in only.items()}
    for key in ('amr', 'a2'):
        result[key + '_large_frames'] = round(float(np.mean([frame_stats(f[key])['large'] > 0 for f in frames])), 3)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    (args.output / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')

    # 고르게 절반, 두 방식 차이가 큰 장면 절반
    even = list(np.linspace(0, len(frames) - 1, args.pairs // 2).astype(int))
    gap = np.argsort([-abs(frame_stats(f['amr'])['near'] - frame_stats(f['a2'])['near']) for f in frames])
    pick = list(even)
    for i in gap:
        if len(pick) >= args.pairs:
            break
        if all(abs(int(i) - p) > 4 for p in pick):
            pick.append(int(i))
    font, korean = ipc_view.load_font(13)
    rows = []
    for number, i in enumerate(sorted(pick)):
        f = frames[i]
        image = cv2.resize(cv2.imread(str(f['image'])), (480, 360))
        rows.append(np.hstack([tile(image, f['amr'], font, korean, f'{number + 1} old depth'), tile(image, f['a2'], font, korean, f'{number + 1} A2 now')]))
    half = (len(rows) + 1) // 2
    for part, chunk in enumerate((rows[:half], rows[half:]), 1):
        cv2.imwrite(str(args.output / f'pairs_{part}.jpg'), np.vstack(chunk), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == '__main__':
    main()
