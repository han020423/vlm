"""쓰러진 사람 합성 시험 자료(WSL Ubuntu-22.04 .venv-awq-host, cv2).

110장의 서 있는 사람을 GrabCut으로 잘라 빈 장면에 붙인다. fallen은 90도 돌려 바닥에 눕히고, standing은 같은 사람을 세운 대조군이다.
한 장면을 3장으로 복사해 멈춘 장면으로 쓰고, 끝 장에 대상 번호를 그린다. 측정값은 합성에 맞춰 적는다.
실행: python evaluation/fallen_compose.py --out results/fallen_20261106
"""
import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'data/evaluation50_states_confirmed_20261014/annotations_user_review_20261016.json'
DEV = ROOT / 'data/video_binary_holdout_20261015/annotations_user_review_20261016.json'
SCENES = [('w1', OLD, 10), ('w2', OLD, 14), ('w3', OLD, 15), ('w4', OLD, 45), ('w5', DEV, 45), ('w6', DEV, 33)]


def people():
    """110장 YOLO 사람 박스 중 전신에 가까운 큰 박스를 고른다(폭 대비 높이 2 이상, 원본 축척)."""
    rows = json.loads((ROOT / 'results/people_equipment_compare_20261105/rows_110.json').read_text(encoding='utf-8'))
    found = []
    for r in rows:
        base = (OLD if r['set'] == 'old50' else DEV).parent
        for name, conf, box in zip(r['names'], r['conf'], r['boxes']):
            w, h = box[2] - box[0], box[3] - box[1]
            if name == 'person' and conf >= .6 and h >= 170 and 2 <= h / w <= 4 and box[3] < 470:
                found.append((h, r['set'], r['number'], str(base / r['file']), box))
    return sorted(found, reverse=True)


def cutout(path, box):
    img = cv2.imread(path)
    r = img.shape[1] / 640
    x1, y1, x2, y2 = [int(v * r) for v in box]
    pad = int(.12 * (x2 - x1))
    x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad // 2), min(img.shape[1], x2 + pad), min(img.shape[0], y2 + pad // 2)
    mask = np.full(img.shape[:2], cv2.GC_BGD, np.uint8)
    mask[y1:y2, x1:x2] = cv2.GC_PR_BGD
    w, h = x2 - x1, y2 - y1
    # 몸통과 다리 쪽 가운데 띠를 사람으로 고정해 다리가 빠지지 않게 한다.
    mask[y1 + h // 12:y2 - h // 40, x1 + int(.28 * w):x2 - int(.28 * w)] = cv2.GC_PR_FGD
    mask[y1 + h // 6:y1 + int(.8 * h), x1 + int(.4 * w):x2 - int(.4 * w)] = cv2.GC_FGD
    bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(img, mask, None, bg, fg, 6, cv2.GC_INIT_WITH_MASK)
    alpha = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(alpha)
    if n > 1:
        alpha = np.where(labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]), 255, 0).astype(np.uint8)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.2)
    return img[y1:y2, x1:x2], alpha[y1:y2, x1:x2]


def paste(base, part, alpha, x, y):
    h, w = part.shape[:2]
    x, y = max(0, x), max(0, y)
    h, w = min(h, base.shape[0] - y), min(w, base.shape[1] - x)
    a = alpha[:h, :w, None].astype(np.float32) / 255
    base[y:y + h, x:x + w] = (a * part[:h, :w] + (1 - a) * base[y:y + h, x:x + w]).astype(np.uint8)


def shadow(base, cx, cy, ax, ay):
    layer = base.copy()
    cv2.ellipse(layer, (cx, cy), (ax, ay), 0, 0, 360, (30, 30, 30), -1)
    blur = cv2.GaussianBlur(layer, (0, 0), 7)
    mask = np.zeros(base.shape[:2], np.float32)
    cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 1, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 7)[..., None] * .45
    base[:] = (mask * blur + (1 - mask) * base).astype(np.uint8)


def compose(bg, cut, pose):
    part, alpha = cut
    out = bg.copy()
    H, W = out.shape[:2]
    if pose == 'fallen':
        part, alpha = cv2.rotate(part, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(alpha, cv2.ROTATE_90_CLOCKWISE)
        scale = .48 * W / part.shape[1]
    else:
        scale = .58 * H / part.shape[0]
    part = cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = part.shape[:2]
    x, bottom = (W - w) // 2, int(H * .86)
    y = bottom - h
    shadow(out, x + w // 2, bottom - 4, w // 2 + 8, 12 if pose == 'fallen' else 9)
    paste(out, part, alpha, x, y)
    return out, [x, y, x + w, bottom]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    (a.out / 'images').mkdir(parents=True, exist_ok=True)
    picks = people()
    print([(p[1], p[2], round(p[0])) for p in picks][:12])
    seen, chosen = set(), []
    for p in picks:
        if (p[1], p[2]) not in seen:
            seen.add((p[1], p[2]))
            chosen.append(p)
    cuts = {f'{p[1]}_{p[2]}': cutout(p[3], p[4]) for p in chosen[:4]}
    events = []
    for n, (name, ann, number) in enumerate(SCENES):
        im = next(x for x in json.loads(ann.read_text(encoding='utf-8'))['images'] if x['number'] == number)
        src = cv2.imread(str(ann.parent / im['file']))
        bg = cv2.resize(src, (512, round(src.shape[0] * 512 / src.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(a.out / 'images' / f'{name}_bg.png'), bg)
        person = list(cuts)[n % len(cuts)]
        for pose in ('fallen', 'standing'):
            pic, box = compose(bg, cuts[person], pose)
            eid = f'{name}_{pose}'
            files = []
            for j in range(3):
                frame = pic.copy()
                if j == 2:
                    cv2.rectangle(frame, tuple(box[:2]), tuple(box[2:]), (40, 40, 255), 3)
                    cv2.rectangle(frame, (box[0], box[1]), (box[0] + 22, box[1] + 24), (40, 40, 255), -1)
                    cv2.putText(frame, '1', (box[0] + 5, box[1] + 19), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
                cv2.imwrite(str(a.out / 'images' / f'{eid}_{j}.png'), frame)
                files.append(f'{eid}_{j}')
            size = dict(width_m=1.7, height_m=.4) if pose == 'fallen' else dict(width_m=.5, height_m=1.7)
            events.append(dict(id=eid, pose=pose, scene=name, person=person, gap_s=3.0, files=files, others=[], side_path='unknown',
                               target=dict(kind='person', distance_m=1.5, moved='no', **size)))
    (a.out / 'events.json').write_text(json.dumps(events, indent=1), encoding='utf-8')
    sheet = np.full((6 * 300, 2 * 520, 3), 255, np.uint8)
    for i, ev in enumerate(events):
        img = cv2.imread(str(a.out / 'images' / f"{ev['files'][2]}.png"))
        img = cv2.resize(img, (512, min(292, img.shape[0])))
        sheet[(i // 2) * 300:(i // 2) * 300 + img.shape[0], (i % 2) * 520:(i % 2) * 520 + 512] = img
    cv2.imwrite(str(a.out / 'sheet.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(len(events))


if __name__ == '__main__':
    main()
