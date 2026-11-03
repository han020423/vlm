"""기록 프레임에 FastSAM만 돌려 확신도 기준(0.4) 이상 조각은 진하게, 미만(0.1 이상) 조각은 흐리게 그린다.

조각 후보: 확신도 0.1 이상 → 겹침 IoU 0.9 이상은 하나로(NMS, 지금 쓰는 값과 같음) → 0.4로 나눔.
마스크는 160 격자 로짓을 640으로 bilinear 확대한 뒤 자기 상자 밖을 지우고 0에서 자른다(ultralytics와 같은 뜻).
실행(WSL): python3 render_fastsam_conf.py --onnx <fastsam_s.onnx> --out <폴더> --scene <기록 폴더>:<프레임>[,<프레임>...] ...
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import jetson_sam_dino as m

LOW = 0.1


def candidates(out0, protos, r, pad, shape):
    p = out0[0].T
    p = p[p[:, 4] >= LOW]
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    keep = m.nms(boxes, p[:, 4], m.SAM_IOU)
    out = []
    H, W = shape[:2]
    for i in keep:
        logit = (p[i, 5:] @ protos[0].reshape(32, -1)).reshape(160, 160)
        big = cv2.resize(logit, (640, 640), interpolation=cv2.INTER_LINEAR)
        x1, y1, x2, y2 = boxes[i]
        inside = np.zeros((640, 640), bool)
        inside[max(0, int(y1)):int(np.ceil(y2)), max(0, int(x1)):int(np.ceil(x2))] = True
        mask = (big > 0) & inside
        mask = mask[pad[1]:pad[1] + round(H * r), pad[0]:pad[0] + round(W * r)]
        if mask.any():
            out.append((float(p[i, 4]), cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0))
    return out


def draw(bgr, cands, title):
    rng = np.random.default_rng(1)
    base = (bgr * 0.55).astype(np.uint8)
    faint, strong = base.copy(), base.copy()
    n_strong = sum(c >= m.SAM_CONF for c, _ in cands)
    for conf, mask in sorted(cands, key=lambda t: t[0]):
        color = rng.integers(60, 255, 3)
        edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        if conf >= m.SAM_CONF:
            strong[mask] = (bgr[mask] * 0.35 + color * 0.65).astype(np.uint8)
            strong[edge] = (255, 255, 255)
        else:
            faint[mask] = (faint[mask] * 0.75 + color * 0.25).astype(np.uint8)
            faint[edge] = (faint[edge] * 0.5 + color * 0.5).astype(np.uint8)
    # 흐린 조각 위에 진한 조각을 덮는다(진한 조각이 있는 곳은 진하게만 보임)
    over = faint.copy()
    hit = np.any([mk for c, mk in cands if c >= m.SAM_CONF], 0) if n_strong else np.zeros(bgr.shape[:2], bool)
    over[hit] = strong[hit]
    left = bgr.copy()
    for img, text in ((left, title), (over, f'strong (conf>=0.4): {n_strong}   faint (0.1~0.4): {len(cands) - n_strong}')):
        cv2.putText(img, text, (6, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (6, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack([left, over])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--onnx', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--scene', nargs='+', required=True, help='<기록 폴더>:<프레임>,<프레임>')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    m.SAM_MAX = 300  # 시험 코드의 NMS는 100개에서 멈추므로 흐린 조각까지 보이도록 늘린다
    sam = m.OpenVinoModel(args.onnx)
    rows = []
    for item in args.scene:
        folder, frames = item.rsplit(':', 1)
        rgbs = sorted(Path(folder).expanduser().glob('*_rgb.png'))
        for k in (int(f) for f in frames.split(',')):
            bgr = cv2.imread(str(rgbs[k]), cv2.IMREAD_COLOR)
            tensor, r, pad = m.letterbox(bgr)
            o0, o1 = sam(tensor)
            cands = candidates(o0, o1, r, pad, bgr.shape)
            rows.append(draw(bgr, cands, f'{Path(folder).name[:15]} #{k}'))
            print(Path(folder).name, k, 'strong', sum(c >= m.SAM_CONF for c, _ in cands), 'faint', sum(c < m.SAM_CONF for c, _ in cands))
    for i in range(0, len(rows), 4):
        cv2.imwrite(str(args.out / f'fastsam_conf_{i // 4}.jpg'), np.vstack(rows[i:i + 4]), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == '__main__':
    main()
