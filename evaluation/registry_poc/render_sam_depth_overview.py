"""기록 프레임 몇 장에서 깊이 장애물 박스와 FastSAM 마스크가 전체 영상에서 어떻게 잡히는지 한 장으로 그린다.

칸: ① 컬러 + amr 박스(초록 깊이 장애물, 빨강 YOLO) ② 깊이(가까울수록 붉음, 검정=깊이 없음) + 박스
    ③ FastSAM 전체 마스크(NMS 뒤 전부, 색은 임의) ④ 박스마다 고른 마스크(IoU 표시, 못 고르면 회색 박스)
깊이 박스는 기록된 amr scene.json 그대로다(다시 계산하지 않음). SAM은 jetson_sam_dino.py와 같은 전후처리다.
실행(WSL): python3 render_sam_depth_overview.py --session <기록 폴더> --onnx <fastsam_s.onnx> --frames 20 68 102 136 --out <jpg>
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import jetson_sam_dino as m


def all_masks(out0, protos):
    """박스 제한 없이 NMS 뒤 모든 마스크(그림용)."""
    p = out0[0].T
    p = p[p[:, 4] >= m.SAM_CONF]
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    keep = m.nms(boxes, p[:, 4], m.SAM_IOU)
    return m.sam_masks(out0, protos, [list(b / 4) for b in boxes[keep]])[0]


def to_image(mask160, r, pad, shape):
    """160 격자 마스크 → 원본 해상도."""
    h, w = shape[:2]
    gy = np.clip(((np.arange(h) * r + pad[1]) / 4).astype(int), 0, 159)
    gx = np.clip(((np.arange(w) * r + pad[0]) / 4).astype(int), 0, 159)
    return mask160[np.ix_(gy, gx)]


def label(img, text, xy, color, scale=0.45):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, required=True)
    ap.add_argument('--onnx', type=Path, required=True)
    ap.add_argument('--frames', type=int, nargs='+', required=True, help='기록 안 프레임 순번')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    sam = m.OpenVinoModel(args.onnx)
    scenes = sorted(args.session.glob('*_scene.json'))
    rng = np.random.default_rng(0)
    rows = []
    for index in args.frames:
        scene = json.loads(scenes[index].read_text())
        base = str(scenes[index]).replace('_scene.json', '')
        bgr = cv2.imread(base + '_rgb.png', cv2.IMREAD_COLOR)
        depth = cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        dets = scene['detections']
        chosen = [d for d in dets if (d['class_id'] == 'obstacle' or d['class_id'].startswith('registered:'))
                  and min(d['box_xyxy'][2] - d['box_xyxy'][0], d['box_xyxy'][3] - d['box_xyxy'][1]) >= m.MIN_BOX]
        chosen.sort(key=lambda d: d['position_xyz'][2] if d['position_xyz'] and d['position_xyz'][2] == d['position_xyz'][2] else 1e9)
        chosen = chosen[:m.MAX_CROPS]
        tensor, r, pad = m.letterbox(bgr)
        o0, o1 = sam(tensor)

        p1 = bgr.copy()
        for d in dets:
            x1, y1, x2, y2 = (int(v) for v in d['box_xyxy'])
            yolo = d['class_id'] not in ('obstacle',) and not d['class_id'].startswith('registered:')
            color = (0, 0, 255) if yolo else (0, 255, 0)
            cv2.rectangle(p1, (x1, y1), (x2, y2), color, 2 if d in chosen else 1)
            z = d['position_xyz'][2] if d['position_xyz'] else float('nan')
            label(p1, f"{d['id']} {z:.1f}m" if not yolo else d['class_id'], (x1 + 2, max(12, y1 + 14)), color)
        label(p1, f'#{index} amr boxes (thick = compared, max 4 nearest)', (6, 470), (255, 255, 255))

        valid = depth > 0
        norm = np.clip((depth - 0.3) / (5.0 - 0.3), 0, 1)
        p2 = cv2.applyColorMap((255 - norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        p2[~valid] = 0
        for d in chosen:
            x1, y1, x2, y2 = (int(v) for v in d['box_xyxy'])
            cv2.rectangle(p2, (x1, y1), (x2, y2), (255, 255, 255), 2)
        label(p2, f'depth 0.3-5m (black = no depth {100 * (~valid).mean():.0f}%)', (6, 470), (255, 255, 255))

        masks = all_masks(o0, o1)
        p3 = (bgr * 0.35).astype(np.uint8)
        for mk in masks:
            full = to_image(mk, r, pad, bgr.shape)
            p3[full] = (p3[full] * 0.4 + rng.integers(60, 255, 3) * 0.6).astype(np.uint8)
        label(p3, f'FastSAM all masks: {len(masks)}', (6, 470), (255, 255, 255))

        p4 = (bgr * 0.35).astype(np.uint8)
        grids = [m.box_to_grid(d['box_xyxy'], r, pad) for d in chosen]
        built, _ = m.sam_masks(o0, o1, grids)
        for d, g in zip(chosen, grids):
            mk, iou = m.best_mask(built, g)
            x1, y1, x2, y2 = (int(v) for v in d['box_xyxy'])
            if mk is not None:
                full = to_image(mk, r, pad, bgr.shape)
                p4[full] = (bgr[full] * 0.5 + np.array([0, 200, 0]) * 0.5).astype(np.uint8)
                cv2.rectangle(p4, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label(p4, f"{d['id']} IoU {iou:.2f}", (x1 + 2, max(12, y1 + 14)), (0, 255, 0))
            else:
                cv2.rectangle(p4, (x1, y1), (x2, y2), (160, 160, 160), 2)
                label(p4, f"{d['id']} no mask ({iou:.2f})", (x1 + 2, max(12, y1 + 14)), (200, 200, 200))
        label(p4, 'mask chosen per box (green) -> DINO uses only these patches', (6, 470), (255, 255, 255))
        rows.append(np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])]))
        rows.append(np.full((8, 1280, 3), 255, np.uint8))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), np.vstack(rows[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(args.out)


if __name__ == '__main__':
    main()
