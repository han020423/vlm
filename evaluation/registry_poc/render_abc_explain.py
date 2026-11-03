"""A/B/C(CLS / 256칸 전체 평균 / SAM 모양 안 칸 평균) 비교를 그림으로 설명한다.

1) abc_how.jpg: crop 몇 개에서 DINOv2가 보는 224 사진과, A/B/C가 각각 어떤 칸을 쓰는지 + Jetson 점수(our_amr 유사도)
2) abc_scores.png: 조건별 our_amr 유사도 분포(AMR crop vs 미등록 crop, 사분위 막대 + 중앙값 점)
점수는 Jetson 결과(rows.csv)를 쓰고, 그림의 SAM 모양은 같은 ONNX를 OpenVINO로 다시 계산한다(FP32라 Jetson FP16과 조금 다를 수 있음).
실행(WSL): python3 render_abc_explain.py --rows <rows.csv> --labels <labels.json> --crops <crops.json> --onnx <fastsam_s.onnx> --out <폴더>
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import jetson_sam_dino as m

FONT = '/mnt/c/Windows/Fonts/malgun.ttf'
FONT_B = '/mnt/c/Windows/Fonts/malgunbd.ttf'
SURFACE, INK, INK2 = (252, 252, 251), (11, 11, 11), (82, 81, 78)
AMR_C, UNREG_C = (42, 120, 214), (235, 104, 52)  # 기본 팔레트 1·2번(파랑·주황)
VARIANTS = [('cls', 'A  CLS (지금 방식)'), ('patch_all', 'B  256칸 전체 평균'), ('sam_fg_b', 'C  SAM 모양 안 칸 평균')]
PICK = [('o645', '우리 AMR (가까움)'), ('o46', '우리 AMR (4m, 어두운 곳)'), ('o2', '미등록: 흰 기둥'),
        ('o803', '미등록: 모니터'), ('o511', '미등록: 책상+모니터'), ('o38', '미등록: 소화기')]


def view224(bgr, region):
    x1, y1, x2, y2 = region
    crop = bgr[y1:y2, x1:x2]
    h, w = crop.shape[:2]
    s = m.DINO_SIZE / min(h, w)
    size = (max(m.DINO_SIZE, round(w * s)), max(m.DINO_SIZE, round(h * s)))
    r = cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC)
    top, left = (size[1] - 224) // 2, (size[0] - 224) // 2
    return cv2.cvtColor(r[top:top + 224, left:left + 224], cv2.COLOR_BGR2RGB)


def panel(rgb, fg, mode):
    """mode: 'A' 테두리만, 'B' 전 칸 격자, 'C' 모양 안 칸만 밝게."""
    im = rgb.astype(np.float32).copy()
    if mode == 'C' and fg is not None:
        cell = np.kron(fg.reshape(16, 16), np.ones((14, 14), bool))
        im[~cell] = im[~cell] * 0.25 + 40
        im[cell] = im[cell] * 0.7 + np.array(AMR_C) * 0.3
    elif mode in ('B', 'C'):
        im = im * 0.7 + np.array(AMR_C) * 0.3
    out = Image.fromarray(im.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(out)
    if mode == 'A':
        d.rectangle([1, 1, 222, 222], outline=AMR_C, width=4)
    else:
        for k in range(0, 225, 14):
            d.line([(k, 0), (k, 224)], fill=(255, 255, 255), width=1)
            d.line([(0, k), (224, k)], fill=(255, 255, 255), width=1)
    return out


def how_figure(args, rows, labels, crops):
    sam = m.OpenVinoModel(args.onnx)
    f, fb, fs = ImageFont.truetype(FONT, 17), ImageFont.truetype(FONT_B, 18), ImageFont.truetype(FONT, 15)
    by = {}
    for r in rows:
        by.setdefault(r['crop_id'], {})[r['variant']] = r
    pw, gap, textw = 224, 12, 330
    W = 4 * (pw + gap) + textw
    head = 112
    fig = Image.new('RGB', (W, head + len(PICK) * (pw + 24)), SURFACE)
    d = ImageDraw.Draw(fig)
    titles = ['DINOv2가 보는 사진\n(224px)', 'A: 사진 전체를\n요약한 값 1개', 'B: 16×16=256칸을\n전부 평균',
              'C: SAM 모양 안\n칸만 평균']
    for i, t in enumerate(titles):
        d.multiline_text((i * (pw + gap), 4), t, font=fb, fill=INK, spacing=2)
    d.text((0, 56), 'A는 모델이 내놓는 "요약값", B·C는 칸별 특징의 평균입니다. C는 SAM이 찾은 물체 모양(파란 칸)만 쓰고, 배경 칸(어두운 칸)은 버립니다.', font=fs, fill=INK2)
    d.text((0, 80), '오른쪽 숫자 = 등록된 "우리 AMR" 사진과의 유사도(0~1, Jetson 실측). AMR은 높을수록, 미등록은 낮을수록 좋습니다.', font=fs, fill=INK2)
    y = head
    for det, title in PICK:
        ids = sorted(k for k in by if k.endswith('/' + det) and labels.get(k, 'ignore') != 'ignore')
        cid = ids[len(ids) // 2]
        c = next(x for x in crops if x['crop_id'] == cid)
        bgr = cv2.imread(str(args.rgb_root / Path(c['rgb']).name), cv2.IMREAD_COLOR)
        tensor, r, pad = m.letterbox(bgr)
        o0, o1 = sam(tensor)
        grid = m.box_to_grid(c['box_xyxy'], r, pad)
        mask, _ = m.best_mask(m.sam_masks(o0, o1, [grid])[0], grid)
        region = m.padded(c['box_xyxy'], bgr.shape[1], bgr.shape[0])
        _, fg = m.dino_input(bgr, region, mask, r, pad)
        rgb = view224(bgr, region)
        for i, mode in enumerate(['raw', 'A', 'B', 'C']):
            img = Image.fromarray(rgb) if mode == 'raw' else panel(rgb, fg, mode)
            fig.paste(img, (i * (pw + gap), y))
        tx = 4 * (pw + gap)
        amr = labels[cid] == 'our_amr'
        d.text((tx, y), title, font=fb, fill=INK)
        d.text((tx, y + 28), f'{det}  ·  정답: {"우리 AMR" if amr else "미등록"}', font=fs, fill=INK2)
        for j, (v, name) in enumerate(VARIANTS):
            sc = float(by[cid][v]['amr_score'])
            d.text((tx, y + 62 + j * 30), f'{name[0]}  AMR 유사도 {sc:.2f}', font=f, fill=INK)
            bx = tx + 190
            d.rectangle([bx, y + 68 + j * 30, bx + 120, y + 80 + j * 30], fill=(232, 232, 228))
            d.rounded_rectangle([bx, y + 68 + j * 30, bx + max(4, int(120 * max(sc, 0))), y + 80 + j * 30], radius=4,
                                fill=AMR_C if amr else UNREG_C)
        if fg is None:
            d.text((tx, y + 160), 'SAM 모양 없음 → C는 B와 같음', font=fs, fill=INK2)
        y += pw + 24
    fig.save(args.out / 'abc_how.jpg', quality=88)


def score_figure(args, rows, labels, metrics):
    f, fb, fs = ImageFont.truetype(FONT, 17), ImageFont.truetype(FONT_B, 19), ImageFont.truetype(FONT, 15)
    W, H, left, right = 1100, 430, 260, 60
    fig = Image.new('RGB', (W, H), SURFACE)
    d = ImageDraw.Draw(fig)
    d.text((20, 14), '"우리 AMR"과의 유사도: AMR crop(파랑)과 미등록 crop(주황)이 얼마나 떨어져 있나', font=fb, fill=INK)
    d.text((20, 44), '막대 = 가운데 50%(사분위), 점 = 중앙값. 두 색이 멀수록 기준값 하나로 구분하기 쉽습니다. 10/30 기록 AMR 159장, 미등록 174장.', font=fs, fill=INK2)
    x0, x1 = left, W - right
    X = lambda v: x0 + (x1 - x0) * v
    ytop = 110
    for t in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        d.line([(X(t), ytop - 10), (X(t), H - 60)], fill=(230, 230, 226), width=1)
        d.text((X(t) - 10, H - 52), f'{t:.1f}', font=fs, fill=INK2)
    d.text((x0, H - 30), '우리 AMR 사진과의 유사도', font=fs, fill=INK2)
    for i, (v, name) in enumerate(VARIANTS):
        yc = ytop + i * 90
        d.text((20, yc - 4), name, font=f, fill=INK)
        mt = metrics[v]
        d.text((20, yc + 22), f'AUC {mt["auc"]:.3f} · 간격 {mt["gap"]:.2f}', font=fs, fill=INK2)
        for k, (lab, color, dy) in enumerate((('our_amr', AMR_C, -9), ('unregistered', UNREG_C, 13))):
            vals = np.array([float(r['amr_score']) for r in rows if r['variant'] == v and labels.get(r['crop_id']) == lab])
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            d.rounded_rectangle([X(q1), yc + dy, X(q3), yc + dy + 8], radius=4, fill=color)
            d.ellipse([X(med) - 7, yc + dy - 3, X(med) + 7, yc + dy + 11], fill=color, outline=SURFACE, width=2)
            d.text((X(med) + 10, yc + dy - 6), f'{med:.2f}', font=fs, fill=INK)
    # 범례
    lx = W - 330
    for k, (txt, color) in enumerate((('우리 AMR crop', AMR_C), ('미등록 crop', UNREG_C))):
        d.ellipse([lx + k * 160, 82, lx + k * 160 + 14, 96], fill=color)
        d.text((lx + k * 160 + 20, 78), txt, font=fs, fill=INK)
    fig.save(args.out / 'abc_scores.png')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('rows', 'labels', 'crops', 'onnx', 'out', 'rgb_root', 'metrics'):
        ap.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(args.rows)))
    labels = json.loads(args.labels.read_text())['labels']
    crops = json.loads(args.crops.read_text())
    metrics = json.loads(args.metrics.read_text())
    score_figure(args, rows, labels, metrics)
    how_figure(args, rows, labels, crops)


if __name__ == '__main__':
    main()
