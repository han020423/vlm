"""채점 결과 그림: 정답(찾음 초록·놓침 빨강), 예측(맞음 파랑·3m 이내 틀림 주황·3m 밖 회색). 실행: python evaluation/score_objects_render.py <방식 amr|v5> <프레임 태그> <출력 jpg> [--thr 0.5]"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_objects_gt import GT, ROOT, V5, NEAR, match, predictions, near


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('method')
    ap.add_argument('tag')
    ap.add_argument('out')
    ap.add_argument('--thr', type=float, default=0.5)
    args = ap.parse_args()
    frames = [f for f in json.loads((GT / 'frames.json').read_text())['frames'] if f['name'].startswith(args.tag + '_')]
    gt = json.loads((GT / 'gt_all.json').read_text())
    v5 = {t: {x['frame']: x for x in json.loads((ROOT / 'results/sam_depth_objects_20261102/v5' / d / 'frames.json').read_text())} for t, d in V5.items()}
    try:
        font = ImageFont.truetype('malgun.ttf', 14)
    except OSError:
        font = ImageFont.load_default()
    tiles = []
    for f in frames:
        preds = predictions(f, args.method, v5[args.tag])
        gts = gt[f['name']]
        m = match(preds, gts, args.thr)
        mp = set(m.values())
        im = Image.open(GT / f['rgb']).convert('RGB')
        d = ImageDraw.Draw(im)
        for i, p in enumerate(preds):
            col = (0, 120, 255) if i in mp else ((255, 140, 0) if near(p) else (150, 150, 150))
            d.rectangle(p['box'], outline=col, width=2)
        for j, g in enumerate(gts):
            if g['dist'] > NEAR or g.get('small'):
                continue
            col = (0, 220, 0) if j in m else (255, 0, 0)
            d.rectangle(g['box'], outline=col, width=4)
            d.text((g['box'][0] + 3, g['box'][3] - 18), g['cls'], fill=col, font=font)
        d.rectangle([0, 455, 230, 480], fill=(0, 0, 0))
        d.text((4, 458), f"{f['name']} {args.method}", fill=(255, 255, 255), font=font)
        tiles.append(im.resize((480, 360)))
    sheet = Image.new('RGB', (480 * 4, 360 * ((len(tiles) + 3) // 4)), 'white')
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % 4) * 480, (k // 4) * 360))
    sheet.save(args.out, quality=88)


if __name__ == '__main__':
    main()
