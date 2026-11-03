"""물체 박스 정답을 사진에 그려 확인용 묶음을 만든다(Pillow). 실행: python evaluation/gt_render.py <정답 json> <출력 jpg> [--dir 결과 폴더]"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COL = dict(person=(0, 160, 255), amr=(220, 0, 220), chair=(255, 140, 0), desk=(255, 210, 0), box=(150, 90, 30),
           cabinet=(0, 200, 120), partition=(160, 160, 160), pillar=(120, 120, 255), cart=(255, 60, 60), misc=(255, 255, 255))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('gt')
    ap.add_argument('out')
    ap.add_argument('--dir', default='.')
    ap.add_argument('--cols', type=int, default=4)
    args = ap.parse_args()
    gt = json.load(open(args.gt))
    try:
        font = ImageFont.truetype('malgun.ttf', 15)
    except OSError:
        font = ImageFont.load_default()
    tiles = []
    for name, objs in gt.items():
        im = Image.open(Path(args.dir) / 'rgb' / f'{name}.png').convert('RGB')
        d = ImageDraw.Draw(im)
        for i, o in enumerate(objs):
            c = COL.get(o['cls'], (255, 255, 255))
            d.rectangle(o['box'], outline=c, width=2 if o.get('group') or o.get('small') else 4)
            tag = f"{i} {o['cls']} {o['dist']:.1f}m" + (' G' if o.get('group') else '') + (' s' if o.get('small') else '')
            x, y = o['box'][0] + 3, o['box'][1] + 3
            d.rectangle([x - 1, y - 1, x + 8 * len(tag), y + 17], fill=(0, 0, 0))
            d.text((x, y), tag, fill=c, font=font)
        d.rectangle([0, 455, 140, 480], fill=(0, 0, 0))
        d.text((4, 458), name, fill=(255, 255, 255), font=font)
        tiles.append(im.resize((480, 360)))
    rows = (len(tiles) + args.cols - 1) // args.cols
    sheet = Image.new('RGB', (480 * args.cols, 360 * rows), 'white')
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % args.cols) * 480, (k // args.cols) * 360))
    sheet.save(args.out, quality=88)
    print(args.out, len(tiles))


if __name__ == '__main__':
    main()
