"""물체 사진 보여 주는 방식 비교 자료를 만든다. 원본은 전송과 같은 폭 512 사진이고, 박스는 기존 시험과 같다.

pad50: 박스 둘레 50% 여유로 자르기, blur: 전체 사진에서 박스 바깥 흐리기, red: 전체 사진에 빨간 박스.
실행: python evaluation/crop_views_prepare.py --items results/vlm_crop_kind_20261105/dev.json --out results/vlm_crop_kind_20261105
"""
import argparse
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OBJ, C110 = ROOT / 'results/vlm_crop_objects_20261102', ROOT / 'results/vlm_crop_110_20261105'
SETS = {'old50': ROOT / 'data/evaluation50_states_confirmed_20261014/annotations_user_review_20261016.json',
        'dev60': ROOT / 'data/video_binary_holdout_20261015/annotations_user_review_20261016.json'}
RED, BLUR_RADIUS = (255, 0, 0), 8


def frame_110(item, cache):
    key = item['set'], item['number']
    if key not in cache:
        path = SETS[item['set']]
        im = next(x for x in json.loads(path.read_text(encoding='utf-8'))['images'] if x['number'] == item['number'])
        cache[key] = Image.open(path.parent / im['file']).convert('RGB')
    img = cache[key]
    return img.resize((512, round(img.height * 512 / img.width)), Image.BOX)


def views(img, box):
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * .5, (y2 - y1) * .5
    side = (max(0, round(x1 - px)), max(0, round(y1 - py)), min(img.width, round(x2 + px)), min(img.height, round(y2 + py)))
    inner = tuple(round(v) for v in box)
    blurred = img.filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
    blurred.paste(img.crop(inner), inner[:2])
    marked = img.copy()
    ImageDraw.Draw(marked).rectangle(inner, outline=RED, width=3)
    return {'pad50': img.crop(side), 'blur': blurred, 'red': marked}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--items', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    items = json.loads(a.items.read_text())
    obj = {i['crop']: i for i in json.loads((OBJ / 'manifest.json').read_text())['items']}
    selected = json.loads((C110 / 'selected.json').read_text())
    cache, out = {}, {'pad50': [], 'blur': [], 'red': []}
    for it in items:
        name = it['key'].replace(':', '_').replace('.png', '')
        if it['set'] == 'objects':
            src = obj[it['key'][2:]]
            img, box = Image.open(OBJ / 'frames' / f"f{src['frame']:03d}.png").convert('RGB'), src['box']
        else:
            src = selected[int(it['key'][2:])]
            img, box = frame_110(src, cache), src['box']
        for view, picture in views(img, box).items():
            path = a.out / 'views' / view / f'{name}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            picture.save(path)
            out[view].append({**it, 'path': path.resolve().relative_to(ROOT).as_posix()})
    for view, rows in out.items():
        (a.out / f'{a.items.stem}_{view}.json').write_text(json.dumps(rows, indent=0))
    print({k: len(v) for k, v in out.items()})


if __name__ == '__main__':
    main()
