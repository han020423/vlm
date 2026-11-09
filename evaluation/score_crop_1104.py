"""11/04 재생 채점: 기존 이름 질문을 카테고리로 묶은 답과 카테고리 질문의 답을 비교한다.

실행: python evaluation/score_crop_1104.py --dir results/vlm_crop_1104_20261105
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.crop_1104_labels import truth
from evaluation.score_crop_kind import kind

HAN = {'person': '사람', 'vehicle': '운반장비', 'item': '놓인물체', 'structure': '건물구조', 'other': '기타'}


def answers(path):
    return {(r['frame'], n['id']): kind(n['name']) for r in json.loads(path.read_text())['rows'] for n in r['named']}


def sheet(rows, title, path, cols=7, w=190, h=190):
    n = (len(rows) + cols - 1) // cols
    im = Image.new('RGB', (cols * w, 44 + n * h), 'white')
    d = ImageDraw.Draw(im)
    d.text((10, 8), title, fill='black', font=ImageFont.truetype('malgunbd.ttf', 24))
    font = ImageFont.truetype('malgun.ttf', 15)
    for i, (crop, t, a) in enumerate(rows):
        px, py = i % cols * w, 44 + i // cols * h
        c = Image.open(crop).convert('RGB')
        c.thumbnail((w - 10, h - 50))
        im.paste(c, (px + 5, py + 2))
        d.text((px + 5, py + h - 46), '정답 ' + '/'.join(HAN[x] for x in sorted(t)), fill='#0a6', font=font)
        d.text((px + 5, py + h - 26), '답 ' + HAN.get(a, a), fill='#d00', font=font)
    im.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dir', type=Path, required=True)
    d = ap.parse_args().dir
    items = json.loads((d / 'manifest.json').read_text())['items']
    base, cat = answers(d / 'replay_base.json'), answers(d / 'replay_category.json')
    rows = [(n, it, truth(n)) for n, it in enumerate(items)]
    good = [(n, it, t) for n, it, t in rows if t]
    print(f'물체 {len(rows)}, 나쁜 크롭 {len(rows) - len(good)} ({100 * (len(rows) - len(good)) / len(rows):.1f}%)')
    group = lambda t: 'both' if len(t) > 1 else next(iter(t))
    for name, ans in (('기존 질문', base), ('카테고리 질문', cat)):
        ok = sum(ans[it['frame'], it['id']] in t for _, it, t in good)
        by = {}
        for _, it, t in good:
            c = by.setdefault(group(t), Counter())
            c['n'] += 1
            c['ok'] += ans[it['frame'], it['id']] in t
        print(f"{name}: {ok}/{len(good)} {100 * ok / len(good):.1f}% (나쁜 크롭 포함 {100 * ok / len(rows):.1f}%)", {g: f"{v['ok']}/{v['n']}" for g, v in by.items()},
              '사람오답', sum(ans[it['frame'], it['id']] == 'person' and 'person' not in t for _, it, t in good),
              '운반오답', sum(ans[it['frame'], it['id']] == 'vehicle' and 'vehicle' not in t for _, it, t in good),
              '답 분포', dict(Counter(ans[it['frame'], it['id']] for _, it, _ in rows)))
        wrong = Counter((group(t), ans[it['frame'], it['id']]) for _, it, t in good if ans[it['frame'], it['id']] not in t)
        print('  틀린 답', dict(wrong.most_common()))
    wrong = [(d / 'crops' / it['crop'], t, cat[it['frame'], it['id']]) for _, it, t in good if cat[it['frame'], it['id']] not in t]
    sheet(wrong, f'11/04 재생: 카테고리 질문이 틀린 {len(wrong)}개', d / 'category_wrong.jpg')


if __name__ == '__main__':
    main()
