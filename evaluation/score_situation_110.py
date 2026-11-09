"""상황 분석 답을 110장 사용자 확인 정답과 비교한다. 문장에 사람·장비 단어가 있는지로 자동 집계하고(로봇은 자기 자신을 말하는 경우가 많아 장비 단어에서 뺀다), 틀린 사진을 시트로 만든다.

실행: python evaluation/score_situation_110.py --dir results/situation_110_20261106
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics as st

from PIL import Image, ImageDraw, ImageFont

PERSON = re.compile(r'\b(person|people|worker|workers|man|woman|men|women|pedestrian|operator|staff)\b', re.I)
EQUIP = re.compile(r'\b(forklift|forklifts|cart|carts|trolley|amr|agv|pallet jack|pallet truck|hand truck|truck|vehicle|vehicles|tugger)\b', re.I)


NEGATED = re.compile(r"\b(no|not|without|neither|nor)\b[^.,;|]*", re.I)


def text(row):
    """부정 표현 뒤 구절은 뺀다. 'no people or equipment'를 사람 언급으로 세지 않기 위해서다."""
    p = row['parsed'] or {}
    return NEGATED.sub(' ', ' | '.join(str(p.get(k, '')) for k in ('see', 'implication', 'situation')))


def local(path):
    return re.sub(r'^/mnt/c/', 'C:/', path)


def words(a, b):
    x, y = set(re.findall(r'[a-z]+', a.lower())), set(re.findall(r'[a-z]+', b.lower()))
    return len(x & y) / max(len(x | y), 1)


def score(rows, field, pattern):
    pres = [r for r in rows if r['states'][field] == 'present']
    none = [r for r in rows if r['states'][field] == 'not_observed']
    return pres, none, sum(bool(pattern.search(text(r))) for r in pres), sum(bool(pattern.search(text(r))) for r in none)


def sheet(rows, title, path):
    font, bold = ImageFont.truetype('malgun.ttf', 13), ImageFont.truetype('malgunbd.ttf', 14)
    W, H = 256, 160
    im = Image.new('RGB', (1000, 40 + len(rows) * (H + 8)), 'white')
    d = ImageDraw.Draw(im)
    d.text((8, 8), title, fill='black', font=ImageFont.truetype('malgunbd.ttf', 22))
    for i, r in enumerate(rows):
        y = 40 + i * (H + 8)
        pic = Image.open(local(r['path'])).convert('RGB')
        pic.thumbnail((W, H))
        im.paste(pic, (0, y))
        s = r['states']
        d.text((W + 8, y + 2), f"{r['id']} 정답 사람={s['people']} 장비={s['equipment']} 경로={s['path']}", fill='#06c', font=bold)
        p = r['parsed'] or {}
        line = y + 22
        for key in ('see', 'implication', 'situation', 'expected'):
            value = f"{key}: {p.get(key)}"
            for j in range(0, min(len(value), 200), 92):
                d.text((W + 8, line), value[j:j + 92], fill='black', font=font)
                line += 16
    im.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dir', type=Path, required=True)
    d = ap.parse_args().dir
    for m in ('2b', '4b'):
        rows = json.loads((d / f'rows_{m}.json').read_text(encoding='utf-8'))['rows']
        ms = sorted(r['ms'] for r in rows)
        print(m, len(rows), dict(Counter(r['status'] for r in rows)), '시간 중앙', round(st.median(ms)), 'P95', round(ms[int(.95 * (len(ms) - 1))]), '최대', round(ms[-1]), '답 토큰', st.median(r['output_tokens'] for r in rows))
        ok = [r for r in rows if r['parsed']]
        print('  expected', dict(Counter(str(r['parsed'].get('expected')) for r in ok).most_common()))
        print('  로봇 언급', sum(bool(re.search(r'\brobot', text(r), re.I)) for r in ok), 'see·situation 단어 겹침 중앙', round(st.median(words(str(r['parsed'].get('see')), str(r['parsed'].get('situation'))) for r in ok), 2))
        for field, pattern, name in (('people', PERSON, '사람'), ('equipment', EQUIP, '장비')):
            pres, none, hit, fake = score(rows, field, pattern)
            print(f'  {name}: 있는 장 {len(pres)} 중 언급 {hit}, 없는 장 {len(none)} 중 언급 {fake}')
        wrong = [r for r in rows if (r['states']['people'] == 'present') != bool(PERSON.search(text(r))) and r['states']['people'] in ('present', 'not_observed')]
        wrong += [r for r in rows if r not in wrong and (r['states']['equipment'] == 'present') != bool(EQUIP.search(text(r))) and r['states']['equipment'] in ('present', 'not_observed')]
        print('  어긋난 장', len(wrong))
        sheet(rows[10:22], f'{m.upper()} 답 표본 12장', d / f'sample_{m}.jpg')
        sheet(wrong[:18], f'{m.upper()} 사람·장비가 정답과 어긋난 사진 {min(len(wrong), 18)}장', d / f'mismatch_{m}.jpg')
    print(Counter(r['states']['people'] for r in rows), Counter(r['states']['equipment'] for r in rows))


if __name__ == '__main__':
    main()
