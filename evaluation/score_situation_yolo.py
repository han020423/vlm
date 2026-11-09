"""상황 분석 답: 사진만 vs YOLO 결과 추가를 비교한다. 정답은 110장 사용자 확인값. 문장 단어로 자동 집계한다.

실행: python evaluation/score_situation_yolo.py --dir results/situation_110_20261106
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.score_situation_110 import EQUIP, PERSON, sheet, text

OPEN = re.compile(r'\b(clear path|path ahead is clear|no immediate obstruction|path is clear|can move forward|no obstacles|open floor|empty aisle|no visible obstacles|path clear|clear ahead)\b', re.I)
BLOCK = re.compile(r'\b(block|blocks|blocking|blocked|obstruct|obstructs|obstructed|obstruction ahead|obstacle ahead|in the way|must stop)\b', re.I)
YOLO_PERSON = {'person'}
YOLO_EQUIP = {'AMR', 'cart', 'forklift', 'palletjack'}


def summary(rows):
    ok = [r for r in rows if r['parsed']]
    out = dict(json_ok=sum(r['status'] == 'ok' for r in rows), ms=round(st.median(r['ms'] for r in rows)), tokens=st.median(r['output_tokens'] for r in rows),
               robot=sum(bool(re.search(r'\brobot', ' '.join(str(r['parsed'].get(k, '')) for k in ('see', 'implication', 'situation')), re.I)) for r in ok))
    for field, pattern, name in (('people', PERSON, 'person'), ('equipment', EQUIP, 'equip')):
        out[name + '_recall'] = sum(bool(pattern.search(text(r))) for r in rows if r['states'][field] == 'present')
        out[name + '_false'] = sum(bool(pattern.search(text(r))) for r in rows if r['states'][field] == 'not_observed')
    table = Counter()
    for r in ok:
        s = str(r['parsed'].get('implication'))
        table[(r['states']['path'][:5], 'open' if OPEN.search(s) and not BLOCK.search(s) else 'block' if BLOCK.search(s) else 'other')] += 1
    out['path'] = {f'{a}/{b}': n for (a, b), n in sorted(table.items())}
    out['expected'] = dict(Counter(str(r['parsed'].get('expected')) for r in ok).most_common())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dir', type=Path, required=True)
    d = ap.parse_args().dir
    data = {n: json.loads((d / f'rows_{n}.json').read_text(encoding='utf-8'))['rows'] for n in ('2b', '2b_yolo', '4b', '4b_yolo')}
    results = {n: summary(r) for n, r in data.items()}
    for n, r in results.items():
        print(n, r)
    source = {f"{r['set']}_{r['number']:02d}": r for r in json.loads((ROOT / 'results/people_equipment_compare_20261105/rows_110.json').read_text(encoding='utf-8'))}
    rows = data['2b_yolo']
    for field, names, label in (('people', YOLO_PERSON, 'YOLO 사람'), ('equipment', YOLO_EQUIP, 'YOLO 장비')):
        hit = sum(bool(names & set(source[r['id']]['names'])) for r in rows if r['states'][field] == 'present')
        fake = sum(bool(names & set(source[r['id']]['names'])) for r in rows if r['states'][field] == 'not_observed')
        print(label, '있는 장 언급', hit, '없는 장 잘못', fake)
    four = data['4b_yolo']
    sheet(four[10:22], '4B + YOLO 답 표본 12장 (사진만 시험과 같은 사진)', d / 'sample_4b_yolo.jpg')
    wrong = [r for r in four if (r['states']['people'] == 'not_observed' and PERSON.search(text(r))) or (r['states']['equipment'] == 'not_observed' and EQUIP.search(text(r)))]
    print('4B+YOLO 잘못 언급', len(wrong), [(r['id'], r['detected']) for r in wrong][:12])
    sheet(wrong[:12], '4B + YOLO: 없는 사람·장비를 말한 사진', d / 'false_4b_yolo.jpg')
    (d / 'compare_yolo.json').write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
