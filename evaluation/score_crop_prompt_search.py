"""물체 종류 질문 개선 시험의 자료 나누기(prepare)와 채점(score).

prepare: 10/30 물체는 같은 물체(track)째, 110장 물체는 번호 순서로 번갈아 dev/holdout으로 나눈다. holdout은 마지막에 한 번만 쓴다.
score: 후보별 점수. 답은 다섯 종류로 묶어 채점하고, 순서로 바뀐 답과 놓인 물체/건물 구조 혼동을 함께 센다. 문은 따로 센다.
실행: python evaluation/score_crop_prompt_search.py prepare --out results/vlm_crop_kind_20261105
      python evaluation/score_crop_prompt_search.py score --items results/vlm_crop_kind_20261105/dev.json --dir results/vlm_crop_kind_20261105/dev
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.crop_110_labels import LABELS
from evaluation.score_crop_kind import kind, RELABEL
from evaluation.score_crop_objects_choice import truth, tracks

OBJ, C110 = Path('results/vlm_crop_objects_20261102'), Path('results/vlm_crop_110_20261105')
PAIR = {'item', 'structure'}
RENAME = {'object': 'item', 'building': 'structure'}


def prepare(out):
    judged = json.loads((OBJ / 'vlm_judged.json').read_text(encoding='utf-8'))['rows']
    facts = json.loads((OBJ / 'facts.json').read_text())
    tid = tracks(judged)
    parts = {0: [], 1: []}
    for r in judged:
        if truth(r):
            parts[tid[r['crop']] % 2].append(dict(key='o:' + r['crop'], set='objects', path=str(OBJ / 'crops' / r['crop']).replace('\\', '/'),
                                                  facts=(facts.get(r['crop']) or {}).get('text'), truth=sorted(kind(w) for w in truth(r)),
                                                  group=r['truth_group'].split('(')[0]))
    selected = json.loads((C110 / 'selected.json').read_text())
    for i, n in enumerate(sorted(LABELS)):
        words = LABELS[n][1]
        parts[i % 2].append(dict(key=f'c:{n}', set='crop110', path=str(C110 / 'crops' / selected[n]['crop']).replace('\\', '/'), facts=None,
                                 truth=sorted(RELABEL.get(n) or {kind(w) for w in words}), group='crop110'))
    for name, i in (('dev', 0), ('holdout', 1)):
        (out / f'{name}.json').write_text(json.dumps(parts[i], indent=0))
        print(name, Counter(x['group'] for x in parts[i]))


def mix(items, ans):
    return sum(ans[x['key']] in PAIR and ans[x['key']] not in x['truth'] and bool(PAIR & set(x['truth'])) for x in items)


def answers(path):
    return {r['key']: RENAME.get(kind(r['answer'].split()[-1]), kind(r['answer'].split()[-1])) for r in json.loads(path.read_text())['rows']}


def score(items, d):
    objs = [x for x in items if x['set'] == 'objects' and x['group'] != 'door']
    doors = [x for x in items if x['group'] == 'door']
    crops = [x for x in items if x['set'] == 'crop110']
    ok = lambda rows, a: sum(a[x['key']] in x['truth'] for x in rows)
    print(f"후보 | 물체{len(objs)} 기본/뒤집기 | 110장{len(crops)} 기본/뒤집기 | 문{len(doors)} | 순서변화 물체/110장 | 혼동 물체/110장 | 기타 | 중앙ms | 사람 AMR 사무실 기둥")
    for f in sorted(d.glob('*_forward.json')):
        name = f.name[:-len('_forward.json')]
        fw, rv = answers(f), answers(d / f'{name}_reverse.json')
        groups = {g: [x for x in objs if x['group'] == g] for g in ('person', 'AMR', 'office', 'pillar')}
        ms = st.median(r['ms'] for r in json.loads(f.read_text())['rows'])
        print(f"{name:12s} | {ok(objs, fw)}/{ok(objs, rv)} | {ok(crops, fw)}/{ok(crops, rv)} | {ok(doors, fw)} | "
              f"{sum(fw[x['key']] != rv[x['key']] for x in objs)}/{sum(fw[x['key']] != rv[x['key']] for x in crops)} | {mix(objs, fw)}/{mix(crops, fw)} | "
              f"{sum(v == 'other' for v in fw.values())} | {ms:.0f} | " + ' '.join(f'{ok(v, fw)}/{len(v)}' for v in groups.values()) +
              f" | 합계 {100 * (ok(objs, fw) + ok(crops, fw)) / (len(objs) + len(crops)):.1f}% 사람오답 {sum(fw[x['key']] == 'person' and 'person' not in x['truth'] for x in items)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=('prepare', 'score'))
    ap.add_argument('--out', type=Path)
    ap.add_argument('--items', type=Path)
    ap.add_argument('--dir', type=Path)
    a = ap.parse_args()
    if a.command == 'prepare':
        prepare(a.out)
    else:
        score(json.loads(a.items.read_text()), a.dir)


if __name__ == '__main__':
    main()
