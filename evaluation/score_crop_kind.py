"""다섯 종류 질문 채점. 기존 목록 답도 같은 묶음으로 다시 채점해 비교한다.

정답(Claude 판정, 사용자 확인 전): objects는 score_crop_objects_choice.truth, crop110은 crop_110_labels를 종류로 옮긴다.
crop110의 기타 5개는 실행 전에 사진을 보고 RELABEL로 다시 정했다(원뿔·선풍기 item, 안내문 other 또는 structure, 빨간 받침 item 또는 structure).
실행: python evaluation/score_crop_kind.py --objects results/vlm_crop_objects_20261102 --crop110 results/vlm_crop_110_20261105 --dir results/vlm_crop_kind_20261105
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
from evaluation.score_crop_objects_choice import truth, tracks, voted

KIND_OF = {'person': 'person', **{w: 'vehicle' for w in ('robot', 'cart', 'forklift')},
           **{w: 'item' for w in ('box', 'pallet', 'drum', 'bag', 'bin', 'shelf', 'rack', 'desk', 'chair', 'monitor', 'plant', 'cable', 'machine')},
           **{w: 'structure' for w in ('wall', 'door', 'pillar', 'barrier')}, 'other': 'other', 'unknown': 'other'}
RELABEL = {39: {'item'}, 96: {'other', 'structure'}, 109: {'item'}, 140: {'item', 'structure'}, 152: {'item', 'structure'}}


def kind(word):
    return KIND_OF.get(word, word)


def answers(path):
    return {r['crop']: r['answer'] for r in json.loads(Path(path).read_text())['rows']}


def line(name, cases, ans):
    ok = sum(ans[c] in t for c, t, _ in cases)
    print(f'{name:22s} {ok}/{len(cases)}  답 분포 {dict(Counter(ans[c] for c, _, _ in cases).most_common())}')


def confusion(cases, ans):
    table = {}
    for c, t, g in cases:
        if ans[c] not in t:
            table.setdefault(g, Counter())[ans[c]] += 1
    print('  틀린 답', {g: dict(v.most_common()) for g, v in table.items()})


def by_group(cases, ans):
    total = Counter(g for _, _, g in cases)
    print('  ', {g: f"{sum(ans[c] in t for c, t, h in cases if h == g)}/{n}" for g, n in total.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--objects', type=Path, required=True)
    ap.add_argument('--crop110', type=Path, required=True)
    ap.add_argument('--dir', type=Path, required=True)
    a = ap.parse_args()
    judged = json.loads((a.objects / 'vlm_judged.json').read_text(encoding='utf-8'))['rows']
    cases = [(r['crop'], {kind(w) for w in truth(r)}, r['truth_group'].split('(')[0]) for r in judged if truth(r)]
    old = {c: kind(w) for c, w in answers(a.objects / 'vlm_BCR.json').items()}
    new, rev = answers(a.dir / 'kind_objects_forward.json'), answers(a.dir / 'kind_objects_reverse.json')
    tid = tracks(judged)
    print('== 10/30 물체(깊이 사실 있음)')
    for name, ans in (('기존 목록', old), ('다섯 종류', new), ('다섯 종류 뒤집기', rev),
                      ('기존 목록 +다수결', voted(judged, old, tid)), ('다섯 종류 +다수결', voted(judged, new, tid))):
        line(name, cases, ans)
        by_group(cases, ans)
    confusion(cases, new)
    nodoor = [x for x in cases if x[2] != 'door']
    line('문 제외 기존', nodoor, old)
    line('문 제외 다섯 종류', nodoor, new)
    print('순서로 바뀐 답', sum(new[c] != rev[c] for c, _, _ in cases), '/', len(cases))

    selected = json.loads((a.crop110 / 'selected.json').read_text())
    cases = []
    for n, (cat, words) in LABELS.items():
        t = RELABEL.get(n) or {kind(w) for w in words}
        cases.append((selected[n]['crop'], t, 'rack' if words == {'rack', 'shelf'} else '/'.join(sorted(t))))
    lists = json.loads((a.crop110 / 'vlm_lists.json').read_text())
    print('== 110장 물체(깊이 사실 없음)')
    new, rev = answers(a.dir / 'kind_crop110_forward.json'), answers(a.dir / 'kind_crop110_reverse.json')
    for name, ans in (('사무실 목록', {r['crop']: kind(r['answer']) for r in lists['office']['rows']}),
                      ('창고 목록', {r['crop']: kind(r['answer']) for r in lists['warehouse']['rows']}),
                      ('다섯 종류', new), ('다섯 종류 뒤집기', rev)):
        line(name, cases, ans)
        by_group(cases, ans)
    confusion(cases, new)
    print('순서로 바뀐 답', sum(new[c] != rev[c] for c, _, _ in cases), '/', len(cases))
    for f in sorted(a.dir.glob('kind_*.json')):
        ms = sorted(r['ms'] for r in json.loads(f.read_text())['rows'])
        print(f.stem, f'중앙 {st.median(ms):.0f}ms p95 {ms[int(.95 * (len(ms) - 1))]:.0f}ms')


if __name__ == '__main__':
    main()
