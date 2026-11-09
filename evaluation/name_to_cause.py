"""모델이 낸 물체 이름을 프로그램이 원인 분류로 바꿔 다시 채점한다(후처리 시험).

주된 원인 = 모델 objects 중 번호가 가장 작은(가장 가까운) 표시의 이름 → 사전으로 분류.
사전에 없는 이름이면 모델이 고른 category를 쓰고, objects가 비면 모델 main_cause를 쓴다.
사전은 일반 단어 분류다(장면별로 맞춘 것이 아님). 결과를 본 뒤 만든 후처리라 새 자료로 다시 확인해야 한다.
실행: python evaluation/name_to_cause.py --names v2_2b v2_4b v2_8b_fp8
"""
import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORDS = {
    'person': ('person', 'people', 'man', 'woman', 'worker', 'human', 'pedestrian'),
    'vehicle': ('robot', 'amr', 'our_amr', 'mobile robot', 'forklift', 'cart', 'pallet jack', 'palletjack', 'trolley', 'vehicle', 'agv'),
    'cargo': ('box', 'boxes', 'carton', 'cartons', 'cardboard', 'pallet', 'cargo', 'package', 'packages', 'goods', 'crate', 'stack'),
    'structure': ('wall', 'door', 'stairs', 'staircase', 'stair', 'pillar', 'column', 'rack', 'shelf', 'shelving', 'railing', 'partition', 'beam'),
    'floor_hazard': ('mat', 'plate', 'grid', 'grate', 'cable', 'tray', 'hose', 'board'),
    'other': ('desk', 'table', 'chair', 'plant', 'pot', 'flowerpot', 'sofa', 'monitor', 'computer', 'cabinet', 'furniture', 'kiosk', 'bench'),
}
LOOKUP = {w: c for c, ws in WORDS.items() for w in ws}


def category_of(name):
    n = (name or '').strip().lower()
    if n in LOOKUP:
        return LOOKUP[n]
    for w, c in LOOKUP.items():  # 'large plant', 'cardboard box' 같은 두 단어
        if w in n.split() or n.endswith(' ' + w):
            return c
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--names', nargs='+', required=True)
    args = parser.parse_args()
    gt = json.loads((ROOT / 'data/block_scenes_20261029/labels_block_scenes.json').read_text(encoding='utf-8'))['labels']
    for name in args.names:
        rows = {r['id']: r for r in json.loads((ROOT / f'results/block_scenes_20261029/rows_{name}.json').read_text(encoding='utf-8'))['rows']}
        raw_ok = mapped_ok = n = 0
        by = collections.defaultdict(lambda: [0, 0, 0])
        for k, g in gt.items():
            if g['blocked'] != 'yes' or k not in rows:
                continue
            p = rows[k]['parsed'] or {}
            objs = sorted([o for o in p.get('objects') or [] if isinstance(o, dict) and isinstance(o.get('mark'), int)], key=lambda o: o['mark'])
            if objs:
                mapped = category_of(objs[0].get('name')) or objs[0].get('category')
            else:
                mapped = p.get('main_cause')
            n += 1
            raw_ok += p.get('main_cause') == g['cause']
            mapped_ok += mapped == g['cause']
            by[g['cause']][0] += p.get('main_cause') == g['cause']
            by[g['cause']][1] += mapped == g['cause']
            by[g['cause']][2] += 1
        print(f"{name}: 모델 분류 {raw_ok}/{n} → 이름으로 분류 {mapped_ok}/{n} | " +
              ', '.join(f'{c} {a}→{b}/{t}' for c, (a, b, t) in sorted(by.items())))


if __name__ == '__main__':
    main()
