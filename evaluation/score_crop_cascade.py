"""D_veh2 카테고리 답에 두 번째 질문 규칙을 더해 채점한다.

실행: python evaluation/score_crop_cascade.py --items results/vlm_crop_kind_20261105/dev.json --dir results/vlm_crop_kind_20261105/dev
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.score_crop_prompt_search import answers


RULES = {'카테고리만': lambda a, r, p: a,
         '놓인물체+로봇예 → 운반': lambda a, r, p: 'vehicle' if a == 'item' and r == 'yes' else a,
         '놓인물체+사람예 → 사람': lambda a, r, p: 'person' if a == 'item' and p == 'yes' else a,
         '두 규칙(로봇 먼저)': lambda a, r, p: 'vehicle' if a == 'item' and r == 'yes' else ('person' if a == 'item' and p == 'yes' else a),
         '두 규칙(사람 먼저)': lambda a, r, p: 'person' if a == 'item' and p == 'yes' else ('vehicle' if a == 'item' and r == 'yes' else a),
         '사람예 전체 → 사람': lambda a, r, p: 'person' if p == 'yes' else a,
         '사람예 전체+로봇': lambda a, r, p: 'person' if p == 'yes' else ('vehicle' if a == 'item' and r == 'yes' else a)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--items', type=Path, required=True)
    ap.add_argument('--dir', type=Path, required=True)
    a = ap.parse_args()
    items = json.loads(a.items.read_text())
    base = answers(a.dir / 'D_veh2_forward.json')
    extra = {r['key']: r for r in json.loads((a.dir / 'cascade.json').read_text())}
    print('예 답', Counter(r['robot'] for r in extra.values()), Counter(r['person'] for r in extra.values()))
    scored = [x for x in items if x['group'] != 'door']
    doors = [x for x in items if x['group'] == 'door']
    calls = sum(base[x['key']] == 'item' for x in scored) / len(scored)
    print(f'두 번째 질문이 필요한 비율(놓인물체 답) {calls:.0%}')
    for name, rule in RULES.items():
        ans = {k: rule(v, extra[k]['robot'], extra[k]['person']) for k, v in base.items()}
        ok = sum(ans[x['key']] in x['truth'] for x in scored)
        groups = {g: [x for x in scored if x['group'] == g] for g in ('person', 'AMR', 'office', 'pillar', 'crop110')}
        print(f"{name:20s} {ok}/{len(scored)} {100 * ok / len(scored):.1f}% 문 {sum(ans[x['key']] in x['truth'] for x in doors)}/{len(doors)} "
              + ' '.join(f"{g} {sum(ans[x['key']] in x['truth'] for x in v)}/{len(v)}" for g, v in groups.items())
              + f" 사람오답 {sum(ans[x['key']] == 'person' and 'person' not in x['truth'] for x in items)}"
              + f" 운반오답 {sum(ans[x['key']] == 'vehicle' and 'vehicle' not in x['truth'] for x in items)}")


if __name__ == '__main__':
    main()
