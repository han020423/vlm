"""run_category_score_choice.py 결과(rows.jsonl) 채점: 정확도, 순서 바뀜, 보류 기준, 시간, 갈린 사진."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

WORDS = ('person', 'vehicle', 'item', 'structure')


def top2(p):
    s = sorted(p.items(), key=lambda x: -x[1])
    return s[0][0], s[0][1] - s[1][1]


def methods(r):
    """방법별 (답, 1·2위 차). 점수가 없으면 None."""
    out = {'gen_a': (r['gen_a']['answer'], None), 'gen_b': (r['gen_b']['answer'], None)}
    pa, pb = r['score_a']['probs'], r['score_b']['probs']
    if pa:
        out['score_a'] = top2(pa)
    if pa and pb:
        out['score_avg'] = top2({w: (pa[w] + pb[w]) / 2 for w in WORDS})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path)
    a = ap.parse_args()
    rows = [json.loads(l) for l in (a.run / 'rows.jsonl').open(encoding='utf-8')]
    res = {}
    for group in ('replay1104', 'live1110', 'recent'):
        g = [r for r in rows if r['group'] == group]
        if not g:
            continue
        m = [methods(r) for r in g]
        s = dict(n=len(g))
        s['order_flip_gen'] = round(np.mean([x['gen_a'][0] != x['gen_b'][0] for x in m]), 3)
        s['order_flip_score'] = round(np.mean([top2(r['score_a']['probs'])[0] != top2(r['score_b']['probs'])[0]
                                               for r in g if r['score_a']['probs'] and r['score_b']['probs']]), 3)
        s['score_matches_gen'] = round(np.mean([x['gen_a'][0] == x.get('score_a', (None,))[0] for x in m]), 3)
        if g[0]['truth']:
            for k in ('gen_a', 'gen_b', 'score_a', 'score_avg'):
                s[f'acc_{k}'] = round(np.mean([x[k][0] in r['truth'] for x, r in zip(m, g) if k in x]), 3)
            for t in (0.1, 0.2, 0.3, 0.4):
                kept = [(x['score_avg'][0] in r['truth']) for x, r in zip(m, g) if 'score_avg' in x and x['score_avg'][1] >= t]
                s[f'abstain_{t}'] = dict(kept=round(len(kept) / len(g), 3), acc=round(float(np.mean(kept)), 3) if kept else None)
            s['always_item'] = round(np.mean(['item' in r['truth'] for r in g]), 3)
            s['per_class'] = {}
            for w in WORDS:
                real = [(x, r) for x, r in zip(m, g) if w in r['truth'] and len(r['truth']) == 1]
                if real:
                    s['per_class'][w] = {k: f"{sum(x[k][0] == w for x, _ in real)}/{len(real)}" for k in ('gen_a', 'score_a', 'score_avg')}
        else:
            s['live_matches_gen_a'] = round(np.mean([x['gen_a'][0] == r['live'] for x, r in zip(m, g)]), 3)
            s['avg_answers'] = dict(collections.Counter(x['score_avg'][0] for x in m if 'score_avg' in x))
            s['gen_answers'] = dict(collections.Counter(x['gen_a'][0] for x in m))
            for t in (0.1, 0.2, 0.3, 0.4):
                s[f'abstain_{t}_kept'] = round(np.mean([x['score_avg'][1] >= t for x in m if 'score_avg' in x]), 3)
        ms = lambda k: [r[k]['ms'] for r in g[3:]]
        s['ms'] = {k: (round(float(np.median(ms(k)))), round(float(np.percentile(ms(k), 95)))) for k in ('gen_a', 'score_a')}
        s['gen_tokens'] = round(float(np.mean([r['gen_a']['tokens'] for r in g])), 2)
        res[group] = s
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (a.run / 'summary.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
