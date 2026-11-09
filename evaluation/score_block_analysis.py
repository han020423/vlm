"""막힘 분석 결과(rows_*.json)를 사용자 확정 정답(labels_block_scenes.json)과 비교한다.

- 막힘: 정답 yes/no 장면만(unclear 제외). 모델 unclear·형식 오류는 틀림.
- 원인: 정답 막힘(yes) 장면의 주된 원인 일치.
- 옆 틈: 정답 막힘이고 옆 틈이 unclear가 아닌 장면.
- 참고 기준: 깊이 표시(통로 안 탐지 물체가 하나라도 있으면 막힘).
실행: python evaluation/score_block_analysis.py --names 2b 4b 8b_fp8
"""
import argparse
import collections
import json
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--names', nargs='+', required=True)
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/block_scenes_20261029/labels_block_scenes.json')
    parser.add_argument('--results', type=Path, default=ROOT / 'results/block_scenes_20261029')
    args = parser.parse_args()
    gt = json.loads(args.labels.read_text(encoding='utf-8'))['labels']
    summary = {}
    depth_done = False
    for name in args.names:
        doc = json.loads((args.results / f'rows_{name}.json').read_text(encoding='utf-8'))
        rows = {r['id']: r for r in doc['rows']}
        s = collections.Counter()
        per_cause = collections.defaultdict(lambda: [0, 0])
        wrong = []
        for k, g in gt.items():
            if k not in rows:  # v2는 정답 막힘 장면만 돌린다
                continue
            r = rows[k]
            p = r['parsed'] or {}
            s['json_ok'] += r['status'] == 'ok'
            if g['blocked'] in ('yes', 'no'):
                s['blocked_n'] += 1
                ok = p.get('blocked') == g['blocked']
                s['blocked_ok'] += ok
                s[f"blocked_{g['blocked']}->{p.get('blocked')}"] += 1
                if not ok:
                    wrong.append(f"{k} 막힘 {g['blocked']}→{p.get('blocked')}")
                if not depth_done:
                    s['depth_ok'] += (len(r['marks']) > 0) == (g['blocked'] == 'yes')
            if g['blocked'] == 'yes':
                s['cause_n'] += 1
                if doc.get('prompt_version') != 'v2':
                    s['said_blocked'] += p.get('blocked') == 'yes'
                c_ok = p.get('main_cause') == g['cause']
                s['cause_ok'] += c_ok
                per_cause[g['cause']][0] += c_ok
                per_cause[g['cause']][1] += 1
                if not c_ok:
                    wrong.append(f"{k} 원인 {g['cause']}→{p.get('main_cause')}")
                if g['gap'] != 'unclear':
                    s['gap_n'] += 1
                    s['gap_ok'] += p.get('side_gap') == g['gap']
        ms = [r['ms'] for r in doc['rows']]
        summary[name] = dict(prompt_version=doc.get('prompt_version', 'v1'),
                             blocked=f"{s['blocked_ok']}/{s['blocked_n']}" if doc.get('prompt_version') != 'v2' else '깊이가 정함',
                             cause=f"{s['cause_ok']}/{s['cause_n']}",
                             side_gap=f"{s['gap_ok']}/{s['gap_n']}", json_ok=f"{s['json_ok']}/{len(rows)}",
                             blocked_confusion={k[8:]: v for k, v in s.items() if k.startswith('blocked_') and '->' in k},
                             cause_by_class={c: f'{a}/{b}' for c, (a, b) in sorted(per_cause.items())},
                             ms_mean=round(st.mean(ms)), ms_median=round(st.median(ms)), peak_gpu_gb=round(doc['peak_gpu_gb'], 2),
                             wrong=wrong)
        if not depth_done and doc.get('prompt_version') != 'v2':
            summary['depth_marks_reference'] = dict(blocked=f"{s['depth_ok']}/{s['blocked_n']}")
            depth_done = True
    out = args.results / ('score_' + '_'.join(args.names) + '.json')
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    for name, v in summary.items():
        print(name, {k: v[k] for k in v if k not in ('wrong',)})


if __name__ == '__main__':
    main()
