"""확인용 자료를 보정 자료에서 고정한 기준값(thresholds_fixed.json) 그대로 채점한다.

실행: python evaluation/score_person_path_val.py --margins <margins.json> --labels <labels_val.json> --thresholds <thresholds_fixed.json>
"""
import argparse
import collections
import json
from pathlib import Path
import statistics as st


def auc(pos, neg):
    return sum((a > b) + .5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg)) if pos and neg else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--margins', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--thresholds', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    rows = json.loads(args.margins.read_text())
    doc = json.loads(args.labels.read_text(encoding='utf-8'))
    labels = doc['labels']
    th = json.loads(args.thresholds.read_text(encoding='utf-8-sig'))['thresholds']
    summary = dict(labeled=len(labels), unclear=len(doc.get('unclear', [])), gt=dict(collections.Counter(labels.values())))
    for v in sorted({r['variant'] for r in rows}, key=list(th).index):
        rs = [r for r in rows if r['variant'] == v and r['file'] in labels]
        pred = ['yes' if r['margin'] > th[v] else 'no' for r in rs]
        summary[v] = dict(threshold=th[v], frames=len(rs),
                          raw_correct=sum((r['answer'] == 'yes') == (labels[r['file']] == 'yes') for r in rs),
                          fixed_correct=sum(p == labels[r['file']] for p, r in zip(pred, rs)),
                          fixed_confusion=dict(collections.Counter(f"{labels[r['file']]}->{p}" for p, r in zip(pred, rs))),
                          auc=auc([r['margin'] for r in rs if labels[r['file']] == 'yes'], [r['margin'] for r in rs if labels[r['file']] == 'no']),
                          ms_mean=st.mean(r['ms'] for r in rs) if all('ms' in r for r in rs) else None)
    text = json.dumps(summary, indent=1)
    if args.out:
        args.out.write_text(text)
    print(text)


if __name__ == '__main__':
    main()
