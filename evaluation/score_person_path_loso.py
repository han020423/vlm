"""정답을 고른 모든 자료를 합쳐 기록(세션) 하나씩 빼고 채점한다.

각 세션마다: 나머지 세션의 프레임으로 기준값(logP(yes)-logP(no) 문턱)을 고르고, 뺀 세션 프레임을 그 값으로 판정한다.
같은 세션의 비슷한 프레임이 기준값 선택과 채점에 함께 들어가지 않는다.
세션 이름은 frames.json의 scene 경로(기록 폴더 이름)에서 읽는다.
실행: python evaluation/score_person_path_loso.py --set <frames.json> <margins.json> <labels.json> [--set ...] --out <파일>
"""
import argparse
import collections
import json
from pathlib import Path


def best_threshold(rows):
    ts = sorted({r['margin'] for r in rows})
    cands = [ts[0] - 1] + [(a + b) / 2 for a, b in zip(ts, ts[1:])] + [ts[-1] + 1]
    # 같은 정답 수면 0에 가까운 값(보정이 작은 쪽)을 고른다
    return max(cands, key=lambda t: (sum((r['margin'] > t) == r['gt'] for r in rows), -abs(t)))


def auc(rows):
    pos = [r['margin'] for r in rows if r['gt']]
    neg = [r['margin'] for r in rows if not r['gt']]
    return sum((a > b) + .5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg)) if pos and neg else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--set', nargs=3, action='append', required=True, metavar=('FRAMES', 'MARGINS', 'LABELS'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--common', nargs='+', help='이 안들이 모두 있는 프레임만으로 이 안들끼리 비교한다')
    args = parser.parse_args()
    rows = []
    for frames_path, margins_path, labels_path in args.set:
        session = {f['file']: Path(f['scene']).parent.name for f in json.loads(Path(frames_path).read_text())}
        labels = json.loads(Path(labels_path).read_text(encoding='utf-8'))['labels']
        for r in json.loads(Path(margins_path).read_text()):
            if r['file'] in labels and r['margin'] is not None:
                rows.append(dict(key=f"{Path(frames_path).parent.name}/{r['file']}", session=session[r['file']],
                                 variant=r['variant'], margin=r['margin'], answer=r['answer'], gt=labels[r['file']] == 'yes'))
    if args.common:
        keys = set.intersection(*({r['key'] for r in rows if r['variant'] == v} for v in args.common))
        rows = [r for r in rows if r['variant'] in args.common and r['key'] in keys]
    summary = {}
    for v in sorted({r['variant'] for r in rows}):
        rs = [r for r in rows if r['variant'] == v]
        sessions = sorted({r['session'] for r in rs})
        correct, per_session = 0, {}
        for s in sessions:
            test = [r for r in rs if r['session'] == s]
            t = best_threshold([r for r in rs if r['session'] != s])
            ok = sum((r['margin'] > t) == r['gt'] for r in test)
            correct += ok
            per_session[s] = dict(frames=len(test), correct=ok, threshold=round(t, 2))
        summary[v] = dict(frames=len(rs), sessions=len(sessions), gt_yes=sum(r['gt'] for r in rs),
                          raw_correct=sum((r['answer'] == 'yes') == r['gt'] for r in rs),
                          loso_correct=correct, auc=auc(rs), threshold_all=round(best_threshold(rs), 2),
                          per_session=per_session)
    order = sorted(summary, key=lambda v: -summary[v]['loso_correct'])
    text = json.dumps({v: summary[v] for v in order}, indent=1)
    if args.out:
        args.out.write_text(text)
    for v in order:
        s = summary[v]
        print(f"{v:5s} 답그대로 {s['raw_correct']}/{s['frames']}  세션빼고 {s['loso_correct']}/{s['frames']}  AUC {s['auc']:.3f}  전체기준값 {s['threshold_all']}")


if __name__ == '__main__':
    main()
