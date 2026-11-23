"""등록 이름 정하기(NameVote) 오프라인 재생(11/23): Jetson 점수 기록(scores_log)으로 규칙별 이름 지연·끊김·바뀜을 비교한다.

기록: jetson_objects_scores.yaml의 scores_log(프레임마다 비교한 물체의 {이름: 유사도}). 비교한 물체만 남아 있어서,
물체가 보이는 구간은 그 번호를 처음~마지막으로 비교한 사이로 보고, 비교하지 않은 프레임은 held(forget_s)로 이름을 이어 본다.
지표(번호별, 비교 min_compares번 이상인 번호만):
- first_s: 처음 비교 → 처음 이름까지(초). 끝까지 이름이 안 붙으면 따로 셈
- drops: 이름이 있다가 없어진 횟수(원인: clear = 점수가 지우는 기준 아래, forget = 비교 없이 forget_s 지남)
- switches: 다른 이름으로 바뀐 횟수, named_frac: 보이는 구간 중 이름이 붙어 있던 비율
실행: python evaluation/replay_name_vote.py --log data/name_scores_20261116/scores.jsonl
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.objects.names import NameVote  # noqa: E402

VARIANTS = {
    'now': dict(threshold=.67, clear=.56),                      # 지금 배포(name_clear 기본 0.56, 평균 3번)
}


def replay(rows, vote, min_compares=5):
    """rows: 한 세션(시간순). 돌려줌: 번호별 지표 dict."""
    per = defaultdict(lambda: dict(first=None, last=None, compares=0, named_at=None, drops_clear=0, drops_forget=0,
                                   switches=0, named_t=0.0, seen_t=0.0, prev=None, prev_t=None))
    span = {}
    for r in rows:
        for o in r['objects']:
            span.setdefault(o['id'], [r['stamp_ns'], r['stamp_ns']])[1] = r['stamp_ns']
    for r in rows:
        t = r['stamp_ns'] / 1e9
        compared = {o['id']: o for o in r['objects']}
        for key, (a, b) in span.items():
            if not a <= r['stamp_ns'] <= b:
                continue
            m = per[key]
            if key in compared:
                name, _ = vote.update(key, compared[key]['scores'], t)
                m['compares'] += 1
                cause = 'clear'
            else:
                held = vote.held(key, t)
                name = held[0] if held else None
                cause = 'forget'
            if m['first'] is None:
                m['first'] = t
            if m['prev_t'] is not None:
                dt = t - m['prev_t']
                m['seen_t'] += dt
                m['named_t'] += dt if m['prev'] else 0.0
            if name and m['named_at'] is None:
                m['named_at'] = t
            if m['prev'] and not name:
                m['drops_' + cause] += 1
            if m['prev'] and name and name != m['prev']:
                m['switches'] += 1
            m['prev'], m['prev_t'] = name, t
        vote.forget(t)
    return {k: m for k, m in per.items() if m['compares'] >= min_compares}


def summary(results):
    tracks = [m for res in results for m in res.values()]
    named = [m for m in tracks if m['named_at'] is not None]
    first = sorted(m['named_at'] - m['first'] for m in named)
    seen = sum(m['seen_t'] for m in tracks) or 1.0
    return dict(tracks=len(tracks), named=len(named),
                first_median_s=round(statistics.median(first), 2) if first else None,
                first_over3s=sum(1 for f in first if f > 3), first_max_s=round(first[-1], 1) if first else None,
                drops_clear=sum(m['drops_clear'] for m in tracks), drops_forget=sum(m['drops_forget'] for m in tracks),
                switches=sum(m['switches'] for m in tracks),
                named_frac=round(sum(m['named_t'] for m in tracks) / seen, 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--log', type=Path, required=True)
    ap.add_argument('--min-compares', type=int, default=5)
    a = ap.parse_args()
    rows = [json.loads(l) for l in a.log.open(encoding='utf-8')]
    sessions = defaultdict(list)
    for r in rows:
        sessions[r['source']].append(r)
    for name, kw in VARIANTS.items():
        res = [replay(sorted(s, key=lambda r: r['stamp_ns']), NameVote(**kw), a.min_compares) for s in sessions.values()]
        print(name, kw, summary(res))


if __name__ == '__main__':
    main()
