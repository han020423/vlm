"""깊이 막힘(D, src/blocking.BlockTracker)을 기록 물체 결과에 프레임마다 흘려 이벤트 시각을 본다(개발 PC, 모델 없음).

자료: results/full_replay_20261111/objects.jsonl(노트북 기록 6세션, 약 1초 간격, K = amr scene camera_k × 0.8)
      data/laptop_live_20261112 IPC record/objects.jsonl(오늘 실시간 Jetson 물체 결과 전부, K = meta camera_k).
정답: results/depth_hint_20261112/labels_*.json(3초마다 판단 장면, a 이상 / n 정상 / null 애매). 이벤트 시각에서
      3초 안 가장 가까운 판단 장면 정답으로 맞음·헛알람·애매를 가르고, 진짜 이상 사건(연속 a 장면 묶음)마다 잡혔는지 본다.
실행: python evaluation/run_block_replay.py --out results/block_replay_20261112
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.blocking import BlockTracker

FULL = ROOT/'results/full_replay_20261111'
REC = ROOT/'data/laptop_all_20261111/amr'
TODAY = ROOT/'data/laptop_live_20261112/ipc/ipc_20261112_101607_256384/record'
LAB = ROOT/'results/depth_hint_20261112'


def sessions():
    """세션 이름 → (K, [(stamp_ns, 물체 목록)] 시각 순)."""
    by = {}
    for line in (FULL/'objects.jsonl').open(encoding='utf-8'):
        r = json.loads(line)
        by.setdefault(r['session'], []).append((r['stamp'], r['yolo'] + r['ipc']))
    out = {}
    for s, rows in by.items():
        rows.sort(key=lambda t: t[0])
        k = json.loads((REC/s/f'{rows[0][0]}_scene.json').read_text())['camera_k']
        out[s] = ([v * .8 if i in (0, 2, 4, 5) else v for i, v in enumerate(k)], rows)
    rows = sorted((r['stamp_ns'], r['objects']) for r in (json.loads(l) for l in (TODAY/'objects.jsonl').open(encoding='utf-8')))
    meta = json.loads(next(TODAY.glob('*_meta.json')).read_text())
    out['today'] = (meta['camera_k'], rows)
    return out


def scenes():
    """판단 장면: 세션 → [(끝 장 stamp, 정답)]."""
    labels = {}
    for name in ('labels_replay.json', 'labels_today.json', 'labels_more.json'):
        labels.update(json.loads((LAB/name).read_text()))
    out = {}
    for key, lab in labels.items():
        s, stamp = ('today', key[6:]) if key.startswith('today_') else key.rsplit('_', 1)
        out.setdefault(s, []).append((int(stamp), lab))
    return {s: sorted(v) for s, v in out.items()}


def episodes(rows):
    """연속 a 장면(사이 정상·애매 없이) 묶음 → [(첫 stamp, 끝 stamp)]."""
    eps, cur = [], None
    for stamp, lab in rows:
        if lab == 'a':
            cur = [stamp, stamp] if cur is None else [cur[0], stamp]
        elif cur is not None:
            eps.append(tuple(cur))
            cur = None
    if cur is not None:
        eps.append(tuple(cur))
    return eps


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT/'config/ipc_vlm.json').read_text())['jetson']['block']
    labs = scenes()
    events, summary = [], dict(hit=0, false=0, ambiguous=0, episodes=0, caught=0)
    for s, (k, rows) in sessions().items():
        tr = BlockTracker.from_config(cfg)
        sc = labs.get(s, [])
        for stamp, objs in rows:
            out = tr.update(stamp, objs, k)
            if out['transition'] in ('suspect', 'blocked', 'cleared'):
                near = [(abs(t - stamp), lab) for t, lab in sc if abs(t - stamp) <= 3e9]
                lab = min(near)[1] if near else '?'
                events.append(dict(out, session=s, t_s=round((stamp - rows[0][0]) / 1e9, 1), label=lab))
        eps = episodes(sc)
        blocked = [e for e in events if e['session'] == s and e['transition'] == 'blocked']
        for first, last in eps:
            hits = [e for e in blocked if first - 3e9 <= e['stamp_ns'] <= last + 3e9]
            summary['episodes'] += 1
            summary['caught'] += bool(hits)
            summary.setdefault('episode_rows', []).append(dict(session=s, start_s=round((first - rows[0][0]) / 1e9, 1),
                                                               end_s=round((last - rows[0][0]) / 1e9, 1),
                                                               event_s=hits[0]['t_s'] if hits else None))
        for e in blocked:
            in_ep = any(f - 3e9 <= e['stamp_ns'] <= l + 3e9 for f, l in eps)
            e['result'] = 'hit' if in_ep else {'n': 'false', None: 'ambiguous', 'a': 'hit'}.get(e['label'], 'unlabeled')
            summary[e['result']] = summary.get(e['result'], 0) + 1
    with (a.out/'events.jsonl').open('w', encoding='utf-8') as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + '\n')
    (a.out/'summary.json').write_text(json.dumps(dict(config=cfg, **summary), ensure_ascii=False, indent=1), encoding='utf-8')
    for e in events:
        o = e['object'] or {}
        print(e['session'][:15], e['t_s'], e['transition'], e['block_id'], o.get('class_id'), o.get('distance_m'), e['held_s'], e['label'], e.get('result', ''))
    print(json.dumps({k: v for k, v in summary.items()}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
