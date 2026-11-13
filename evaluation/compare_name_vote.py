"""Jetson 물체 노드 scores_log(JSONL)로 프레임별 이름 판정과 여러 프레임 이름 정하기(NameVote)를 비교한다.

기록에는 비교한 물체마다 등록 물체별 점수 전체가 있어서, 같은 점수로 두 규칙을 그대로 다시 계산할 수 있다.
지표(정답 없음): 추적 번호별 이름 바뀜 횟수(없음↔이름 포함), 이름이 붙어 있던 비율, 첫 이름까지 걸린 시간.
IPC record 폴더를 주면 이름이 다르게 나온 장면을 잘라 보여 준다(사진이 있는 stamp만).
"""
import argparse
import collections
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.objects.names import NameVote


def frame_rule(scores, threshold):
    best = max(scores, key=scores.get)
    return best if scores[best] >= threshold else None


def summary(tracks):
    flips = sum(sum(1 for a, b in zip(seq, seq[1:]) if a != b) for seq in tracks.values())
    frames = sum(len(seq) for seq in tracks.values())
    named = sum(1 for seq in tracks.values() for n in seq if n)
    wrong_switch = sum(sum(1 for a, b in zip(seq, seq[1:]) if a and b and a != b) for seq in tracks.values())
    return dict(tracks=len(tracks), compares=frames, flips=flips, flips_per_100=round(100 * flips / max(frames, 1), 1),
                name_to_name=wrong_switch, named_share=round(named / max(frames, 1), 3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('scores_log', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--record', type=Path, help='IPC record 폴더(장면 사진용)')
    parser.add_argument('--threshold', type=float, default=0.61)
    parser.add_argument('--clear', type=float, default=0.56)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = sorted((json.loads(l) for l in args.scores_log.open(encoding='utf-8') if l.strip()), key=lambda r: r['stamp_ns'])
    vote = NameVote(threshold=args.threshold, clear=args.clear)
    before, after = collections.defaultdict(list), collections.defaultdict(list)
    first = {}
    changed = []
    for r in rows:
        t = r['stamp_ns'] / 1e9
        for o in r['objects']:
            a = frame_rule(o['scores'], args.threshold)
            b, _ = vote.update(o['id'], o['scores'], t)
            before[o['id']].append(a)
            after[o['id']].append(b)
            f = first.setdefault(o['id'], dict(start=t, before=None, after=None))
            if a and f['before'] is None:
                f['before'] = t - f['start']
            if b and f['after'] is None:
                f['after'] = t - f['start']
            if a != b:
                changed.append(dict(stamp_ns=r['stamp_ns'], id=o['id'], before=a, after=b, box=o['box'],
                                    top=sorted(o['scores'].items(), key=lambda x: -x[1])[:2]))
        vote.forget(t)
    delay = [f['after'] - f['before'] for f in first.values() if f['before'] is not None and f['after'] is not None]
    lost = sum(1 for f in first.values() if f['before'] is not None and f['after'] is None)
    result = dict(log=str(args.scores_log), frames=len(rows), threshold=args.threshold, clear=args.clear,
                  frame_rule=summary(before), name_vote=summary(after),
                  first_name_extra_s=dict(mean=round(float(np.mean(delay)), 2), p95=round(float(np.percentile(delay, 95)), 2)) if delay else None,
                  tracks_named_before_only=lost, changed_compares=len(changed))
    print(json.dumps(result, ensure_ascii=False, indent=1))
    (args.output / 'name_vote_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    with (args.output / 'name_vote_changed.jsonl').open('w', encoding='utf-8') as f:
        for c in changed:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')
    if args.record:
        import cv2
        from PIL import Image, ImageDraw
        from src import ipc_view
        font, _ = ipc_view.load_font(14)
        tiles = []
        for c in changed:
            path = args.record / f"{c['stamp_ns']}_image.png"
            if not path.exists():
                continue
            im = cv2.imread(str(path))
            s = im.shape[1] / 640.0  # 박스는 처리 좌표(640)
            x1, y1, x2, y2 = (v * s for v in c['box'])
            crop = im[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)]
            if crop.size == 0:
                continue
            k = 160 / max(crop.shape[:2])
            crop = cv2.resize(crop, (max(1, int(crop.shape[1] * k)), max(1, int(crop.shape[0] * k))))
            tile = np.full((230, 172, 3), 255, np.uint8)
            tile[4:4 + crop.shape[0], 4:4 + crop.shape[1]] = crop
            p = Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
            d = ImageDraw.Draw(p)
            d.text((5, 168), f"전 {c['before'] or '없음'}", font=font, fill=(0, 0, 0))
            d.text((5, 186), f"후 {c['after'] or '없음'}", font=font, fill=(0, 90, 200))
            d.text((5, 204), ' '.join(f'{n[:5]} {v:.2f}' for n, v in c['top']), font=font, fill=(90, 90, 90))
            tiles.append(np.array(p)[:, :, ::-1])
            if len(tiles) >= 24:
                break
        if tiles:
            while len(tiles) % 6:
                tiles.append(np.full_like(tiles[0], 255))
            cv2.imwrite(str(args.output / 'name_vote_changed.jpg'),
                        np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == '__main__':
    main()
