"""물체 박스 정답(results/gt_objects_20261103)으로 물체 나누기 방식을 채점한다(ROS·모델 없음).

방식:
- amr: 기록 scene.json의 amr 박스 전부(깊이 장애물·등록 이름·YOLO)
- v5: sam_depth_objects.py --leftover amr5 결과(SAM 물체 + amr 남은 부분) + amr의 YOLO 박스(사람 등, 노드가 그대로 넘기는 것)

지표(정답 박스가 대략이라 IoU 0.5와 0.3을 같이 본다):
- 찾음: 3m 이내·작지 않은 정답 중 같은 프레임 예측과 1:1로 짝지어진 비율(IoU 큰 순 탐욕 짝짓기)
- 맞음: 3m 이내 예측 중 정답(거리·크기 무관)과 짝지어진 비율
- 쪼갬: 3m 이내 정답 하나에 예측 2개 이상이 각각 자기 넓이 50% 이상 들어간 경우
- 뭉침: 예측 하나에 3m 이내 정답 2개 이상이 각각 자기 넓이 50% 이상 들어간 경우
실행: python evaluation/score_objects_gt.py --out results/gt_objects_20261103/score_baseline.json
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / 'results/gt_objects_20261103'
V5 = {'1026a': '1026a_amr5', '1026b': '1026b_amr5', '1030': '1030_amr5'}
NEAR = 3.0


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inter(a, b):
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def iou(a, b):
    i = inter(a, b)
    return i / (area(a) + area(b) - i) if i else 0.0


def match(preds, gts, thr):
    pairs = sorted(((iou(p['box'], g['box']), i, j) for i, p in enumerate(preds) for j, g in enumerate(gts)), reverse=True)
    used_p, used_g, out = set(), set(), {}
    for v, i, j in pairs:
        if v < thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i); used_g.add(j); out[j] = i
    return out


def predictions(frame, method, v5_frames):
    amr = [dict(box=c['box'], dist=c['z'], label=c['label']) for c in frame['candidates'] if c['source'] == 'amr']
    if method == 'amr':
        return amr
    yolo = [p for p in amr if not p['label'].split(':', 1)[1].startswith(('obstacle', 'R:'))]
    v = v5_frames[frame['frame']]
    return [dict(box=o['box'], dist=o.get('distance_m'), label=o['source']) for o in v['objects']] + yolo


def near(x):
    return x['dist'] is not None and x['dist'] == x['dist'] and x['dist'] <= NEAR


def score(method, frames, gt, v5):
    res = {}
    for thr in (0.5, 0.3):
        c = Counter()
        per_cls = defaultdict(Counter)
        per_tag = defaultdict(Counter)
        for f in frames:
            tag = f['name'].split('_')[0]
            preds = predictions(f, method, v5[tag])
            gts = gt[f['name']]
            m = match(preds, gts, thr)
            target = [j for j, g in enumerate(gts) if g['dist'] <= NEAR and not g.get('small')]
            for j in target:
                hit = j in m
                c['gt'] += 1; c['found'] += hit
                per_cls[gts[j]['cls']]['gt'] += 1; per_cls[gts[j]['cls']]['found'] += hit
                per_tag[tag]['gt'] += 1; per_tag[tag]['found'] += hit
                inside = [p for p in preds if area(p['box']) and inter(p['box'], gts[j]['box']) / area(p['box']) >= 0.5]
                c['split'] += len(inside) >= 2
            matched_p = set(m.values())
            for i, p in enumerate(preds):
                if not near(p):
                    continue
                c['pred'] += 1; c['correct'] += i in matched_p
                per_tag[tag]['pred'] += 1; per_tag[tag]['correct'] += i in matched_p
                held = [j for j in target if area(gts[j]['box']) and inter(p['box'], gts[j]['box']) / area(gts[j]['box']) >= 0.5]
                c['merged'] += len(held) >= 2
        pct = lambda a, b: round(100 * a / b, 1) if b else None
        res[f'iou{thr}'] = dict(
            found=f"{c['found']}/{c['gt']}", found_pct=pct(c['found'], c['gt']),
            correct=f"{c['correct']}/{c['pred']}", correct_pct=pct(c['correct'], c['pred']),
            split=c['split'], merged=c['merged'],
            by_class={k: f"{v['found']}/{v['gt']}" for k, v in sorted(per_cls.items())},
            by_record={k: dict(found=f"{v['found']}/{v['gt']}", correct=f"{v['correct']}/{v['pred']}") for k, v in sorted(per_tag.items())})
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    frames = json.loads((GT / 'frames.json').read_text())['frames']
    gt = json.loads((GT / 'gt_all.json').read_text())
    v5 = {t: {x['frame']: x for x in json.loads((ROOT / 'results/sam_depth_objects_20261102/v5' / d / 'frames.json').read_text())}
          for t, d in V5.items()}
    out = {m: score(m, frames, gt, v5) for m in ('amr', 'v5')}
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
