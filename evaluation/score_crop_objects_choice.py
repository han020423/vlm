"""잘라낸 물체 VLM 질문 채점: 기존(자유 명사) · B(목록) · BC(목록+깊이 사실), 각각 E(같은 물체 최근 3번 다수결) 적용.

정답(Claude 판정, 사용자 확인 전): 기존 판정(vlm_judged.json)의 truth_group을 목록 단어로 옮김.
- 문 door, 기둥 pillar, AMR robot, 사람 일부 person. 기존 판정이 ?(애매)인 것은 뺀다.
- 사무실 물건: 기존 판정 O는 답을 목록 단어로 옮긴 것이 정답, X·?는 OFFICE에 새로 정한 정답(None이면 애매로 뺌).
기존 자유 답은 SYN으로 목록 단어로 옮겨 같은 기준으로 채점한다.
E: 같은 물체 = 2프레임 안 앞선 물체와 박스 IoU 0.3 이상(앞에서부터 이어 붙임). 그 물체의 최근 3번 답(지금 포함) 다수결, 동점이면 지금 답. unknown은 다른 답이 있으면 표에서 뺀다.
실행: python evaluation/score_crop_objects_choice.py --dir results/vlm_crop_objects_20261102
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

SYN = {'pole': 'pillar', 'column': 'pillar', 'post': 'pillar', 'pillar': 'pillar',
       'table': 'desk', 'desk': 'desk', 'workstation': 'desk',
       'monitor': 'monitor', 'screen': 'monitor', 'tv': 'monitor', 'display': 'monitor', 'computer': 'monitor',
       'chair': 'chair', 'stool': 'chair', 'seat': 'chair', 'box': 'box', 'carton': 'box', 'cardboard': 'box',
       'door': 'door', 'robot': 'robot', 'person': 'person', 'man': 'person', 'woman': 'person', 'hand': 'person', 'leg': 'person',
       'trouser': 'person', 'trousers': 'person', 'pants': 'person', 'shoe': 'person', 'foot': 'person',
       'plant': 'plant', 'tree': 'plant', 'flower': 'plant', 'shelf': 'shelf', 'bookshelf': 'shelf', 'rack': 'shelf',
       'cable': 'cable', 'wire': 'cable', 'wall': 'wall', 'cart': 'cart', 'forklift': 'forklift', 'pallet': 'pallet'}
CHAIR = [42, 44, 45, 47, 48, 49, 54, 57, 61, 69, 72, 75, 78, 84, 143, 158, 192, 193, 194, 196, 198, 199, 201, 202, 211, 214, 217,
         212, 215, 218, 223, 237, 238, 240, 241, 243]
MONITOR = [89, 134, 204, 221, 251, 256, 257, 259, 260, 261, 262, 263, 268, 271]
OFFICE = {**{i: {'chair'} for i in CHAIR}, **{i: {'monitor'} for i in MONITOR}, 103: {'robot'},
          **{i: {'box'} for i in (119, 123, 128, 139, 142, 147, 136, 150)},
          **{i: {'desk'} for i in (155, 156, 168, 169, 172, 177, 180, 183, 266)},
          **{i: {'desk', 'monitor'} for i in (167, 170, 173, 175, 178, 184, 181, 197)},
          **{i: None for i in (52, 62, 68, 71, 76, 80, 83, 99, 113, 122, 127, 131, 137, 166, 174, 185, 188, 190, 205, 210, 224, 227,
                               219, 255, 281, 351, 352, 357)}}
GROUP = {'door': 'door', 'pillar': 'pillar', 'AMR': 'robot', 'person(part)': 'person'}
CAT = {'robot': 'vehicle', 'cart': 'vehicle', 'forklift': 'vehicle', 'box': 'cargo', 'pallet': 'cargo',
       **{w: 'fixed' for w in ('wall', 'door', 'pillar', 'shelf', 'desk', 'chair', 'monitor', 'plant')}, 'cable': 'floor'}


def truth(r):
    g = r['truth_group']
    if g in GROUP:
        return None if r['verdict'] == '?' else {GROUP[g]}
    if r['verdict'] == 'O':
        return {SYN.get(r['answer'], 'other')}
    return OFFICE[r['idx']]


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / u if u else 0


def tracks(rows):
    """crop → 물체 번호. 앞에서부터 2프레임 안 IoU 0.3 이상인 것에 이어 붙인다."""
    tid, last = {}, []
    for r in sorted(rows, key=lambda r: (r['frame'], r['rank'])):
        best = max((x for x in last if 0 < r['frame'] - x[1] <= 2), key=lambda x: iou(x[2], r['box']), default=None)
        t = best[0] if best and iou(best[2], r['box']) >= .3 else len(set(tid.values()))
        tid[r['crop']] = t
        last = [x for x in last if x[0] != t] + [(t, r['frame'], r['box'])]
    return tid


def voted(rows, answers, tid):
    hist, out = defaultdict(list), {}
    for r in sorted(rows, key=lambda r: (r['frame'], r['rank'])):
        h = hist[tid[r['crop']]]; h.append(answers[r['crop']])
        win = h[-3:]; c = Counter(a for a in win if a != 'unknown') or Counter(win)
        top = c.most_common(); out[r['crop']] = answers[r['crop']] if len(top) > 1 and top[0][1] == top[1][1] and answers[r['crop']] in dict(top) else top[0][0]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dir', type=Path, required=True)
    d = ap.parse_args().dir
    judged = json.loads((d / 'vlm_judged.json').read_text())['rows']
    ans = {'기존(자유 명사)': {r['crop']: SYN.get(r['answer'], 'other') for r in judged}}
    meta = {}
    for v in ('B', 'BC', 'BCR'):
        j = json.loads((d / f'vlm_{v}.json').read_text())
        ans[{'B': 'B 목록', 'BC': 'B+C 목록+깊이', 'BCR': 'B+C 목록 축소'}[v]] = {r['crop']: r['answer'] for r in j['rows']}
        ms = sorted(r['ms'] for r in j['rows']); tok = [r['prompt_tokens'] for r in j['rows']]
        meta[v] = dict(ms_median=ms[len(ms) // 2], ms_p95=ms[int(.95 * (len(ms) - 1))], prompt_tokens=sum(tok) / len(tok))
    tid = tracks(judged)
    for name in list(ans):
        ans[name + ' +E'] = voted(judged, ans[name], tid)
    names = list(ans)
    groups = ['door', 'pillar', 'AMR', 'person(part)', 'office(desk/chair/monitor/box etc)']
    res = {n: defaultdict(Counter) for n in names}
    for r in judged:
        t = truth(r)
        if t is None:
            continue
        for n in names:
            a = ans[n][r['crop']]; c = res[n][r['truth_group']]
            c['n'] += 1; c['ok'] += a in t; c['unknown'] += a == 'unknown'
    out = {}
    for n in names:
        tot = Counter()
        for g in groups: tot.update(res[n][g])
        out[n] = dict(total=dict(tot), groups={g: dict(res[n][g]) for g in groups})
        print(f"{n:22s} 합계 {tot['ok']}/{tot['n']} 모름 {tot['unknown']} | " + ' | '.join(f"{g.split('(')[0]} {res[n][g]['ok']}/{res[n][g]['n']}" for g in groups))
    wrong = defaultdict(Counter)
    for r in judged:
        t = truth(r)
        if t and r['truth_group'] in ('AMR', 'person(part)', 'office(desk/chair/monitor/box etc)'):
            for n in ('B 목록', 'B+C 목록+깊이', 'B+C 목록 축소'):
                if ans[n][r['crop']] not in t: wrong[(n, r['truth_group'].split('(')[0])][ans[n][r['crop']]] += 1
    for k, v in wrong.items(): print('틀린 답', k, v.most_common(6))
    # 분류 단위(막힘 원인과 같은 묶음): 문·벽처럼 단어는 달라도 같은 고정물이면 맞음으로 본다.
    cat = lambda w: CAT.get(w, w)
    res_c = {n: defaultdict(Counter) for n in names}
    for r in judged:
        t = truth(r)
        if t is None:
            continue
        for n in names:
            c = res_c[n][r['truth_group']]; c['n'] += 1; c['ok'] += cat(ans[n][r['crop']]) in {cat(x) for x in t}
    out_c = {}
    for n in names:
        tot = Counter()
        for g in groups: tot.update(res_c[n][g])
        out_c[n] = dict(total=dict(tot), groups={g: dict(res_c[n][g]) for g in groups})
        print(f"[분류] {n:22s} 합계 {tot['ok']}/{tot['n']} | " + ' | '.join(f"{g.split('(')[0]} {res_c[n][g]['ok']}/{res_c[n][g]['n']}" for g in groups))
    print('시간', meta, '물체 수', len(set(tid.values())))
    out = dict(word=out, category=out_c)
    (d / 'score_choice.json').write_text(json.dumps(dict(results=out, timing=meta, tracks=len(set(tid.values())), wrong={f'{a}|{b}': dict(c) for (a, b), c in wrong.items()}), ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
