"""막힘 장면 표시 물체(108개)별로 모델 답(v2 objects)을 Claude 물체 정답과 비교하고 확인 페이지를 만든다.

분류: 6종 그대로 / 구조물+기타 합침(고정물). 이름: 정답 이름의 동의어 묶음 단어가 모델 이름에 들어 있으면 맞음.
모델이 답하지 않은 표시는 틀림으로 센다. unclear 정답은 채점 제외.
실행(WSL Ubuntu-24.04): python3 evaluation/score_block_objects.py
"""
import base64
import collections
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
D = ROOT / 'data/block_scenes_20261029'
R = ROOT / 'results/block_scenes_20261029'
MODELS = (('v2_2b', '2B'), ('v2_4b', '4B'), ('v2_8b_fp8', '8B'))
merge = lambda c: 'fixed' if c in ('structure', 'other') else c


def main():
    import cv2
    from evaluation.block_prompt_v2 import findings
    lab = json.loads((D / 'object_labels_claude.json').read_text(encoding='utf-8'))
    labels, syn = lab['labels'], lab['synonyms']
    answers = {}
    for key, short in MODELS:
        for r in json.loads((R / f'rows_{key}.json').read_text(encoding='utf-8'))['rows']:
            for o in ((r['parsed'] or {}).get('objects') or []):
                if isinstance(o, dict) and isinstance(o.get('mark'), int):
                    answers.setdefault((short, r['id'], o['mark']), o)
    stats = {s: collections.Counter() for _, s in MODELS}
    per_class = {s: collections.defaultdict(lambda: [0, 0]) for _, s in MODELS}
    cards = []
    for key in sorted(labels, key=lambda k: (k.split('#')[0], int(k.split('#')[1]))):
        frame, mark = key.split('#')
        mark = int(mark)
        gc, gname = labels[key]
        cells = []
        for _, s in MODELS:
            o = answers.get((s, frame, mark))
            cat = (o or {}).get('category')
            name = ((o or {}).get('name') or '').lower()
            ok6 = cat == gc
            okm = merge(cat) == merge(gc)
            okn = any(w in name.replace('_', ' ').split() or w == name for w in syn.get(gname, [gname])) if o else False
            if gc != 'unclear':
                st = stats[s]
                st['n'] += 1
                st['answered'] += o is not None
                st['cat6'] += ok6
                st['merged'] += okm
                st['name'] += okn
                per_class[s][merge(gc)][0] += okm
                per_class[s][merge(gc)][1] += 1
            mark_cls = '' if gc == 'unclear' else ('ok' if okm and okn else 'half' if okm or okn else 'bad')
            cells.append(f"<td class='{mark_cls}'>{s}: {cat or '—'} / {name or '—'}</td>")
        scene = json.loads((D / 'frames' / f'{frame}_scene.json').read_text())
        _, marks, _ = findings(scene)
        det = dict(marks)[mark]
        img = cv2.imread(str(D / 'frames' / f'{frame}_rgb.png'))
        b = [int(v) for v in det['box_xyxy']]
        full = img.copy()
        cv2.rectangle(full, tuple(b[:2]), tuple(b[2:]), (0, 0, 255), 4)
        w, h = b[2] - b[0], b[3] - b[1]
        crop = img[max(0, b[1] - h // 4 - 10):min(480, b[3] + h // 4 + 10), max(0, b[0] - w // 4 - 10):min(640, b[2] + w // 4 + 10)]
        enc = lambda im, wd: base64.b64encode(cv2.imencode('.jpg', cv2.resize(im, (wd, max(1, int(im.shape[0] * wd / max(im.shape[1], 1))))), [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()).decode()
        cards.append(f"<div class='card'><div class='t'>{key} · 정답(Claude): <b>{gc} / {gname}</b> · {det['class_id']} · 앞 {det['position_xyz'][2]:.1f}m</div>"
                     f"<div class='im'><img src='data:image/jpeg;base64,{enc(full, 300)}'><img class='c' src='data:image/jpeg;base64,{enc(crop, 180)}'></div>"
                     f"<table><tr>{''.join(cells)}</tr></table></div>")
    rows = []
    summary = {}
    for _, s in MODELS:
        st = stats[s]
        n = st['n']
        summary[s] = dict(scored=n, answered=st['answered'], category6=st['cat6'], category_merged=st['merged'], name=st['name'],
                          by_class={c: f'{a}/{t}' for c, (a, t) in sorted(per_class[s].items())})
        rows.append(f"<tr><td>{s}</td><td>{st['answered']}/{n}</td><td>{st['cat6']}/{n} ({100 * st['cat6'] // n}%)</td>"
                    f"<td><b>{st['merged']}/{n} ({100 * st['merged'] // n}%)</b></td><td><b>{st['name']}/{n} ({100 * st['name'] // n}%)</b></td>"
                    f"<td>{' · '.join(f'{c} {a}/{t}' for c, (a, t) in sorted(per_class[s].items()))}</td></tr>")
    (R / 'object_score.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    html = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>물체별 인식 결과</title><style>
:root{{--bg:#fff;--fg:#111;--card:#f4f4f4;--line:#ccc;--muted:#555;--ok:#d1fae5;--half:#fef3c7;--bad:#fee2e2}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161616;--fg:#eee;--card:#222;--line:#444;--muted:#aaa;--ok:#064e3b;--half:#78350f;--bad:#7f1d1d}}}}
body{{background:var(--bg);color:var(--fg);font-family:system-ui,'Noto Sans KR',sans-serif;margin:16px;line-height:1.45}}
table{{border-collapse:collapse}} td,th{{border:1px solid var(--line);padding:3px 8px;font-size:13px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:10px;margin-top:12px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:6px}}.t{{font-size:13px;margin-bottom:4px}}
.im{{display:flex;gap:6px;align-items:flex-start}}.im img{{display:block}}.ok{{background:var(--ok)}}.half{{background:var(--half)}}.bad{{background:var(--bad)}}
.s{{color:var(--muted);font-size:13px}}
</style></head><body>
<h2>막힘 장면 표시 물체 108개 — 모델별 인식 결과</h2>
<div class="s">정답은 Claude가 정함(사용자 미확인), unclear 5개 제외 → 103개 채점. 고정물 = 구조물+기타. 이름은 동의어 묶음으로 비교. 칸 색: 초록 분류·이름 모두 맞음, 노랑 하나만 맞음, 빨강 둘 다 틀림(답 없음 포함).</div>
<table><tr><th>모델</th><th>답한 물체</th><th>분류 6종</th><th>분류(고정물 합침)</th><th>이름</th><th>분류별(합침)</th></tr>{''.join(rows)}</table>
<div class="grid">{''.join(cards)}</div></body></html>"""
    (R / 'object_review.html').write_text(html, encoding='utf-8')
    for s, v in summary.items():
        print(s, v)


if __name__ == '__main__':
    main()
