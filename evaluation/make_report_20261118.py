"""11/18 재생 결과 보고 그림 4장: 이름 맞은 예·틀린 예, 이름 점수 분포, 2B 분류 예, 4B 이상 판정.

입력: results/replay_20261118 (summarize_replay_20261118.py 결과 + labels_names_wrong.json)
출력: results/replay_20261118/report/1_이름.jpg, 2_이름점수.png, 3_2B.jpg, 4_4B.jpg
"""
import collections
import glob
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1] / 'results/replay_20261118'
OUT = ROOT / 'report'
FONT = 'C:/Windows/Fonts/malgun.ttf'
FONTB = 'C:/Windows/Fonts/malgunbd.ttf'
NAMES = ['our_amr', 'kiosk', 'black_chair']
KOR = {'our_amr': '우리 AMR', 'kiosk': '키오스크', 'black_chair': '검은 의자'}
GOOD, BAD = (34, 139, 84), (200, 50, 40)
T = 180


def font(size, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, size)


def crop(im, box, pad=0.25):
    """box: 기록 형식 [중심 x, 중심 y, 폭, 높이](scripts/ipc_vlm.py detections_json)."""
    cx, cy, w, h = box
    x, y = cx - w / 2, cy - h / 2
    return im.crop((max(0, x - w * pad), max(0, y - h * pad), min(im.width, x + w * (1 + pad)), min(im.height, y + h * (1 + pad))))


def tile(im, text, color):
    t = Image.new('RGB', (T, T + 26), (255, 255, 255))
    k = (T - 8) / max(im.size)
    v = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))))
    t.paste(v, ((T - v.width) // 2, 4 + (T - 8 - v.height) // 2))
    d = ImageDraw.Draw(t)
    d.rectangle([0, 0, T - 1, T - 1], outline=color, width=4)
    d.text((4, T + 2), text, font=font(14), fill=(40, 40, 40))
    return t


def spread(items, n, key):
    """점수 순으로 고르게 n개."""
    items = sorted(items, key=key)
    if len(items) <= n:
        return items
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def first_names():
    wrong = json.loads((ROOT / 'labels_names_wrong.json').read_text(encoding='utf-8'))
    rows = []
    for rec in sorted(ROOT.glob('2026*')):
        if rec.name.startswith('20261116_164056'):
            continue
        short = rec.name[4:13]
        ipc = sorted(rec.glob('ipc_*'))[-1]
        first, best = {}, collections.defaultdict(float)
        for meta in sorted((ipc / 'record').glob('*_meta.json')):
            for d in json.loads(meta.read_text(encoding='utf-8')).get('detections') or []:
                if d['class_id'].startswith('registered:'):
                    n = d['class_id'].split(':', 1)[1]
                    if d['id'] not in first:
                        first[d['id']] = (n, meta, d['bbox'])
                    if n == first[d['id']][0]:
                        best[d['id']] = max(best[d['id']], d['score'])
        for oid, (n, meta, box) in first.items():
            rows.append(dict(rec=short, id=oid, name=n, meta=meta, box=box, score=best[oid], ok=oid not in wrong[n].get(short, []), yolo=oid.startswith('t')))
    return rows


def fig_names(rows):
    W = 8 * T + 140
    parts = []
    head = Image.new('RGB', (W, 70), (255, 255, 255))
    d = ImageDraw.Draw(head)
    d.text((10, 8), '1. 등록 이름: 575개 중 295개 맞음(51%)  —  YOLO가 잡은 물체 86%, 깊이로 잡은 물체 49%', font=font(26, True), fill=(0, 0, 0))
    d.text((10, 42), '초록 테두리 = 맞음, 빨강 = 틀림. 숫자는 그 물체의 최고 점수. 맞은 예·틀린 예 모두 점수 낮은 것부터 높은 것까지 고르게 골랐다.', font=font(16), fill=(80, 80, 80))
    parts.append(head)
    for n in NAMES:
        r = [x for x in rows if x['name'] == n]
        ok = [x for x in r if x['ok']]
        bad = [x for x in r if not x['ok']]
        band = Image.new('RGB', (W, 44), (240, 240, 240))
        ImageDraw.Draw(band).text((10, 8), f'{KOR[n]} ({n}): {len(ok)}/{len(r)} 맞음 ({round(100 * len(ok) / len(r))}%)', font=font(22, True), fill=(0, 0, 0))
        parts.append(band)
        for label, group, color in (('맞음', ok, GOOD), ('틀림', bad, BAD)):
            row = Image.new('RGB', (W, T + 30), (255, 255, 255))
            ImageDraw.Draw(row).text((10, T // 2), label, font=font(22, True), fill=color)
            for i, x in enumerate(spread(group, 8, lambda x: x['score'])):
                im = Image.open(x['meta'].with_name(x['meta'].name.replace('_meta.json', '_image.png'))).convert('RGB')
                kind = 'YOLO' if x['yolo'] else '깊이'
                row.paste(tile(crop(im, x['box']), f"{x['score']:.2f}  {kind}", color), (130 + i * T, 2))
            parts.append(row)
    out = Image.new('RGB', (W, sum(p.height for p in parts)), (255, 255, 255))
    y = 0
    for p in parts:
        out.paste(p, (0, y))
        y += p.height
    out.save(OUT / '1_이름.jpg', quality=90)


def fig_scores(rows):
    plt.rcParams['font.family'] = 'Malgun Gothic'
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    bins = [0.55 + 0.02 * i for i in range(20)]
    for ax, n in zip(axes, NAMES):
        r = [x for x in rows if x['name'] == n]
        ax.hist([x['score'] for x in r if x['ok']], bins=bins, color='#2a8a55', alpha=0.85, label='맞음', rwidth=0.9)
        ax.hist([x['score'] for x in r if not x['ok']], bins=bins, color='#c8322a', alpha=0.6, label='틀림', rwidth=0.9)
        for t, ls in ((0.65, '-'), (0.75, '--')):
            ax.axvline(t, color='#333', ls=ls, lw=1.2)
            keep_ok = sum(x['ok'] and x['score'] >= t for x in r)
            keep_bad = sum((not x['ok']) and x['score'] >= t for x in r)
            ax.text(t + 0.004, ax.get_ylim()[1] * (0.93 if t == 0.65 else 0.78), f'{t:.2f}↑\n맞음 {keep_ok}\n틀림 {keep_bad}', fontsize=9, va='top')
        ax.set_title(f'{KOR[n]}  (맞음 {sum(x["ok"] for x in r)}, 틀림 {sum(not x["ok"] for x in r)})', fontsize=13)
        ax.set_xlabel('물체별 최고 점수')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('물체 수')
    axes[0].legend(frameon=False)
    fig.suptitle('2. 이름 점수 분포: 맞은 것과 틀린 것이 0.65~0.75에서 겹친다. 우리 AMR만 0.75에서 깔끔히 갈림', fontsize=14, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(OUT / '2_이름점수.png', dpi=110)


def fig_2b():
    random.seed(7)
    W = 8 * T + 160
    s = json.loads((ROOT / 'summary.json').read_text(encoding='utf-8'))
    cats = collections.Counter()
    for v in s.values():
        cats.update(v['vlm2b']['categories'])
    unc = sum(v['vlm2b']['uncertain'] for v in s.values())
    calls = sum(v['vlm2b']['calls'] for v in s.values())
    fail = sum(v['vlm2b']['calls'] - v['vlm2b']['success'] for v in s.values())
    examples = collections.defaultdict(list)
    for rec in sorted(ROOT.glob('2026*')):
        ipc = sorted(rec.glob('ipc_*'))[-1]
        stamps = sorted(int(p.name.split('_')[0]) for p in (ipc / 'record').glob('*_image.png'))
        for line in open(ipc / 'responses.jsonl', encoding='utf-8'):
            r = json.loads(line)
            q = r.get('amr_queries') or {}
            for n in q.get('named', []):
                if n.get('asked'):
                    examples[n['category']].append((ipc, stamps, r['stamp_ns'], n['bbox'], f"{n['distance_m']}m"))
            for u in q.get('uncertain', []):
                examples['보류'].append((ipc, stamps, r['stamp_ns'], u['bbox'], f"{u['top']}? 차{u['margin']:.2f}"))
    parts = []
    head = Image.new('RGB', (W, 96), (255, 255, 255))
    d = ImageDraw.Draw(head)
    d.text((10, 8), f'3. 2B 분류: 물체 {sum(cats.values())}개 — item {cats["item"]}, structure {cats["structure"]}, vehicle {cats["vehicle"]}, person {cats["person"]}, 보류 {unc}(4.5%)', font=font(24, True), fill=(0, 0, 0))
    d.text((10, 42), f'실패 {fail}/{calls}번(0.6%): Jetson Edge-LLM 캐시 오류(다시 묻기 코드 준비됨, 미배포). 아래는 분류별 무작위 예.', font=font(16), fill=(80, 80, 80))
    d.text((10, 66), 'vehicle은 약 절반만 로봇·AMR(탁자·상자·의자 섞임), person은 YOLO가 놓친 것만 물어서 사람이 아닌 것이 많다.', font=font(16), fill=(80, 80, 80))
    parts.append(head)
    for c in ('vehicle', 'person', 'structure', 'item', '보류'):
        row = Image.new('RGB', (W, T + 30), (255, 255, 255))
        ImageDraw.Draw(row).text((10, T // 2), c, font=font(20, True), fill=(0, 0, 0))
        for i, (ipc, stamps, t, box, text) in enumerate(random.sample(examples[c], min(8, len(examples[c])))):
            near = min(stamps, key=lambda s: abs(s - t))
            im = Image.open(ipc / 'record' / f'{near}_image.png').convert('RGB')
            row.paste(tile(crop(im, box), text, (150, 150, 150)), (150 + i * T, 2))
        parts.append(row)
    out = Image.new('RGB', (W, sum(p.height for p in parts)), (255, 255, 255))
    y = 0
    for p in parts:
        out.paste(p, (0, y))
        y += p.height
    out.save(OUT / '3_2B.jpg', quality=90)


def fig_4b():
    # summarize 스크립트와 같은 순서(기록 이름순, abnormal만)
    verdict = ['오경보: 벽 앞 상자', '오경보: 의자·경사판', '반쯤: 상자 있음, 원인을 키오스크로', '맞음: 통로 상자', '맞음: 통로 상자', '맞음: 통로 상자',
               '반쯤: 우산 있음, 원인을 키오스크로', '맞음: 사람 넘어짐', '맞음: 사람 넘어짐', '맞음: 바닥 우산']
    items = []
    for rec in sorted(ROOT.glob('2026*')):
        ipc = sorted(rec.glob('ipc_*'))[-1]
        stamps = sorted(int(p.name.split('_')[0]) for p in (ipc / 'record').glob('*_image.png'))
        for line in open(ipc / 'situation.jsonl', encoding='utf-8'):
            x = json.loads(line)
            if x.get('status') not in ('normal', None):
                near = min(stamps, key=lambda s: abs(s - x['stamps_ns'][-1]))
                items.append((rec.name[4:13], ipc / 'record' / f'{near}_image.png', (x.get('answer') or {}).get('situation', '')))
    assert len(items) == len(verdict), len(items)
    w, h = 400, 300
    out = Image.new('RGB', (5 * w, 80 + 2 * (h + 70)), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((10, 8), '4. 4B 상황: 613번 중 이상(abnormal) 10번 — 맞음 6, 반쯤 2(장애물은 있었으나 원인을 키오스크로), 오경보 2. 형식 오류 0', font=font(26, True), fill=(0, 0, 0))
    d.text((10, 46), '놓친 상황이 있는지는 정답 표시가 없어 확인하지 못했다.', font=font(16), fill=(80, 80, 80))
    for i, ((rec, path, sit), v) in enumerate(zip(items, verdict)):
        x, y = (i % 5) * w, 80 + (i // 5) * (h + 70)
        out.paste(Image.open(path).convert('RGB').resize((w - 8, h - 8)), (x + 4, y + 4))
        color = GOOD if v.startswith('맞음') else ((210, 130, 0) if v.startswith('반쯤') else BAD)
        d.rectangle([x + 2, y + 2, x + w - 3, y + h - 3], outline=color, width=5)
        d.text((x + 6, y + h + 2), f'{v}  ({rec})', font=font(16, True), fill=color)
        d.text((x + 6, y + h + 26), f'4B: {sit[:44]}', font=font(14), fill=(60, 60, 60))
    out.save(OUT / '4_4B.jpg', quality=90)


def main():
    OUT.mkdir(exist_ok=True)
    rows = first_names()
    fig_names(rows)
    fig_scores(rows)
    fig_2b()
    fig_4b()
    print('ok', len(rows))


if __name__ == '__main__':
    main()
