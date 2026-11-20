"""11/18 재생 결과 정리: 기록마다 amr 물체탐지·등록 이름·2B 분류·4B 상황·막힘을 세고, 사진 확인판을 만든다.

입력: results/replay_20261118/<기록>/ipc_*/ (노트북 ~/vlm_git/results/ipc_vlm에서 가져온 IPC 기록)
출력: results/replay_20261118/summary.json, 확인판 이름_*.jpg, 2B_*.jpg, 4B_*.jpg
정답 표시가 없는 기록이라 맞고 틀림은 확인판을 보고 따로 판단한다.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = 'C:/Windows/Fonts/malgun.ttf'
TILE = 200


def load(path):
    return [json.loads(l) for l in open(path, encoding='utf-8')] if path.exists() else []


def frames(ipc):
    """stamp_ns → (사진 경로, meta). 기록 사진은 512 폭."""
    out = {}
    for meta in sorted((ipc / 'record').glob('*_meta.json')):
        out[int(meta.name.split('_')[0])] = (meta.with_name(meta.name.replace('_meta.json', '_image.png')), json.loads(meta.read_text(encoding='utf-8')))
    return out


def nearest(stamps, t):
    i = np.searchsorted(stamps, t)
    c = [stamps[j] for j in (i - 1, i) if 0 <= j < len(stamps)]
    return min(c, key=lambda s: abs(s - t)) if c else None


def crop(image, box, pad=0.25):
    """box: 기록 형식 [중심 x, 중심 y, 폭, 높이](scripts/ipc_vlm.py detections_json)."""
    cx, cy, w, h = box
    x, y = cx - w / 2, cy - h / 2
    px, py = w * pad, h * pad
    return image.crop((max(0, x - px), max(0, y - py), min(image.width, x + w + px), min(image.height, y + h + py)))


def tile(im, text, font):
    t = Image.new('RGB', (TILE, TILE + 44), (245, 245, 245))
    k = (TILE - 4) / max(im.size)
    v = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))))
    t.paste(v, ((TILE - v.width) // 2, (TILE - v.height) // 2))
    d = ImageDraw.Draw(t)
    for i, line in enumerate(text.split('\n')[:2]):
        d.text((4, TILE + 2 + i * 20), line, font=font, fill=(0, 0, 0))
    return t


def sheet(tiles, path, cols=8):
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new('RGB', (cols * TILE, rows * (TILE + 44)), (255, 255, 255))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * TILE, (i // cols) * (TILE + 44)))
    out.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--leak', nargs='*', default=['20261116_164056'], help='등록 사진 출처 기록(이름 결과를 따로 표시)')
    a = ap.parse_args()
    font = ImageFont.truetype(FONT, 15)
    summary = {}
    name_tiles, cat_tiles, sit_tiles = collections.defaultdict(list), collections.defaultdict(list), []
    for rec in sorted(p for p in a.root.iterdir() if p.is_dir()):
        ipcs = sorted(rec.glob('ipc_*'))
        if not ipcs:
            continue
        ipc = ipcs[-1]
        fr = frames(ipc)
        stamps = np.array(sorted(fr))
        leak = any(rec.name.startswith(l) for l in a.leak)
        s = dict(frames=len(fr), leak=leak)
        # amr 물체탐지(+ IPC가 붙인 등록 이름): 프레임당 종류별 수, 번호별 첫 이름
        cls_frames, first_name, yolo_ids = collections.Counter(), {}, collections.defaultdict(set)
        for t in stamps:
            path, m = fr[t]
            for d in m.get('detections') or []:
                c = d['class_id']
                cls_frames[c] += 1
                if c.startswith('registered:'):
                    if d['id'] not in first_name:
                        first_name[d['id']] = (t, c.split(':', 1)[1], d['score'], d['bbox'], (d.get('yolo') or [None])[0])
                elif c != 'obstacle':
                    yolo_ids[c].add(d['id'])
        s['detections_per_frame'] = {k: round(v / max(1, len(fr)), 2) for k, v in cls_frames.most_common()}
        s['yolo_track_ids'] = {k: len(v) for k, v in sorted(yolo_ids.items(), key=lambda x: -len(x[1]))}
        s['named_ids'] = dict(collections.Counter(v[1] for v in first_name.values()))
        for oid, (t, name, score, box, yolo) in first_name.items():
            im = Image.open(fr[t][0]).convert('RGB')
            name_tiles[(name, leak)].append(tile(crop(im, box), f'{rec.name[4:13]} {oid}\n{score:.2f} {yolo or "깊이"}', font))
        # 2B 분류
        resp = load(ipc / 'responses.jsonl')
        ok = [r for r in resp if r.get('success')]
        cats, unc, ms, seen = collections.Counter(), 0, [], set()
        for r in ok:
            q = r.get('amr_queries') or {}
            ms.append(r.get('jetson_total_ms') or 0)
            for n in q.get('named', []):
                if n.get('asked'):
                    cats[n['category']] += 1
                    key = (n['id'], n['category'])
                    # item은 너무 많아서 새 번호 5개 중 1개만 본다
                    if key not in seen and (n['category'] != 'item' or len(seen) % 5 == 0):
                        t = nearest(stamps, r['stamp_ns'])
                        if t is not None:
                            im = Image.open(fr[t][0]).convert('RGB')
                            cat_tiles[n['category']].append(tile(crop(im, n['bbox']), f'{rec.name[4:13]} {n["id"]}\n{n["distance_m"]}m', font))
                    seen.add(key)
            for u in q.get('uncertain', []):
                unc += 1
                if (u['id'], 'unc') not in seen:
                    seen.add((u['id'], 'unc'))
                    t = nearest(stamps, r['stamp_ns'])
                    if t is not None:
                        im = Image.open(fr[t][0]).convert('RGB')
                        cat_tiles['보류'].append(tile(crop(im, u['bbox']), f'{rec.name[4:13]} {u["id"]}\n{u["top"]}? 차 {u["margin"]:.2f}', font))
        asked = sum(cats.values())
        s['vlm2b'] = dict(calls=len(resp), success=len(ok), asked=asked, categories=dict(cats), uncertain=unc,
                          uncertain_pct=round(100 * unc / max(1, asked + unc), 1), jetson_ms_median=round(float(np.median(ms)), 0) if ms else None)
        # 4B 상황
        sit = load(ipc / 'situation.jsonl')
        st = collections.Counter(x.get('status') for x in sit)
        s['vlm4b'] = dict(calls=len(sit), parse_ok=sum(x.get('parse_status') == 'ok' for x in sit), status=dict(st),
                          inference_ms_median=round(float(np.median([x['inference_ms'] for x in sit if x.get('inference_ms')])), 0) if sit else None)
        for x in sit:
            if x.get('status') not in ('normal', None):
                t = nearest(stamps, x['stamps_ns'][-1])
                if t is not None:
                    im = Image.open(fr[t][0]).convert('RGB')
                    ans = x.get('answer') or {}
                    sit_tiles.append((im, f"{rec.name[4:13]}  {x['status']}  target={x.get('target')}", ans.get('see', ''), ans.get('situation', ''), ans.get('implication', '')))
        s['vlm4b']['see_examples'] = [x['answer'].get('see') for x in sit[::max(1, len(sit) // 4)] if x.get('answer')][:5]
        # 막힘
        blk = load(ipc / 'block.jsonl')
        s['block'] = dict(rows=len(blk), states=dict(collections.Counter(b['state'] for b in blk)), events=len(list((ipc / 'events').glob('*'))))
        summary[rec.name] = s
        print(rec.name, json.dumps(s, ensure_ascii=False))
    (a.root / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    for (name, leak), tiles in name_tiles.items():
        sheet(tiles, a.root / f'이름_{name}{"_등록사진출처기록" if leak else ""}.jpg')
    for c, tiles in cat_tiles.items():
        sheet(tiles, a.root / f'2B_{c}.jpg')
    if sit_tiles:
        f2 = ImageFont.truetype(FONT, 16)
        W = 512
        out = Image.new('RGB', (2 * W, ((len(sit_tiles) + 1) // 2) * (384 + 90)), (255, 255, 255))
        for i, (im, h, *lines) in enumerate(sit_tiles):
            x, y = (i % 2) * W, (i // 2) * (384 + 90)
            out.paste(im.resize((W, 384)), (x, y))
            d = ImageDraw.Draw(out)
            for k, line in enumerate([h] + lines):
                d.text((x + 4, y + 386 + k * 21), line[:70], font=f2, fill=(0, 0, 0) if k else (200, 0, 0))
        out.save(a.root / '4B_이상_주의.jpg', quality=85)


if __name__ == '__main__':
    main()
