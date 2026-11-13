"""4B에 깊이를 어떻게 줄지 비교한다(Jetson .venv-edgellm, 2026-11-12). 한 번에 하나만 바꾼다.

A: 지금 배포 그대로(amr 기준, 2B 분류 후보 힌트).
B: 깊이 사실 문장 추가 — 로봇 크기 한 줄 + 대상에 "몇 초째 앞길에 있음", "옆으로 지나갈 가장 넓은 틈".
C: 깊이 영상 추가 — 끝 장 깊이를 색으로(가까울수록 빨강, 멀수록 파랑, 없음 검정) 4번째 사진으로, 같은 번호 상자.
D: 4B 없이 깊이 규칙만 — 대상이 0.8 m 안, 같은 번호가 5초 이상 앞길에 있고, 옆 틈이 0.9 m 미만이면 막힘.

자료
- today: 11/12 노트북 실시간 기록(IPC record 512 영상·깊이·meta 1초 간격, Jetson 물체 objects.jsonl, 2B responses.jsonl). 3초마다 1초 간격 사진 3장.
- replay: 11/11 노트북 기록 전체 재시험(results/full_replay_20261111)에서 고른 장면(놓친 막힘·헛알람·맞은 이상·정상 대조). A 답은 그때 답을 다시 쓴다.
실행: PYTHONPATH=.cache/video/python .venv-edgellm/bin/python evaluation/run_depth_hint_compare.py today --out results/depth_hint_20261112
"""
import argparse
import base64
import bisect
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import situation as S
from src.blocking import fill_gap as gap_beside  # 대상 거리 근처 물체가 가린 좌우를 뺀 가장 넓은 틈(D 규칙과 같은 계산)

HALF_W, PATH_Z = S.HALF_W, S.MAX_Z
NEED_GAP, BLOCK_Z, BLOCK_S = .9, .8, 5.
ROBOT_LINE = '- Robot: about 0.6 m wide; it needs about 0.9 m of free width to pass and cannot drive over anything taller than 2 cm.'
DEPTH_LINE = 'Image 4 is a depth map of the last frame with the same markers: red is near, blue is far, black means no depth.'


def xz(o):
    p = o.get('position')
    return (p[0], p[2]) if p and p[0] is not None and p[2] is not None else None


def in_path(o):
    q = xz(o)
    return q is not None and abs(q[0]) <= HALF_W and S.MIN_Z <= q[1] <= PATH_Z


def persist(target, history, stamp):
    """같은 번호(나눈 조각은 원래 번호)가 끊기지 않고 앞길에 있던 시간(초). history: 시각 순 [(stamp, objects)]."""
    base = str(target['id']).split('-')[0]
    i = bisect.bisect_right([h[0] for h in history], stamp) - 1
    first = stamp
    last_seen = stamp
    while i >= 0:
        t, objs = history[i]
        if any(str(o['id']).split('-')[0] == base and in_path(o) for o in objs):
            first, last_seen = t, t
        elif last_seen - t > 1.5e9:
            break
        i -= 1
    return round((stamp - first) / 1e9, 1)


def depth_png(depth_mm, marked):
    d = depth_mm.astype(np.float32)
    v = np.clip(1 - (d - 300) / 4700, 0, 1) * 255
    img = cv2.applyColorMap(v.astype(np.uint8), cv2.COLORMAP_JET)
    img[d <= 0] = 0
    return cv2.imencode('.png', S.draw_marks(img, marked))[1].tobytes()


def prompt_b(prompt, target, objects, history, stamp, k):
    if target is None:
        return prompt, None
    sec, gap = persist(target, history, stamp), gap_beside(target, objects, k)
    lines = prompt.split('\n')
    for i, line in enumerate(lines):
        if line.startswith(S.HINTS):
            lines.insert(i + 1, ROBOT_LINE)
            break
    for i, line in enumerate(lines):
        if line.startswith('- Target 1:'):
            lines[i] = line.rstrip('.') + f'; in the way for {sec:.0f} s; widest free gap beside it about {gap:.1f} m.'
            break
    return '\n'.join(lines), dict(persist_s=sec, gap_m=gap)


def prompt_c(prompt):
    lines = prompt.split('\n')
    for i, line in enumerate(lines):
        if line.startswith('Images:'):
            lines.insert(i + 1, DEPTH_LINE)
            break
    return '\n'.join(lines)


def today_scenes(a):
    """11/12 IPC 기록 → 장면(3초마다)."""
    rec = ROOT / 'data/laptop_live_20261112/ipc/ipc_20261112_101607_256384'
    stamps = sorted(int(p.name[:19]) for p in (rec / 'record').glob('*_image.png'))
    history = sorted((r['stamp_ns'], r['objects']) for r in (json.loads(l) for l in (rec / 'record/objects.jsonl').open(encoding='utf-8')))
    hs = [h[0] for h in history]
    named = []
    for line in (rec / 'responses.jsonl').open(encoding='utf-8'):
        r = json.loads(line)
        n = (r.get('amr_queries') or {}).get('named') or []
        if n:
            named.append((r['stamp_ns'], n))
    cfg = json.loads((ROOT / 'config/ipc_vlm.json').read_text())['jetson']
    last_at = -1e30
    for i in range(2, len(stamps)):
        three = stamps[i - 2:i + 1]
        if not all(.8e9 <= y - x <= 1.6e9 for x, y in zip(three, three[1:])) or three[-1] - last_at < 2.5e9:
            continue
        j = bisect.bisect_right(hs, three[-1]) - 1
        if j < 0 or three[-1] - hs[j] > .5e9:
            continue
        last_at = three[-1]
        meta = json.loads((rec / f'record/{three[-1]}_meta.json').read_text(encoding='utf-8'))
        objects = S.attach_categories(history[j][1], [x for x in named if three[-1] - 3e9 <= x[0] <= three[-1]], three[-1])
        yield dict(key=f'today_{three[-1]}', stamps=three, images=[(rec / f'record/{t}_image.png').read_bytes() for t in three],
                   depth=cv2.imread(str(rec / f'record/{three[-1]}_depth.png'), cv2.IMREAD_UNCHANGED), k=meta['camera_k'], scale=1.0,
                   objects=objects, history=history[max(0, j - 200):j + 1], cfg=cfg, a=None)


def replay_scenes(a):
    """11/11 전체 재시험에서 고른 장면. A 답은 그때 것."""
    R = ROOT / 'results/full_replay_20261111'
    recs = ROOT / 'data/laptop_all_20261111/amr'
    rows = [json.loads(l) for l in (R / 'objects.jsonl').open(encoding='utf-8')]
    by = {}
    for r in rows:
        by.setdefault(r['session'], []).append((r['stamp'], r['yolo'] + r['ipc']))
    named = {}
    for l in (R / 'vlm2b.jsonl').open(encoding='utf-8'):
        r = json.loads(l)
        named[(r['session'], r['stamp'])] = r['named']
    sit = [json.loads(l) for l in (R / 'situation.jsonl').open(encoding='utf-8')]
    pick = set(json.loads(Path(a.pick).read_text())) if a.pick else None
    cfg = json.loads((ROOT / 'config/ipc_vlm.json').read_text())['jetson']
    for s in sit:
        last = s['stamps'][-1]
        if pick is not None and f"{s['session']}_{last}" not in pick:
            continue
        scene = json.loads((recs / s['session'] / f'{last}_scene.json').read_text())
        k = [v * .8 if i in (0, 2, 4, 5) else v for i, v in enumerate(scene['camera_k'])]
        hist = by[s['session']]
        objs = dict(hist)[last]
        objects = S.attach_categories(objs, [(t, named.get((s['session'], t)) or []) for t in s['stamps']], last)
        imgs = []
        for t in s['stamps']:
            bgr = cv2.imread(str(recs / s['session'] / f'{t}_rgb.png'))
            imgs.append(cv2.imencode('.png', cv2.resize(bgr, (512, 384), interpolation=cv2.INTER_AREA))[1].tobytes())
        depth = cv2.resize(cv2.imread(str(recs / s['session'] / f'{last}_depth.png'), cv2.IMREAD_UNCHANGED), (512, 384), interpolation=cv2.INTER_NEAREST)
        yield dict(key=f"{s['session']}_{last}", stamps=s['stamps'], images=imgs, depth=depth, k=k, scale=1.0, objects=objects,
                   history=[h for h in hist if h[0] <= last][-60:], cfg=cfg, a=dict(prompt=s['prompt'], answer=s['answer'], status=s['status'], ms=s['ms']))


def ask(model, SP, images, prompt):
    content = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(r).decode()}} for r in images]
    content.append({'type': 'text', 'text': prompt})
    tick = time.perf_counter()
    reply = model.chat([{'role': 'user', 'content': content}], SP(max_tokens=170, temperature=0, top_k=-1, seed=1, reuse_context=False))
    answer, state = S.parse(reply.text)
    return dict(prompt=prompt, answer=answer, status=(answer or {}).get('status') if state == 'ok' else None,
                ms=round((time.perf_counter() - tick) * 1e3, 1), prompt_tokens=reply.prompt_tokens)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('set', choices=('today', 'replay'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--pick', help='replay: 고를 장면 키(세션_끝 장 stamp) JSON 목록')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from experimental.server import LLM, SamplingParams
    model = LLM(model=str(ROOT / 'models/qwen3vl4b_int4_awq_128_512'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    out = (a.out / f'{a.set}.jsonl').open('w', encoding='utf-8')
    n = 0
    try:
        for sc in (today_scenes(a) if a.set == 'today' else replay_scenes(a)):
            cfg = sc['cfg']
            target, marked = S.pick(sc['objects'])
            gap_s = round((sc['stamps'][-1] - sc['stamps'][0]) / 2e9, 1)
            base = sc['a']['prompt'] if sc['a'] is not None else S.build_prompt(
                gap_s, marked, sc['k'], sc['scale'], cfg.get('situation_status', 'amr'), bool(cfg.get('situation_category_hint')))
            imgs = list(sc['images'])
            if marked:
                last = cv2.imdecode(np.frombuffer(imgs[-1], np.uint8), cv2.IMREAD_COLOR)
                imgs[-1] = cv2.imencode('.png', S.draw_marks(last, marked))[1].tobytes()
            row = dict(key=sc['key'], stamps=sc['stamps'],
                       target=None if target is None else dict(id=target['id'], class_id=target['class_id'], z=xz(target)[1], bbox=target['bbox']),
                       marked=[dict(id=o['id'], class_id=o['class_id'], bbox=o['bbox']) for o in marked])
            row['A'] = sc['a'] if sc['a'] is not None else ask(model, SamplingParams, imgs, base)
            pb, facts = prompt_b(base, target, sc['objects'], sc['history'], sc['stamps'][-1], sc['k'])
            row['facts'] = facts
            row['B'] = ask(model, SamplingParams, imgs, pb) if facts else dict(row['A'], same_as='A')
            row['C'] = ask(model, SamplingParams, imgs + [depth_png(sc['depth'], marked)], prompt_c(base))
            row['D'] = dict(status='abnormal' if facts and target is not None and xz(target)[1] <= BLOCK_Z and facts['persist_s'] >= BLOCK_S
                            and facts['gap_m'] < NEED_GAP else 'normal')
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            out.flush()
            n += 1
            print(sc['key'], row['A']['status'], row['B']['status'], row['C']['status'], row['D']['status'], facts, flush=True)
    finally:
        out.close()
        print('scenes', n, flush=True)


if __name__ == '__main__':
    main()
