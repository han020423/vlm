"""ACS 후처리 사진 전/후 비교 샘플(12/22): 실제 이벤트 폴더의 raw_frame.png + 같은 세션 기록(record/*_meta.json, *_depth.png)으로
IPC가 이벤트 때 쓰는 scripts/ipc_vlm.Link.event_picture를 그대로 불러 그린다(ROS·카메라·ACS 없음, 입력은 읽기만).

기록의 detections(전송 512 좌표)를 IPC가 받는 형식(카메라 화소)으로 넣는다. 칸 번호 영상(분할 색칠)과 3D 상자는 기록에 남지 않아
기록 깊이로 다시 만든다(상자 안에서 물체 거리와 비슷하고 바닥이 아닌 칸, 3D 상자는 그 칸 점들을 감싸는 카메라 축에 나란한 상자).
실제 IPC 것과 모양이 조금 다르지만 "어떤 물체를 칠하고 어떤 글씨를 쓰는지"는 같은 코드가 정한다.

그림 3장(--prefix 뒤에 붙음):
  <prefix>.png                이벤트 그대로(막은 물체 = events.jsonl의 blocked objects)
  <prefix>_unnamed_block.png  가정: 이름 없는 장애물이 막았을 때(--block-id 물체를 막은 물체로)
  <prefix>_abnormal.png       가정: abnormal 이벤트(4B 대상 1번 = --mark-id 물체)
고치기 전 그림은 예전 코드를 다른 폴더에 풀어 --code로 준다:
  git archive main scripts src | tar -x -C <예전 코드 폴더>
  python evaluation/make_acs_photo_samples.py --code <예전 코드 폴더> --prefix before --event <이벤트 폴더> --meta <..._meta.json>
  python evaluation/make_acs_photo_samples.py --prefix after --event <이벤트 폴더> --meta <..._meta.json>
"""
import argparse
from collections import OrderedDict
import json
from pathlib import Path
import sys
import threading
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEND = 512.  # 전송 사진 폭(기록 detections·이벤트 objects 좌표 기준)


def depth_view(meta, depth_mm, cell=(160, 120)):
    """기록 깊이로 칸 번호 영상(값 v = detections[v-1])과 3D 상자(id → (중심, 회전, 크기))를 다시 만든다."""
    import cv2
    k, floor = meta['camera_k'], meta.get('floor') or {}
    z = cv2.resize(depth_mm, cell, interpolation=cv2.INTER_NEAREST).astype(np.float32) / 1000.
    sx, sy = depth_mm.shape[1] / cell[0], depth_mm.shape[0] / cell[1]
    v, u = np.mgrid[0:cell[1], 0:cell[0]].astype(np.float32)
    u, v = (u + .5) * sx, (v + .5) * sy
    points = np.stack([(u - k[2]) / k[0] * z, (v - k[5]) / k[4] * z, z], -1)
    solid = z > 0
    if floor.get('normal'):
        solid &= np.abs(points @ np.array(floor['normal'], np.float32) + floor['d']) > .05  # 바닥 5 cm 위만
    grid, boxes = np.zeros(z.shape, np.uint16), {}
    order = sorted(enumerate(meta['detections'], 1), key=lambda p: p[1]['position'][2] if np.isfinite(p[1]['position'][2]) else 1e9)
    for n, det in order:  # 가까운 물체부터 칸을 가진다
        z0 = det['position'][2]
        if not np.isfinite(z0):
            continue
        cx, cy, w, h = det['bbox']
        inside = (np.abs(u - cx) <= w / 2) & (np.abs(v - cy) <= h / 2) & solid & (grid == 0) & (z > z0 - .35) & (z < z0 + .6)
        if inside.sum() < 8:
            continue
        grid[inside] = n
        low, high = np.percentile(points[inside], 2, axis=0), np.percentile(points[inside], 98, axis=0)
        boxes[det['id']] = (((low + high) / 2).astype(np.float32), np.eye(3, dtype=np.float32), (high - low).astype(np.float32))
    return grid, boxes


def sample_link(Link, meta, depth_mm, cats):
    """기록 한 장의 amr 결과를 담은 Link 대역(event_picture가 쓰는 것만). 카메라 폭은 바닥 정보의 image_width(없으면 640)."""
    floor = meta.get('floor') or {}
    width = float(floor.get('image_width') or 640)
    ratio = width / SEND
    items = [dict(d, bbox=[v * ratio for v in d['bbox']]) for d in meta['detections']]
    grid, boxes = depth_view(meta, depth_mm)
    stamp = meta['box_stamp_ns']
    k = floor.get('camera_k') or [v * ratio if i < 6 else v for i, v in enumerate(meta['camera_k'])]
    # 고치기 전 코드만 읽는 값: 2B 분류(last_result). 고친 코드는 쓰지 않는다.
    last = dict(amr_queries=dict(named=[dict(id=i, category=c) for i, c in cats.items()], uncertain=[]))
    link = types.SimpleNamespace(config=dict(ipc={}), lock=threading.Lock(), amr_history=OrderedDict({stamp: (0., items)}),
                                 boxes3d=OrderedDict({stamp: boxes}), label_grids=OrderedDict({stamp: grid}), last_result=last,
                                 event_font=None, camera=types.SimpleNamespace(actual=dict(width=width), info=types.SimpleNamespace(k=k)))
    for name in ('amr_at', 'view3d', 'event_picture'):
        setattr(link, name, getattr(Link, name).__get__(link))
    return link, stamp, int((grid > 0).sum()), sorted(boxes)


def main():
    import cv2
    parser = argparse.ArgumentParser()
    parser.add_argument('--event', type=Path, required=True, help='이벤트 폴더(raw_frame.png, events.jsonl)')
    parser.add_argument('--meta', type=Path, required=True, help='같은 세션 기록 ..._meta.json(같은 이름의 _depth.png도 읽음)')
    parser.add_argument('--code', type=Path, default=ROOT, help='그릴 코드 뿌리(scripts/ipc_vlm.py, src/). 기본 이 저장소')
    parser.add_argument('--out', type=Path, default=ROOT / 'evaluation/acs_photo_20261222')
    parser.add_argument('--prefix', default='after')
    parser.add_argument('--block-id', default=None, help='가정 그림: 막은 물체로 둘 이름 없는 장애물 번호(기본 가장 가까운 것)')
    parser.add_argument('--mark-id', default=None, help='가정 그림: 4B 대상 1번으로 둘 물체 번호(기본 가장 가까운 이름 없는 장애물)')
    parser.add_argument('--cat', action='append', default=[], help='고치기 전 그림용 2B 분류 id=category(예: o132=item)')
    args = parser.parse_args()
    sys.path.insert(0, str(args.code.resolve()))
    from scripts.ipc_vlm import Link  # noqa: E402
    from src import ipc_view  # noqa: E402

    raw = (args.event / 'raw_frame.png').read_bytes()
    event = json.loads((args.event / 'events.jsonl').read_text(encoding='utf-8').splitlines()[0])
    meta = json.loads(args.meta.read_text(encoding='utf-8'))
    depth = cv2.imread(str(args.meta.with_name(args.meta.name.replace('_meta.json', '_depth.png'))), cv2.IMREAD_UNCHANGED)
    link, stamp, cells, boxes = sample_link(Link, meta, depth, dict(c.split('=', 1) for c in args.cat))
    unnamed = sorted((d for d in meta['detections'] if d['class_id'] == 'obstacle' and np.isfinite(d['position'][2])),
                     key=lambda d: d['position'][2])
    by_id = {d['id']: d for d in meta['detections']}
    blocker, target = by_id.get(args.block_id) or unnamed[0], by_id.get(args.mark_id) or unnamed[0]
    block = dict(state='blocked', held_s=event.get('blocked_s') or 0, objects=event.get('objects') or [])  # emit_block과 같은 꼴
    assumed = dict(state='blocked', held_s=event.get('blocked_s') or 0,
                   objects=[dict(id=blocker['id'], class_id=blocker['class_id'], bbox=blocker['bbox'], category=None)])
    args.out.mkdir(parents=True, exist_ok=True)
    print(f'코드 {args.code.resolve()} · 글꼴 한글 {ipc_view.load_font(16)[1]} · 사진 {args.event.name} · amr 결과 {args.meta.name} '
          f'(사진과 {abs(stamp - event["stamp_ns"]) / 1e9:.2f}초 차이) · 물체 {[(d["id"], d["class_id"]) for d in meta["detections"]]} '
          f'· 다시 만든 칸 {cells} · 3D 상자 {boxes}')
    for name, kwargs in (('', dict(block_item=block)), ('_unnamed_block', dict(block_item=assumed)),
                         ('_abnormal', dict(marked=[dict(n=1, bbox=target['bbox'])]))):
        post, overlay = link.event_picture(raw, stamp, **kwargs)
        path = args.out / f'{args.prefix}{name}.png'
        path.write_bytes(post)
        print(f'{path}: {len(post) / 1024:.0f} KB, 그림 {overlay}')


if __name__ == '__main__':
    main()
