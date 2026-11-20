"""깊이 물체 IPC 일원화(2026-11-11) Jetson 쪽 판단. ROS와 무관한 순수 계산.

IPC(amr)가 물체 후보·추적 번호(o<n>)와 칸 번호 영상(/amr/vision/object_labels, 160×120, 값 v = detections[v-1])을 낸다.
Jetson은 깊이로 다시 묶지 않고, 후보마다
- 나누기: 후보 칸 안에 후보의 15% 이상을 차지하는 FastSAM 조각이 둘 이상이고, 조각들의 바닥 자리(위에서 본 x·z 범위)가
  겹치지 않으면 나눈다(A2 sam_split='footprint'와 같은 규칙, results/footprint_20261103).
- 합치기: 한 FastSAM 조각이 두 후보를 각각 merge_cover 이상 덮고, 두 후보 바닥 자리 사이가 merge_gap_m 이하이면 합친다.
- 위치: 후보(또는 조각) 칸 중 깊이 장애물 칸의 가장 가까운 점. 없으면 IPC detections 위치(가까운 점).
등록 이름은 호출한 쪽이 core.recognize로 붙인다(물체 dict 형식이 같다).

좌표: 처리 640×480, 칸 4×4(core.CELL). 후보 박스(box)도 640 좌표 xyxy.
"""
import numpy as np

from src.objects import core


def labels_from_msg(encoding, height, width, step, data):
    """sensor_msgs/Image(16UC1·mono16, little-endian) → (height, width) uint16. 줄 끝 채움(step)은 뺀다."""
    if encoding not in ('16UC1', 'mono16'):
        raise ValueError(f'object_labels encoding {encoding}: 16UC1 또는 mono16이어야 합니다.')
    if step < 2 * width or len(data) < step * height:
        raise ValueError(f'object_labels 크기가 맞지 않습니다: {width}×{height}, step {step}, {len(data)} bytes')
    return np.frombuffer(data, '<u2', count=step * height // 2).reshape(height, step // 2)[:, :width].copy()


def footprint_gap(a, b):
    """두 바닥 자리(x0, x1, z0, z1) 사이 거리(m). 겹치면 0."""
    dx = max(0., max(a[0] - b[1], b[0] - a[1]))
    dz = max(0., max(a[2] - b[3], b[2] - a[3]))
    return float(np.hypot(dx, dz))


def split_parts(cl, masks, overlap, xyz, cfg):
    """후보 칸 cl을 FastSAM 조각 + 바닥 자리로 나눈 칸 목록. 나눌 근거가 없으면 [cl].
    overlap: 조각별 후보와 겹친 칸 수(decide가 한 번에 센 값). 계산은 후보 상자 창 안에서만 한다(A2와 같은 방식)."""
    size = int(cl.sum())
    if size < cfg['obj_min_cells'] or not len(masks):
        return [cl]
    need = max(cfg['obj_min_cells'], cfg.get('ipc_split_min_frac', .25) * size)
    order = [m for m in np.argsort(-overlap, kind='stable') if overlap[m] >= need]
    if len(order) < 2:
        return [cl]
    ys, xs = np.nonzero(cl)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    win = cl[y0:y1, x0:x1]
    claimed = np.zeros_like(win)
    cand = []
    for m in order:
        part = masks[m][y0:y1, x0:x1] & win & ~claimed
        if part.sum() >= need:
            full = np.zeros_like(cl)
            full[y0:y1, x0:x1] = part
            cand.append(full)
            claimed |= part
    if len(cand) < 2:
        return [cl]
    groups = core.group_by_footprint(cand, xyz, cfg)
    if len(groups) < 2:
        return [cl]
    # 조각에 안 든 후보 칸은 가장 가까운 묶음에 붙인다(A2와 같음).
    from scipy.ndimage import distance_transform_edt
    seed = np.zeros(win.shape, np.int32)
    for i, g in enumerate(groups):
        seed[g[y0:y1, x0:x1] & win] = i + 1
    _, (iy, ix) = distance_transform_edt(seed == 0, return_indices=True)
    nearest = np.zeros(cl.shape, np.int32)
    nearest[y0:y1, x0:x1] = seed[iy, ix]
    parts = [cl & (nearest == i + 1) for i in range(len(groups))]
    keep = [p for p in parts if p.sum() >= cfg['obj_min_cells']]
    return keep if len(keep) >= 2 else [cl]


def judge(bgr, depth_mm, k, plane, candidates, labels, sam, cfg, merge_cover=.5, merge_gap_m=.3, extra=()):
    """candidates: [{'id','index','class_id','box'(640 xyxy),'position'(xyz 또는 None)}] — 깊이 장애물·등록 항목(YOLO 제외).
    labels: (H//CELL, W//CELL) uint16, 값 = index + 1.
    반환 (objects, hints, times). objects: core.recognize에 넣을 수 있는 dict(id, source, cells, obst, box, position, distance_m, parent).
    hints: [{'action': 'split', 'id', 'parts': [xyxy...]} | {'action': 'merge', 'id', 'merge_with'}] (이름 힌트는 호출한 쪽이 붙인다)."""
    import time
    t0 = time.perf_counter()
    tensor, _, pad = core.letterbox(bgr)
    o0, o1 = sam(tensor)
    t1 = time.perf_counter()
    masks = core.sam_masks(o0, o1, pad[1])
    obst, _, dist, xyz = core.obstacle_cells(depth_mm, k, plane, [], None, cfg)
    objects, hints = decide(masks, obst, dist, xyz, candidates, labels, cfg, merge_cover, merge_gap_m, extra)
    t2 = time.perf_counter()
    return objects, hints, dict(sam_ms=(t1 - t0) * 1e3, judge_ms=(t2 - t1) * 1e3, sam_masks=int(len(masks)))


def decide(masks, obst, dist, xyz, candidates, labels, cfg, merge_cover=.5, merge_gap_m=.3, extra=()):
    """judge의 판단 부분(FastSAM 실행 뒤). masks: (N, 120, 160) bool, obst·dist·xyz: core.obstacle_cells 결과.
    extra: 등록 비교만 할 YOLO 후보(같은 dict 형식 + class_id). 나누기·합치기 없이 칸 그대로 물체를 만들고 'yolo'=클래스를 붙인다."""
    if labels.shape != obst.shape:
        raise ValueError(f'칸 번호 영상 크기 {labels.shape}가 처리 칸 {obst.shape}와 다릅니다.')
    objects, hints = [], []
    whole = {}
    top = int(labels.max())
    sizes = np.bincount(labels.ravel(), minlength=top + 1)
    # 조각×후보 겹친 칸 수를 한 번에 센다(조각마다 칸 번호 bincount). 행 = 조각, 열 = 칸 번호 값(index + 1).
    overlap = np.stack([np.bincount(labels[m], minlength=top + 1) for m in masks]) if len(masks) else np.zeros((0, top + 1), int)
    for c in candidates:
        v = c['index'] + 1
        cl = labels == v
        whole[c['id']] = cl
        parts = split_parts(cl, masks, overlap[:, v] if v <= top else np.zeros(len(masks), int), xyz, cfg)
        if len(parts) >= 2:
            boxes = [core.cell_box(p) for p in parts]
            hints.append(dict(action='split', id=c['id'], parts=boxes))
            pieces = [(f"{c['id']}-{n}", p, b) for n, (p, b) in enumerate(zip(parts, boxes), 1)]
        else:
            pieces = [(c['id'], cl, [int(round(v)) for v in c['box']])]
        for oid, cells, box in pieces:
            o = dict(id=oid, parent=c['id'], source='depth', cells=cells, obst=cells & obst, box=box)
            pos, d = core.nearest_point(o['obst'], dist, xyz) if o['obst'].any() else (None, float('nan'))
            if pos is None and c.get('position'):
                pos, d = list(c['position']), float(c['position'][2])
            o['position'], o['distance_m'] = pos, d
            objects.append(o)
    # YOLO 후보(11/16: 등록 이름이 YOLO 이름보다 우선): amr label_grid에 YOLO 점도 들어 있다(objects3d.yolo_points).
    for c in extra:
        cl = labels == c['index'] + 1
        if not cl.any():
            continue
        o = dict(id=c['id'], parent=c['id'], source='depth', cells=cl, obst=cl & obst, box=[int(round(v)) for v in c['box']],
                 yolo=c['class_id'])
        pos, d = core.nearest_point(o['obst'], dist, xyz) if o['obst'].any() else (None, float('nan'))
        if pos is None and c.get('position'):
            pos, d = list(c['position']), float(c['position'][2])
        o['position'], o['distance_m'] = pos, d
        objects.append(o)
    # 합치기: 나누지 않은 후보끼리만 본다.
    split_ids = {h['id'] for h in hints}
    value = {c['id']: c['index'] + 1 for c in candidates}
    usable = [c['id'] for c in candidates if c['id'] not in split_ids and value[c['id']] <= top and sizes[value[c['id']]] >= cfg['obj_min_cells']]
    prints = {}
    merged = set()
    for row in overlap:
        covered = [i for i in usable if i not in merged and row[value[i]] >= merge_cover * sizes[value[i]]]
        if len(covered) < 2:
            continue
        for i in covered:
            if i not in prints:
                prints[i] = core.footprint(whole[i], xyz)
        for a in range(len(covered)):
            for b in range(a + 1, len(covered)):
                i, j = covered[a], covered[b]
                if j in merged or prints[i] is None or prints[j] is None:
                    continue
                if footprint_gap(prints[i], prints[j]) <= merge_gap_m:
                    # amr은 id를 남기고 merge_with를 흡수한다(11/13 amr 리뷰). i를 남긴다.
                    hints.append(dict(action='merge', id=i, merge_with=j))
                    merged.add(j)
    return objects, hints


class HintKeeper:
    """amr은 나누기·합치기·이름 힌트를 기한(나누기·합치기 2초, 이름 3초) 안에 다시 받아야 유지한다(11/13 amr 리뷰).
    Jetson은 한 번 반영된 뒤에는 근거를 다시 못 보므로(조각은 더 나눌 게 없고, 합친 뒤엔 후보가 하나) 기억해서 다시 보낸다.
    - 나누기: 후보 id가 o<n>-<k>(amr이 나눈 조각)면 부모 o<n>별로 묶어, 조각이 보이는 동안 매 프레임 SPLIT(id=o<n>, 지금 조각 박스)
    - 합치기: 합친 쌍(남는 쪽 i, 흡수된 j)을 기억해, i가 보이고 j가 따로 안 보이는 동안 매 프레임 MERGE(id=i, merge_with=j). i가 forget_s 동안 안 보이면 잊는다.
    - 이름: 이번에 비교한 물체는 그 결과(NAME / 기준 미만이면 CLEAR_NAME). 비교하지 않은 물체(가까운 max_compare개 밖)는
      name_vote가 유지한 이름, 없으면 name_keep_s 안에 마지막으로 붙인 이름을 다시 보낸다. 조각 이름은 조각 id 그대로."""

    def __init__(self, forget_s=2., name_keep_s=10.):
        self.forget_s, self.name_keep_s = forget_s, name_keep_s
        self.merges = {}   # 남는 쪽 id → [흡수된 id, 마지막으로 본 시각]
        self.names = {}    # id → (이름, 점수, 마지막으로 비교해 이름을 붙인 시각)
        self.resent = dict(split=0, merge=0, name=0)

    def keep(self, candidates, hints, now):
        """decide 힌트에 다시 보낼 나누기·합치기를 더한 목록. candidates: judge에 넣은 후보(id, box 640 xyxy)."""
        out = list(hints)
        ids = {c['id'] for c in candidates}
        split_now = {h['id'] for h in hints if h['action'] == 'split'}
        pieces = {}
        for c in candidates:
            parent, _, k = str(c['id']).rpartition('-')
            if parent[:1] == 'o' and parent[1:].isdigit() and k.isdigit():
                pieces.setdefault(parent, []).append((int(k), [float(v) for v in c['box']]))
        for parent, parts in pieces.items():
            if parent not in split_now and len(parts) >= 2:
                out.append(dict(action='split', id=parent, parts=[b for _, b in sorted(parts)], resent=True))
                self.resent['split'] += 1
        for h in hints:
            if h['action'] == 'merge':
                self.merges[h['id']] = [h['merge_with'], now]
        merged_now = {h['id'] for h in hints if h['action'] == 'merge'}
        for keep_id, item in list(self.merges.items()):
            if keep_id in ids:
                item[1] = now
            if now - item[1] > self.forget_s or item[0] in ids and keep_id not in merged_now:
                del self.merges[keep_id]  # 남는 쪽이 오래 안 보이거나, 흡수된 쪽이 따로 다시 나타남(amr이 풀었거나 Jetson이 합치지 않음)
            elif keep_id in ids and keep_id not in merged_now:
                out.append(dict(action='merge', id=keep_id, merge_with=item[0], resent=True))
                self.resent['merge'] += 1
        return out

    def name_hints(self, objects, classes, now):
        """[(action 'name'|'clear_name', id, 이름 또는 '', 점수)]. classes: 후보 id → IPC가 붙인 class_id."""
        out = []
        for o in objects:
            oid = o['id']
            if 'score' in o and not o.get('held'):
                if o.get('name'):
                    self.names[oid] = (o['name'], float(o['score']), now)
                    out.append(('name', oid, o['name'], float(o['score'])))
                else:
                    self.names.pop(oid, None)
                    if str(classes.get(oid, '')).startswith('registered:') and not o.get('pending'):
                        out.append(('clear_name', oid, '', float(o['score'])))
            elif o.get('held') and o.get('name'):
                out.append(('name', oid, o['name'], float(o['score'])))
                self.resent['name'] += 1
            elif oid in self.names and now - self.names[oid][2] <= self.name_keep_s:
                name, score, _ = self.names[oid]
                out.append(('name', oid, name, score))
                self.resent['name'] += 1
        for oid in [k for k, v in self.names.items() if now - v[2] > self.name_keep_s]:
            del self.names[oid]
        return out
