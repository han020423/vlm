"""SAM 전체 분할 + 깊이로 장애물 물체를 뽑아 amr 깊이 박스와 비교한다(기록 재생, 오프라인).

물체 뽑기(결과를 보기 전에 고정한 규칙):
  1) 깊이 → 광학 좌표 3D 점 → amr 기록의 바닥 평면(floor_from_scene.optical_plane)으로 높이.
     장애물 화소 = 깊이 있음 + 거리 0.3~5m + 바닥 위 0.05~1.0m (amr obstacle_config와 같은 값)
  2) 4×4 화소 칸(160×120)으로 묶음: 장애물 화소 4개 이상 = 장애물 칸, 깊이 있는 화소 4개 미만 = 깊이 없는 칸
  3) FastSAM 전체 마스크를 큰 것부터: 마스크 안 깊이 있는 칸의 절반 이상이 장애물이고 장애물 칸 10개 이상이면 물체.
     물체 칸 = 마스크 ∩ (장애물 칸 ∪ 깊이 없는 칸) 중 아직 다른 물체가 가져가지 않은 칸
  4) SAM 물체가 가져가지 않은 장애물 칸은 깊이 연속(이웃 칸 깊이 차 0.25m 미만)으로 묶는다.
     물체 기준(10칸)보다 작은 묶음만, SAM 물체에 맞닿고 맞닿은 곳 깊이 차가 0.25m 미만이면 그 물체에 붙이고
     (amr split_touching의 작은 조각 붙이기와 같은 뜻),
     아니면 6칸 이상일 때 '깊이 보충' 물체
  0) amr가 찾은 벽(scene.walls: 박스 + 앞뒤 거리 범위 ±0.1m) 안의 장애물 칸은 뺀다(amr 장애물 박스도 벽을 뺌)
  5) YOLO 사람 박스 안에 장애물 칸이 절반 이상인 물체는 사람으로 보고 뺀다(amr도 YOLO와 겹치는 깊이 박스를 합침)
--leftover amr (섞는 방식): 4)를 하지 않는다. 대신 amr 박스마다 SAM 물체가 덮지 않은 장애물 칸이 10칸 이상 남으면
  그 남은 칸만 감싸는 박스 하나('amr' 물체)로 남기고, 박스 안 장애물 칸이 10칸 미만이면 amr 박스를 그대로 둔다.
--leftover amr5 (v5): amr과 같되 ① 물체 박스가 YOLO 사람 박스와 IoU 0.5 이상일 때만 사람으로 보고 빼고(사람 칸은
  흰 박스로도 남기지 않음) ② 남은 칸이 amr 박스 장애물 칸의 30% 이상일 때만 흰 박스로 남긴다(SAM 물체 가장자리 찌꺼기 제외).
비교: amr 깊이 박스마다 이 방식 물체가 몇 개로 나뉘는지, amr 박스 안 장애물 칸이 얼마나 덮이는지.

실행(WSL, OpenVINO): python3 sam_depth_objects.py --session <기록> --models <ONNX 폴더> --out <폴더> [--sheet-frames 1 34 ...]
실행(Jetson, TensorRT): python3 sam_depth_objects.py --backend trt --models <엔진 폴더> ... (깊이 png 필요)
"""
import argparse
from collections import deque
import json
from pathlib import Path
import statistics as st
import time

import cv2
import numpy as np

import jetson_sam_dino as m
from floor_from_scene import optical_plane

CELL, MIN_RANGE, MAX_RANGE, MIN_H, MAX_H = 4, 0.3, 5.0, 0.05, 1.0
CELL_OBST_PX, CELL_VALID_PX = 4, 4
OBJ_MIN_CELLS, OBJ_MIN_FRAC = 10, 0.5
FALLBACK_DZ, FALLBACK_MIN_CELLS = 0.25, 6


def obstacle_cells(depth_mm, K, plane):
    """(120,160) 칸별 장애물 여부, 깊이 없음 여부, 장애물 화소 평균 거리."""
    z = depth_mm.astype(np.float32) / 1000.0
    h, w = z.shape
    fx, cx, fy, cy = K[0], K[2], K[4], K[5]
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    n = np.asarray(plane['normal'], np.float32)
    height = n[0] * (u - cx) * z / fx + n[1] * (v - cy) * z / fy + n[2] * z + plane['d']
    valid = z > 0
    obst = valid & (z >= MIN_RANGE) & (z <= MAX_RANGE) & (height >= MIN_H) & (height <= MAX_H)
    block = lambda a: a.reshape(h // CELL, CELL, w // CELL, CELL).sum((1, 3))
    n_obst, n_valid = block(obst), block(valid)
    zsum = block(np.where(obst, z, 0))
    dist = np.where(n_obst > 0, zsum / np.maximum(n_obst, 1), np.nan)
    return n_obst >= CELL_OBST_PX, n_valid < CELL_VALID_PX, dist, obst


def full_masks(out0, protos):
    """NMS 뒤 모든 마스크(160×160 letterbox 격자)."""
    p = out0[0].T
    p = p[p[:, 4] >= m.SAM_CONF]
    if not len(p):
        return np.zeros((0, 160, 160), bool)
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    keep = m.nms(boxes, p[:, 4], m.SAM_IOU)
    return m.sam_masks(out0, protos, [list(b / 4) for b in boxes[keep]])[0]


def remove_walls(obst, dist, scene):
    """amr 벽 박스 안에서 벽 거리 범위에 드는 장애물 칸을 지운다."""
    out = obst.copy()
    for wall in scene.get('walls') or []:
        x1, y1, x2, y2 = wall['box_xyxy']
        lo, hi = wall['forward_range_m']
        region = np.zeros_like(obst)
        region[int(y1) // CELL:int(np.ceil(y2 / CELL)), int(x1) // CELL:int(np.ceil(x2 / CELL))] = True
        out &= ~(region & (dist >= lo - 0.1) & (dist <= hi + 0.1))
    return out


def attach_or_keep(residue, dist, objects):
    """남은 장애물 칸 묶음을 맞닿은 SAM 물체에 붙이거나(깊이 차 FALLBACK_DZ 미만), 충분히 크면 깊이 보충 물체로."""
    kernel = np.ones((3, 3), np.uint8)
    near = []
    for ob in objects:
        zgrid = np.where(ob['obst'], dist, 0).astype(np.float32)
        count = cv2.filter2D(ob['obst'].astype(np.float32), -1, kernel, borderType=cv2.BORDER_CONSTANT)
        zsum = cv2.filter2D(zgrid, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        near.append((count > 0, np.where(count > 0, zsum / np.maximum(count, 1), np.nan)))
    extra = []
    for group in components(residue, dist, 1):
        best, best_n = None, 0
        for i, (touch, zmean) in enumerate(near if group.sum() < OBJ_MIN_CELLS else []):
            ok = group & touch & (np.abs(dist - zmean) < FALLBACK_DZ)
            if ok.sum() > best_n:
                best, best_n = i, int(ok.sum())
        if best is not None:
            objects[best]['cells'] = objects[best]['cells'] | group
            objects[best]['obst'] = objects[best]['obst'] | group
        elif group.sum() >= FALLBACK_MIN_CELLS:
            extra.append(dict(source='depth', cells=group, obst=group))
    return objects + extra


def components(cells, dist, min_cells=FALLBACK_MIN_CELLS):
    """깊이가 이어지는 장애물 칸 묶음(4-이웃, 깊이 차 FALLBACK_DZ 미만)."""
    seen = np.zeros_like(cells)
    groups = []
    H, W = cells.shape
    for y0, x0 in zip(*np.nonzero(cells)):
        if seen[y0, x0]:
            continue
        queue, group = deque([(y0, x0)]), []
        seen[y0, x0] = True
        while queue:
            y, x = queue.popleft()
            group.append((y, x))
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= yy < H and 0 <= xx < W and cells[yy, xx] and not seen[yy, xx] \
                        and abs(dist[yy, xx] - dist[y, x]) < FALLBACK_DZ:
                    seen[yy, xx] = True
                    queue.append((yy, xx))
        if len(group) >= min_cells:
            ys, xs = zip(*group)
            mask = np.zeros_like(cells)
            mask[list(ys), list(xs)] = True
            groups.append(mask)
    return groups


def cell_box(mask):
    ys, xs = np.nonzero(mask)
    return [int(xs.min() * CELL), int(ys.min() * CELL), int((xs.max() + 1) * CELL), int((ys.max() + 1) * CELL)]


def overlap_small(a, b):
    """두 박스 교집합 / 작은 박스 넓이."""
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / small if small > 0 else 0.0


def box_iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def amr_leftover(scene, obst, dist, sam_objects, min_frac=0.0, extra_claimed=None):
    """amr 박스 중 SAM 물체가 덮지 않은 부분. 반환: 물체 목록, amr 박스별 처리(replaced/partial/untouched/few).
    min_frac: 남은 칸이 박스 장애물 칸의 이 비율 이상일 때만 남김(v5 0.3, v4 0). extra_claimed: 남기지 않을 칸(사람)."""
    claimed = np.any([ob['cells'] for ob in sam_objects], 0) if sam_objects else np.zeros_like(obst)
    if extra_claimed is not None:
        claimed = claimed | extra_claimed
    objects, status = [], []
    for d in amr_boxes(scene):
        x1, y1, x2, y2 = d['box_xyxy']
        region = np.zeros_like(obst)
        region[int(y1) // CELL:int(np.ceil(y2 / CELL)), int(x1) // CELL:int(np.ceil(x2 / CELL))] = True
        cells = obst & region
        if cells.sum() < OBJ_MIN_CELLS:
            z = d['position_xyz'][2] if d['position_xyz'] else float('nan')
            objects.append(dict(source='amr', id=d['id'], cells=cells, obst=cells, box=[int(v) for v in d['box_xyxy']], distance_m=z))
            status.append('few')
            continue
        rest = cells & ~claimed
        covered = 1 - rest.sum() / cells.sum()
        if rest.sum() >= OBJ_MIN_CELLS and rest.sum() >= min_frac * cells.sum():
            objects.append(dict(source='amr', id=d['id'], cells=rest, obst=rest, box=cell_box(rest),
                                distance_m=float(np.nanpercentile(dist[rest], 5))))
            status.append('untouched' if covered < 0.1 else 'partial')
        else:
            status.append('replaced')
    return objects, status


def extract(bgr, depth_mm, scene, sam, leftover='depth', walls=True):
    """한 프레임 → 물체 목록과 단계별 시간."""
    t0 = time.perf_counter()
    tensor, r, pad = m.letterbox(bgr)
    if abs(r - 1) > 1e-6 or pad[0] != 0:
        raise ValueError('640×480 입력만 처리한다')
    t1 = time.perf_counter()
    o0, o1 = sam(tensor)
    t2 = time.perf_counter()
    masks = full_masks(o0, o1)[:, pad[1] // CELL:pad[1] // CELL + 120, :]
    t3 = time.perf_counter()
    obst, nodepth, dist, _ = obstacle_cells(depth_mm, scene['camera_k'], optical_plane(scene))
    if walls:
        obst = remove_walls(obst, dist, scene)
    valid = ~nodepth
    claimed = np.zeros_like(obst)
    objects = []
    for mk in sorted(masks, key=lambda a: -a.sum()):
        o = mk & obst & ~claimed
        if o.sum() < OBJ_MIN_CELLS or o.sum() < OBJ_MIN_FRAC * (mk & valid).sum():
            continue
        cells = mk & (obst | nodepth) & ~claimed
        claimed |= cells
        objects.append(dict(source='sam', cells=cells, obst=o))
    t4 = time.perf_counter()
    if leftover == 'depth':
        objects = attach_or_keep(obst & ~claimed, dist, objects)
    people = [d['box_xyxy'] for d in scene['detections'] if d['class_id'] == 'person']
    kept, person_cells = [], np.zeros_like(obst)
    for ob in objects:
        ob['box'] = cell_box(ob['cells'])
        if leftover == 'amr5':
            # v5: 물체 박스가 사람 박스와 IoU 0.5 이상일 때만 사람(사람 박스에 걸친 책상은 남김). 사람 칸은 흰 박스로도 남기지 않음
            if any(box_iou(ob['box'], p) >= 0.5 for p in people):
                person_cells |= ob['cells']
                continue
        else:
            inside = 0
            for x1, y1, x2, y2 in people:
                region = np.zeros_like(obst)
                region[int(y1) // CELL:int(np.ceil(y2 / CELL)), int(x1) // CELL:int(np.ceil(x2 / CELL))] = True
                inside = max(inside, (ob['obst'] & region).sum())
            if inside >= 0.5 * ob['obst'].sum():
                continue
        ob['distance_m'] = float(np.nanpercentile(dist[ob['obst']], 5))
        kept.append(ob)
    status = None
    if leftover in ('amr', 'amr5'):
        extra, status = amr_leftover(scene, obst, dist, kept, 0.3 if leftover == 'amr5' else 0.0,
                                     person_cells if leftover == 'amr5' else None)
        kept += extra
    t5 = time.perf_counter()
    timing = dict(sam_pre_ms=(t1 - t0) * 1e3, sam_infer_ms=(t2 - t1) * 1e3, sam_masks_ms=(t3 - t2) * 1e3,
                  depth_assign_ms=(t4 - t3) * 1e3, fallback_ms=(t5 - t4) * 1e3, total_ms=(t5 - t0) * 1e3)
    return kept, obst, nodepth, masks, timing, status


def amr_boxes(scene):
    return [d for d in scene['detections'] if d['class_id'] == 'obstacle' or d['class_id'].startswith('registered:')]


def compare(objects, obst, scene):
    """amr 박스마다: 안의 장애물 칸, 그 칸을 가진 이 방식 물체 수(각 물체가 박스 장애물 칸의 10% 이상), 덮인 비율."""
    rows = []
    for d in amr_boxes(scene):
        x1, y1, x2, y2 = d['box_xyxy']
        region = np.zeros_like(obst)
        region[int(y1) // CELL:int(np.ceil(y2 / CELL)), int(x1) // CELL:int(np.ceil(x2 / CELL))] = True
        cells = obst & region
        total = int(cells.sum())
        if total < OBJ_MIN_CELLS:
            rows.append(dict(id=d['id'], obstacle_cells=total, parts=None, covered=None))
            continue
        shares = [int((ob['obst'] & cells).sum()) for ob in objects]
        parts = [s for s in shares if s >= 0.1 * total]
        covered = int((np.any([ob['cells'] for ob in objects], 0) & cells).sum()) if objects else 0
        rows.append(dict(id=d['id'], obstacle_cells=total, parts=len(parts), covered=covered / total,
                         sam_parts=sum(1 for ob, s in zip(objects, shares) if s >= 0.1 * total and ob['source'] == 'sam')))
    return rows


def draw(bgr, depth_mm, scene, objects, obst, index):
    """한 프레임 3칸: amr 박스 / 깊이 장애물 칸 / SAM+깊이 물체."""
    rng = np.random.default_rng(index)
    p1 = bgr.copy()
    for d in scene['detections']:
        x1, y1, x2, y2 = (int(v) for v in d['box_xyxy'])
        person = d['class_id'] == 'person'
        color = (0, 0, 255) if person else (0, 255, 0)
        cv2.rectangle(p1, (x1, y1), (x2, y2), color, 2)
        z = d['position_xyz'][2] if d['position_xyz'] else float('nan')
        m_label(p1, d['class_id'] if person else f"{d['id']} {z:.1f}m", (x1 + 2, max(12, y1 + 14)), color)
    m_label(p1, f'#{index} amr depth boxes: {len(amr_boxes(scene))}', (6, 470), (255, 255, 255))
    p2 = (bgr * 0.3).astype(np.uint8)
    big = np.kron(obst, np.ones((CELL, CELL), bool))
    p2[big] = (0, 200, 255)
    m_label(p2, 'depth obstacle pixels (0.05-1.0m above floor)', (6, 470), (255, 255, 255))
    p3 = (bgr * 0.35).astype(np.uint8)
    for ob in objects:
        color = rng.integers(80, 255, 3) if ob['source'] == 'sam' else np.array([150, 150, 150]) if ob['source'] == 'depth'             else np.array([255, 255, 255])
        big = np.kron(ob['cells'], np.ones((CELL, CELL), bool))
        p3[big] = (bgr[big] * 0.4 + color * 0.6).astype(np.uint8)
        x1, y1, x2, y2 = ob['box']
        c = tuple(int(v) for v in color)
        cv2.rectangle(p3, (x1, y1), (x2, y2), c, 2 if ob['source'] == 'sam' else 1)
        tag = {'sam': '', 'depth': ' D', 'amr': ' ' + ob.get('id', '')}[ob['source']]
        m_label(p3, f"{ob['distance_m']:.1f}m" + tag, (x1 + 2, max(12, y1 + 14)), c)
    n_sam = sum(ob['source'] == 'sam' for ob in objects)
    other = 'amr leftover (white)' if any(ob['source'] == 'amr' for ob in objects) else 'depth-only (D, gray)'
    m_label(p3, f'SAM objects: {n_sam} + {other}: {len(objects) - n_sam}', (6, 470), (255, 255, 255))
    return np.hstack([p1, p2, p3])


def m_label(img, text, xy, color):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.45, tuple(int(c) for c in color), 1, cv2.LINE_AA)


def summary(values):
    return dict(n=len(values), mean=st.mean(values), p95=float(np.percentile(values, 95)), max=max(values)) if values else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, required=True)
    ap.add_argument('--models', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--backend', choices=('openvino', 'trt'), default='openvino')
    ap.add_argument('--sheet-frames', type=int, nargs='*', default=[])
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--sim512', action='store_true', help='영상·깊이를 512로 줄였다 640으로 키워 IPC 전송을 흉내냄')
    ap.add_argument('--no-walls', action='store_true', help='기록의 amr 벽(scene.walls)으로 장애물을 빼지 않음')
    ap.add_argument('--leftover', choices=('depth', 'amr', 'amr5'), default='depth',
                    help='SAM이 못 덮은 장애물: 깊이 조각(v3) / amr 박스(v4) / amr 박스 30%%·사람 IoU(v5)')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sam = m.Engine(args.models / 'fastsam_s_fp16.plan') if args.backend == 'trt' else m.OpenVinoModel(args.models / 'fastsam_s.onnx')
    scenes = sorted(args.session.glob('*_scene.json'))
    frames, timings, sheets = [], [], {}
    for k, path in enumerate(scenes):
        scene = json.loads(path.read_text())
        base = str(path).replace('_scene.json', '')
        bgr = cv2.imread(base + '_rgb.png', cv2.IMREAD_COLOR)
        depth = cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED)
        if bgr is None or depth is None or scene.get('floor') is None:
            continue
        if args.sim512:
            bgr, depth = m.sim512(bgr, depth)
        objects, obst, nodepth, masks, timing, status = extract(bgr, depth, scene, sam, args.leftover, not args.no_walls)
        if k >= args.warmup:
            timings.append(timing)
        rows = compare(objects, obst, scene)
        frames.append(dict(frame=k, stamp_ns=scene['stamp_ns'], amr_boxes=len(amr_boxes(scene)),
                           sam_objects=sum(o['source'] == 'sam' for o in objects),
                           depth_objects=sum(o['source'] == 'depth' for o in objects),
                           amr_objects=sum(o['source'] == 'amr' for o in objects), amr_status=status, sam_masks=int(len(masks)),
                           objects=[dict(source=o['source'], box=o['box'], distance_m=o['distance_m']) for o in objects],
                           amr=rows))
        if k in args.sheet_frames:
            sheets[k] = draw(bgr, depth, scene, objects, obst, k)
    compared = [r for f in frames for r in f['amr'] if r['parts'] is not None]
    report = dict(schema_version=1, backend=args.backend, session=args.session.name, frames=len(frames),
                  rules=dict(range_m=[MIN_RANGE, MAX_RANGE], height_m=[MIN_H, MAX_H], cell_px=CELL, obj_min_cells=OBJ_MIN_CELLS,
                             obj_min_frac=OBJ_MIN_FRAC, fallback_dz_m=FALLBACK_DZ, fallback_min_cells=FALLBACK_MIN_CELLS,
                             sam_conf=m.SAM_CONF, sam_iou=m.SAM_IOU),
                  leftover=args.leftover,
                  per_frame=dict(amr_boxes=st.mean(f['amr_boxes'] for f in frames), sam_objects=st.mean(f['sam_objects'] for f in frames),
                                 depth_objects=st.mean(f['depth_objects'] for f in frames), amr_objects=st.mean(f['amr_objects'] for f in frames)),
                  amr_box_status={k: sum((f['amr_status'] or []).count(k) for f in frames) for k in ('replaced', 'partial', 'untouched', 'few')},
                  amr_boxes_compared=len(compared),
                  amr_box_parts={str(n): sum(1 for r in compared if min(r['parts'], 3) == n) for n in range(4)},
                  amr_box_covered_mean=st.mean(r['covered'] for r in compared),
                  amr_box_covered_below_50=sum(r['covered'] < 0.5 for r in compared),
                  amr_box_covered_below_80=sum(r['covered'] < 0.8 for r in compared),
                  # 흰 박스(amr 남은 부분)가 SAM 물체 박스와 작은 쪽의 절반 이상 겹치는 수(같은 물체 중복 추정)
                  leftover_boxes=sum(1 for f in frames for o in f['objects'] if o['source'] == 'amr'),
                  leftover_overlapping_sam=sum(1 for f in frames for o in f['objects'] if o['source'] == 'amr' and any(
                      overlap_small(o['box'], q['box']) > 0.5 for q in f['objects'] if q['source'] == 'sam')),
                  timing={k: summary([t[k] for t in timings]) for k in timings[0]})
    (args.out / 'objects.json').write_text(json.dumps(report, ensure_ascii=False, indent=1))
    (args.out / 'frames.json').write_text(json.dumps(frames, ensure_ascii=False))
    if sheets:
        pages = [sheets[k] for k in args.sheet_frames if k in sheets]
        for i in range(0, len(pages), 4):
            cv2.imwrite(str(args.out / f'compare_{i // 4}.jpg'), np.vstack(pages[i:i + 4]), [cv2.IMWRITE_JPEG_QUALITY, 82])
    print(json.dumps({k: v for k, v in report.items() if k not in ('rules',)}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
