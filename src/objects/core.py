"""물체 나누기·등록 비교 처리(ROS와 무관한 순수 계산). jetson_objects 노드와 기록 재생 시험이 같이 쓴다.

근거 시험(2026-11-02, results/sam_depth_objects_20261102, registry_abc_20261102, sim512_20261102):
- 물체 나누기 v5: FastSAM 전체 조각 중 깊이로 장애물인 조각을 물체로, SAM이 못 덮은 amr 박스 부분은 남은 부분으로.
- 등록 비교 C: SAM 모양 안 DINOv2 patch 평균(모양 없으면 전체 patch 평균), 물체별 최대 코사인.
- 입력은 IPC가 보내는 512 영상·깊이를 640으로 키워(컬러 bilinear, 깊이 최근접) 처리한다. 512 시험과 같은 방식.

좌표: 처리는 640×480 원본 좌표, 4×4 화소 칸(160×120). 출력 박스는 호출한 쪽이 전송 좌표로 바꾼다.
"""
import ctypes
from pathlib import Path
import time

import cv2
import numpy as np

W, H = 640, 480
CELL = 4
SAM_SIZE, SAM_CONF, SAM_IOU, SAM_MAX = 640, 0.4, 0.9, 100
DINO_SIZE, PATCH = 224, 14
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)
# 오답 등록(11/17): 갤러리 물체 이름이 이것으로 시작하면 헷갈리는 물체다. 1위가 오답이면 이름을 붙이지 않는다.
NEGATIVE_PREFIX = 'neg_'

DEFAULTS = dict(min_range_m=0.3, max_range_m=5.0, min_height_m=0.05, max_height_m=1.0, obj_min_cells=10, obj_min_frac=0.5,
                leftover_min_frac=0.3, person_iou=0.5, padding=0.1, max_compare=4, threshold=0.61,
                wall_keep_in_amr_boxes=True,
                # 박스 정리(11/03 시험 중, 0이면 꺼짐 = v5 그대로)
                min_area_m2=0.0,          # ② 장애물 칸 박스의 실제 넓이(m², 깊이 중앙값으로 환산)가 이보다 작은 조각 버림
                split_eps_m=0.0,          # ③ 조각 안 장애물 칸을 깊이로 이어 묶음. 이웃 칸 깊이 차 ≤ eps_m + eps_rel×거리면 같은 덩어리
                merge_eps_m=0.0,          # ① 맞닿은 물체끼리 맞닿은 곳 깊이 차가 같은 기준 이하면 합침
                depth_eps_rel=0.03,
                # 물체 만드는 방식(11/03): v5 = SAM 조각 + amr 남은 부분, depth = 깊이로 먼저 묶기(A0)
                mode='v5',
                sam_split='',             # depth 모드: '' 나누지 않음(A0), 'footprint' SAM 조각 + 바닥 자리로 큰 덩어리 나누기(A2)
                contain_ioa=0.0)          # depth 모드: 큰 박스 안에 자기 넓이의 이 비율 이상 들어간 박스 뺌(0 = 끔)


# ---------- 모델 실행 ----------
class TrtModel:
    """TensorRT 엔진. 입력 'image' 하나, 출력은 엔진 순서대로 numpy 배열 목록."""
    def __init__(self, path, max_batch=1):
        import tensorrt as trt
        self.trt = trt
        self.cudart = ctypes.CDLL('/usr/local/cuda/lib64/libcudart.so')
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f'TensorRT 엔진을 읽지 못했습니다: {path}')
        self.context = self.engine.create_execution_context()
        self.stream = ctypes.c_void_p()
        self._check(self.cudart.cudaStreamCreate(ctypes.byref(self.stream)))
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        shape = list(self.engine.get_tensor_shape('image'))
        shape[0] = max_batch
        self.context.set_input_shape('image', shape)
        self.buffers = {}
        for name in names:
            pointer = ctypes.c_void_p()
            self._check(self.cudart.cudaMalloc(ctypes.byref(pointer), ctypes.c_size_t(int(np.prod(self.context.get_tensor_shape(name))) * 4)))
            self.buffers[name] = pointer
            self.context.set_tensor_address(name, pointer.value)

    def _check(self, code):
        if code != 0:
            raise RuntimeError(f'CUDA error {code}')

    def __call__(self, tensor):
        tensor = np.ascontiguousarray(tensor, np.float32)
        self.context.set_input_shape('image', tensor.shape)
        self._check(self.cudart.cudaMemcpyAsync(self.buffers['image'], tensor.ctypes.data_as(ctypes.c_void_p),
                                                ctypes.c_size_t(tensor.nbytes), 1, self.stream))
        if not self.context.execute_async_v3(self.stream.value):
            raise RuntimeError('TensorRT 실행 실패')
        out = []
        for name in self.outputs:
            a = np.empty(tuple(self.context.get_tensor_shape(name)), np.float32)
            self._check(self.cudart.cudaMemcpyAsync(a.ctypes.data_as(ctypes.c_void_p), self.buffers[name],
                                                    ctypes.c_size_t(a.nbytes), 2, self.stream))
            out.append(a)
        self._check(self.cudart.cudaStreamSynchronize(self.stream))
        return out


class OvModel:
    """PC 시험용: 같은 ONNX를 OpenVINO CPU로."""
    def __init__(self, path):
        import openvino as ov
        self.compiled = ov.Core().compile_model(str(path), 'CPU', {'PERFORMANCE_HINT': 'LATENCY'})
        self.request = self.compiled.create_infer_request()

    def __call__(self, tensor):
        r = self.request.infer({0: np.ascontiguousarray(tensor, np.float32)})
        return [np.asarray(r[o], np.float32) for o in self.compiled.outputs]


def load_models(model_dir, backend='trt'):
    model_dir = Path(model_dir)
    if backend == 'trt':
        return TrtModel(model_dir / 'fastsam_s_fp16.plan'), TrtModel(model_dir / 'dinov2_s_fp16.plan', max_batch=8)
    return OvModel(model_dir / 'fastsam_s.onnx'), OvModel(model_dir / 'dinov2_s.onnx')


# ---------- 입력 ----------
def decode_depth(fmt, raw):
    """compressed_depth_image_transport 16UC1 PNG(12바이트 헤더 + PNG) → uint16 배열."""
    import struct
    if 'compressedDepth' not in fmt or len(raw) <= 12:
        raise ValueError(f'지원하지 않는 깊이 형식: {fmt}')
    if struct.unpack('<i', raw[:4])[0] != 1:
        raise ValueError('compressedDepth PNG가 아닙니다.')
    depth = cv2.imdecode(np.frombuffer(raw[12:], np.uint8), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype != np.uint16:
        raise ValueError('깊이 PNG 해석 실패')
    return depth


def quat_to_matrix(x, y, z, w):
    """쿼터니언 → 회전 행렬(열 = 상자 x·y·z축의 광학 좌표). amr 벽 bbox.center.orientation은 상자 → 광학 회전."""
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float32)


def to_processing(bgr, depth, k):
    """전송 영상(512 등) → 640×480 처리 입력. 컬러 bilinear, 깊이 최근접, K는 같은 배율."""
    s = W / bgr.shape[1]
    if s != 1:
        bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_LINEAR)
        depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
        k = [k[0] * s, k[1], k[2] * s, k[3], k[4] * s, k[5] * s, k[6], k[7], k[8]]
    return bgr, depth, list(k), s


# ---------- FastSAM ----------
def letterbox(bgr):
    h, w = bgr.shape[:2]
    r = SAM_SIZE / max(h, w)
    nw, nh = round(w * r), round(h * r)
    image = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else bgr
    left, top = (SAM_SIZE - nw) // 2, (SAM_SIZE - nh) // 2
    # 회색(114) 여백 텐서에 영상 부분만 채운다(uint8 캔버스를 만든 뒤 통째로 바꾸는 것과 같은 값, 더 빠름).
    tensor = np.full((1, 3, SAM_SIZE, SAM_SIZE), np.float32(114) / np.float32(255.0), np.float32)
    tensor[0, :, top:top + nh, left:left + nw] = image[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return tensor, r, (left, top)


def nms(boxes, scores, iou):
    order, keep = scores.argsort()[::-1], []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size and len(keep) < SAM_MAX:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1, yy1 = np.maximum(boxes[i, 0], boxes[rest, 0]), np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2, yy2 = np.minimum(boxes[i, 2], boxes[rest, 2]), np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) <= iou]
    return np.array(keep, int)


def sam_masks(out0, protos, pad_top):
    """FastSAM 원시 출력 → 처리 좌표 칸(120×160) 마스크들(NMS 뒤 전부, 자기 상자 밖 지움)."""
    p = out0[0].T
    p = p[p[:, 4] >= SAM_CONF]
    if not len(p):
        return np.zeros((0, H // CELL, W // CELL), bool)
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    keep = nms(boxes, p[:, 4], SAM_IOU)
    boxes, coef = boxes[keep] / 4.0, p[keep, 5:]
    top = pad_top // CELL
    # 자기 상자 밖은 어차피 지우므로 상자 안(영상 줄만)만 계수×proto를 계산한다.
    # 전체 격자 행렬곱 후 상자로 자르기와 240장 마스크가 같았고 Jetson에서 약 40ms → 2ms(einsum, numpy 행렬곱보다 빠름).
    masks = np.zeros((len(boxes), H // CELL, W // CELL), bool)
    for i, (x1, y1, x2, y2) in enumerate(np.ceil(boxes)):
        y1, y2 = max(int(y1), top), min(max(int(y2), 0), top + H // CELL)
        x1, x2 = max(int(x1), 0), max(int(x2), 0)
        if y2 > y1 and x2 > x1:
            masks[i, y1 - top:y2 - top, x1:x2] = np.einsum('k,kyx->yx', coef[i], protos[0][:, y1:y2, x1:x2]) > 0
    return masks


# ---------- 깊이 ----------
def points(depth_mm, k):
    z = depth_mm.astype(np.float32) / 1000.0
    # meshgrid 대신 행·열 벡터 브로드캐스트(같은 연산 순서라 값이 같음)
    u, v = np.arange(W, dtype=np.float32)[None, :], np.arange(H, dtype=np.float32)[:, None]
    return (u - k[2]) * z / k[0], (v - k[5]) * z / k[4], z


def in_walls(x, y, z, walls):
    """화소별 3D 점이 amr 벽 상자 안인지. walls: [(center(3), R(3×3, 열 = 상자 x·y·z축의 광학 좌표), size(3))]."""
    hit = np.zeros(z.shape, bool)
    p = np.stack([x, y, z], -1)
    for c, R, size in walls:
        q = (p - np.asarray(c, np.float32)) @ np.asarray(R, np.float32)
        hit |= (np.abs(q) <= np.asarray(size, np.float32) / 2).all(-1)
    return hit & (z > 0)


def obstacle_cells(depth_mm, k, plane, walls, keep_regions, cfg):
    """칸별 장애물 여부, 깊이 없음 여부, 장애물 화소 평균 거리, 화소 3D(x, y, z)."""
    x, y, z = points(depth_mm, k)
    n = np.asarray(plane['normal'], np.float32)
    height = n[0] * x + n[1] * y + n[2] * z + float(plane['d'])
    valid = z > 0
    obst = valid & (z >= cfg['min_range_m']) & (z <= cfg['max_range_m']) & (height >= cfg['min_height_m']) & (height <= cfg['max_height_m'])
    if walls:
        wall = in_walls(x, y, z, walls)
        if keep_regions is not None:
            wall &= ~keep_regions  # amr 장애물 박스 안 점은 벽으로 빼지 않음(벽에 붙은 물체 보호)
        obst &= ~wall
    block = lambda a: a.reshape(H // CELL, CELL, W // CELL, CELL).sum((1, 3))
    n_obst, n_valid = block(obst), block(valid)
    zsum = block(np.where(obst, z, 0))
    dist = np.where(n_obst > 0, zsum / np.maximum(n_obst, 1), np.nan)
    return n_obst >= 4, n_valid < 4, dist, (x, y, z)


def cell_box(mask):
    ys, xs = np.nonzero(mask)
    return [int(xs.min() * CELL), int(ys.min() * CELL), int((xs.max() + 1) * CELL), int((ys.max() + 1) * CELL)]


def cell_region(box):
    region = np.zeros((H // CELL, W // CELL), bool)
    # ROS 메시지(중심·크기)를 거친 좌표의 아주 작은 소수점 오차가 칸 경계 올림을 바꾸지 않게 먼저 반올림한다.
    x1, y1, x2, y2 = (round(float(v), 3) for v in box)
    region[max(0, int(y1) // CELL):int(np.ceil(y2 / CELL)), max(0, int(x1) // CELL):int(np.ceil(x2 / CELL))] = True
    return region


def box_iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nearest_point(cells, dist, xyz):
    """물체 칸 중 가까운 쪽 5% 거리 칸의 중심 화소 3D 점."""
    d = dist[cells]
    if not d.size or np.isnan(d).all():
        return None, float('nan')
    target = float(np.nanpercentile(d, 5))
    ys, xs = np.nonzero(cells)
    i = int(np.nanargmin(np.abs(dist[ys, xs] - target)))
    u, v = xs[i] * CELL + CELL // 2, ys[i] * CELL + CELL // 2
    x, y, z = (a[v, u] for a in xyz)
    if z <= 0:
        return None, target
    return [float(x), float(y), float(z)], target


# ---------- 박스 정리(②③①) ----------
def obstacle_area_m2(obst, dist, k):
    """물체 박스의 실제 넓이(가로×세로 화소를 장애물 칸 깊이 중앙값으로 m 환산).
    깊이가 있는 칸 넓이만 더하면 깊이가 많이 빈 가까운 물체(AMR 몸체 등)가 작게 나와서 박스 크기로 잰다(11/03)."""
    z = dist[obst]
    z = z[np.isfinite(z)]
    if not len(z):
        return 0.0
    x1, y1, x2, y2 = cell_box(obst)
    zm = float(np.median(z))
    return float(((x2 - x1) * zm / k[0]) * ((y2 - y1) * zm / k[4]))


def depth_components(obst, dist, cfg):
    """장애물 칸을 이웃(8방향)이고 깊이 차가 작은 것끼리 묶은 덩어리 번호(0 = 없음). 칸 격자판 DBSCAN에 해당."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ys, xs = np.nonzero(obst)
    if not len(ys):
        return np.zeros(obst.shape, np.int32), 0
    index = -np.ones(obst.shape, np.int64)
    index[ys, xs] = np.arange(len(ys))
    rows, cols = [], []
    h, w = obst.shape
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 < h) & (x2 >= 0) & (x2 < w)
        a, b = index[ys[ok], xs[ok]], index[y2[ok], x2[ok]]
        za, zb = dist[ys[ok], xs[ok]], dist[y2[ok], x2[ok]]
        keep = (b >= 0) & (np.abs(za - zb) <= cfg['split_eps_m'] + cfg['depth_eps_rel'] * np.minimum(za, zb))
        rows.append(a[keep]); cols.append(b[keep])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ys), len(ys)))
    n, labels = connected_components(graph, directed=False)
    out = np.zeros(obst.shape, np.int32)
    out[ys, xs] = labels + 1
    return out, n


def split_by_depth(cells, o, dist, cfg):
    """③ 한 SAM 조각을 깊이 덩어리로 나눈다. 기준(obj_min_cells) 이상인 덩어리만 남기고,
    깊이 없는 칸은 가장 가까운 덩어리에 붙인다. 덩어리가 하나면 원래 그대로."""
    labels, n = depth_components(o, dist, cfg)
    if n <= 1:
        return [(cells, o)]
    big = [i + 1 for i in range(n) if (labels == i + 1).sum() >= cfg['obj_min_cells']]
    if not big:
        return []
    from scipy.ndimage import distance_transform_edt
    seed = np.where(np.isin(labels, big), labels, 0)
    _, (iy, ix) = distance_transform_edt(seed == 0, return_indices=True)
    nearest = seed[iy, ix]
    rest = cells & ~o  # 깊이 없는 칸(작은 덩어리 칸은 버림)
    return [((rest & (nearest == b)) | (labels == b), labels == b) for b in big]


def merge_touching(objects, dist, cfg):
    """① 맞닿고(1칸 이내) 맞닿은 곳의 깊이 차가 기준 이하인 물체끼리 합친다(인접 영역 합치기). 고정 위치 amr 박스는 제외."""
    import cv2 as _cv2
    items = [o for o in objects if 'fixed_position' not in o]
    fixed = [o for o in objects if 'fixed_position' in o]
    kernel = np.ones((3, 3), np.uint8)
    parent = list(range(len(items)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    grown = [_cv2.dilate(o['cells'].astype(np.uint8), kernel).astype(bool) for o in items]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i]['obst'] & grown[j], items[j]['obst'] & grown[i]
            if not a.any() or not b.any():
                continue
            za, zb = np.nanmedian(dist[a]), np.nanmedian(dist[b])
            if np.isfinite(za) and np.isfinite(zb) and abs(za - zb) <= cfg['merge_eps_m'] + cfg['depth_eps_rel'] * min(za, zb):
                parent[root(j)] = root(i)
    groups = {}
    for i in range(len(items)):
        groups.setdefault(root(i), []).append(items[i])
    merged = []
    for g in groups.values():
        if len(g) == 1:
            merged.append(g[0])
            continue
        cells = np.any([o['cells'] for o in g], 0)
        obst = np.any([o['obst'] for o in g], 0)
        merged.append(dict(source='sam' if any(o['source'] == 'sam' for o in g) else 'amr', id=g[0]['id'],
                           cells=cells, obst=obst, box=cell_box(cells), merged=len(g)))
    return merged + fixed


# ---------- v5 물체 나누기 ----------
def footprint(part, xyz):
    """칸들의 바닥 자리(위에서 본 범위): 칸 가운데 화소 3D 점의 x(좌우)·z(앞) 10~90% 범위. 카메라가 거의 수평이라고 본다."""
    ys, xs = np.nonzero(part)
    x, z = xyz[0][ys * CELL + CELL // 2, xs * CELL + CELL // 2], xyz[2][ys * CELL + CELL // 2, xs * CELL + CELL // 2]
    ok = z > 0
    if ok.sum() < 3:
        return None
    return np.percentile(x[ok], 10), np.percentile(x[ok], 90), np.percentile(z[ok], 10), np.percentile(z[ok], 90)


def group_by_footprint(parts, xyz, cfg):
    """SAM 조각들 중 바닥 자리가 겹치는 것끼리 묶는다(책상 상판+다리는 하나, 책상 앞 AMR·나란한 사물함은 따로).
    겹침: 두 범위(각 변을 footprint_pad_m씩 넓힘)의 교집합이 작은 쪽 넓이의 footprint_overlap 이상."""
    pad, need = cfg.get('footprint_pad_m', 0.05), cfg.get('footprint_overlap', 0.3)
    fps = [footprint(p, xyz) for p in parts]
    parent = list(range(len(parts)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            a, b = fps[i], fps[j]
            if a is None or b is None:
                parent[root(j)] = root(i)  # 깊이 점이 거의 없으면 나눌 근거가 없어 합침
                continue
            a = (a[0] - pad, a[1] + pad, a[2] - pad, a[3] + pad)
            b = (b[0] - pad, b[1] + pad, b[2] - pad, b[3] + pad)
            ix = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
            iz = max(0.0, min(a[3], b[3]) - max(a[2], b[2]))
            small = min((a[1] - a[0]) * (a[3] - a[2]), (b[1] - b[0]) * (b[3] - b[2]))
            if small > 0 and ix * iz >= need * small:
                parent[root(j)] = root(i)
    groups = {}
    for i, p in enumerate(parts):
        groups.setdefault(root(i), np.zeros_like(p))
        groups[root(i)] |= p
    return list(groups.values())


def ncut_split(feat, tau, max_ncut, min_patches, depth=0, max_depth=2, log=None):
    """정규화 컷(MaskCut/Deep Spectral 방식)으로 조각 특징을 둘로 나누기를 반복한다. 반환: 원래 순번 배열 목록."""
    m = len(feat)
    idx = np.arange(m)
    if m < 2 * min_patches or depth >= max_depth:
        return [idx]
    sim = feat @ feat.T
    A = np.where(sim > tau, sim, 1e-5)
    d = A.sum(1)
    inv = 1.0 / np.sqrt(d)
    L = np.eye(m) - inv[:, None] * A * inv[None, :]
    _, vec = np.linalg.eigh(L)
    f = vec[:, 1] * inv
    a = f > f.mean()
    if a.sum() < min_patches or (~a).sum() < min_patches:
        return [idx]
    cut = A[a][:, ~a].sum()
    ncut = cut / A[a].sum() + cut / A[~a].sum()
    if log is not None:
        log.append(float(ncut))
    if ncut > max_ncut:
        return [idx]
    out = []
    for side in (np.nonzero(a)[0], np.nonzero(~a)[0]):
        for sub in ncut_split(feat[side], tau, max_ncut, min_patches, depth + 1, max_depth, log):
            out.append(side[sub])
    return out


def dino_split(bgr, clusters, dino, cfg, log=None):
    """큰 깊이 덩어리를 DINOv2 조각 특징의 정규화 컷으로 나눈다(11/03 시험).
    clusters: 칸 마스크 목록. 반환: 덩어리마다 나눈 칸 마스크 목록."""
    from scipy.ndimage import distance_transform_edt
    big = [i for i, cl in enumerate(clusters)
           if area(cell_box(cl)) >= cfg.get('dino_split_min_frac', 0.08) * W * H]
    result = [[cl] for cl in clusters]
    if not big or dino is None:
        return result
    tensors, regions = [], []
    for i in big:
        x1, y1, x2, y2 = cell_box(clusters[i])
        px, py = (x2 - x1) * 0.05, (y2 - y1) * 0.05
        x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        x2, y2 = min(W, int(x2 + px)), min(H, int(y2 + py))
        img = cv2.resize(bgr[y1:y2, x1:x2], (DINO_SIZE, DINO_SIZE), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
        tensors.append((img.transpose(2, 0, 1).astype(np.float32) / 255.0 - MEAN) / STD)
        regions.append((x1, y1, x2, y2))
    _, patch = dino(np.stack(tensors))
    grid = DINO_SIZE // PATCH
    for t, i in enumerate(big):
        cl = clusters[i]
        x1, y1, x2, y2 = regions[t]
        pix = cl.repeat(CELL, 0).repeat(CELL, 1)[y1:y2, x1:x2].astype(np.uint8)
        frac = cv2.resize(pix, (DINO_SIZE, DINO_SIZE), interpolation=cv2.INTER_NEAREST).reshape(grid, PATCH, grid, PATCH).mean((1, 3))
        fg = (frac >= cfg.get('dino_fg_frac', 0.3)).reshape(-1)
        if fg.sum() < 2 * cfg.get('dino_min_patches', 8):
            continue
        feat = patch[t][fg]
        feat = feat / np.linalg.norm(feat, axis=1, keepdims=True)
        groups = ncut_split(feat, cfg.get('dino_tau', 0.2), cfg.get('dino_max_ncut', 0.5), cfg.get('dino_min_patches', 8), log=log)
        if len(groups) < 2:
            continue
        lab = np.zeros(grid * grid, np.int32)
        fg_idx = np.nonzero(fg)[0]
        for g, members in enumerate(groups):
            lab[fg_idx[members]] = g + 1
        lab = lab.reshape(grid, grid)
        _, (iy, ix) = distance_transform_edt(lab == 0, return_indices=True)
        lab = lab[iy, ix]
        ys, xs = np.nonzero(cl)
        u = ((xs * CELL + CELL // 2 - x1) * DINO_SIZE / (x2 - x1) // PATCH).clip(0, grid - 1).astype(int)
        v = ((ys * CELL + CELL // 2 - y1) * DINO_SIZE / (y2 - y1) // PATCH).clip(0, grid - 1).astype(int)
        cell_lab = lab[v, u]
        parts = []
        for g in range(1, len(groups) + 1):
            m = np.zeros_like(cl)
            m[ys[cell_lab == g], xs[cell_lab == g]] = True
            if m.sum() >= cfg['obj_min_cells']:
                parts.append(m)
        if len(parts) >= 2:
            result[i] = parts
    return result


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def segment_depth_first(bgr, depth_mm, k, plane, people, walls, sam, cfg, dino=None, log=None):
    """A(11/03 시험): 깊이로 먼저 물체를 만든다(바닥 위 장애물 칸을 이웃·깊이 연속으로 묶기, 로봇 점 묶기 방식).

    1) YOLO 사람 박스와 가장 잘 맞는 SAM 모양(박스 IoU ≥ person_iou)의 칸을 먼저 뺀다(사람이 의자·책상과 한 덩어리가 되지 않게).
    2) 남은 장애물 칸을 depth_components로 묶고, obj_min_cells·min_area_m2 미만 덩어리는 버린다.
    3) sam_split이면 한 덩어리 안에서 덩어리의 15% 이상을 차지하는 SAM 모양이 둘 이상일 때 그 모양대로 나눈다
       (모양에 안 든 칸은 가장 가까운 부분에 붙임).
    amr 박스는 쓰지 않는다(물체를 만드는 곳을 하나로).
    """
    t0 = time.perf_counter()
    tensor, r, pad = letterbox(bgr)
    o0, o1 = sam(tensor)
    t1 = time.perf_counter()
    masks = sam_masks(o0, o1, pad[1])
    obst, nodepth, dist, xyz = obstacle_cells(depth_mm, k, plane, walls, None, cfg)
    person = np.zeros_like(obst)
    mask_boxes = [cell_box(mk) if mk.any() else None for mk in masks]
    for p in people:
        best, best_iou = None, cfg['person_iou']
        for mk, mb in zip(masks, mask_boxes):
            if mb is not None:
                v = box_iou(mb, p)
                if v >= best_iou:
                    best, best_iou = mk, v
        if best is not None:
            person |= best
    labels, n = depth_components(obst & ~person, dist, dict(cfg, split_eps_m=cfg.get('split_eps_m') or 0.10))
    objects = []
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    ids = [c for c in range(1, n + 1) if sizes[c] >= cfg['obj_min_cells']]
    clusters = [labels == c for c in ids]
    split_parts = dino_split(bgr, clusters, dino, cfg, log) if cfg.get('dino_split') else [[cl] for cl in clusters]
    if cfg.get('sam_split') and len(masks):
        # 조각×덩어리 겹친 칸 수를 한 번에(덩어리마다 화면 전체 비교 대신)
        overlap = np.stack([np.bincount(labels[mk], minlength=n + 1) for mk in masks])
    for c, cl, parts in zip(ids, clusters, split_parts):
        if cfg.get('sam_split') and len(masks):
            need = max(cfg['obj_min_cells'], 0.15 * sizes[c])
            ys, xs = np.nonzero(cl)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            win = cl[y0:y1, x0:x1]
            claimed = np.zeros_like(win)
            cand = []
            # 겹침 큰 순(같으면 원래 순서). 겹침이 기준 미만이면 이후 조각도 기준을 넘을 수 없다.
            for m in np.argsort(-overlap[:, c], kind='stable'):
                if overlap[m, c] < need:
                    break
                part = masks[m][y0:y1, x0:x1] & win & ~claimed
                if part.sum() >= need:
                    full = np.zeros_like(cl)
                    full[y0:y1, x0:x1] = part
                    cand.append(full)
                    claimed |= part
            if len(cand) >= 2 and cfg.get('sam_split') == 'footprint':
                cand = group_by_footprint(cand, xyz, cfg)
            if len(cand) >= 2:
                from scipy.ndimage import distance_transform_edt
                seed = np.zeros(win.shape, np.int32)
                for i, part in enumerate(cand):
                    seed[part[y0:y1, x0:x1]] = i + 1
                _, (iy, ix) = distance_transform_edt(seed == 0, return_indices=True)
                nearest = np.zeros(cl.shape, np.int32)
                nearest[y0:y1, x0:x1] = seed[iy, ix]
                parts = [cl & (nearest == i + 1) for i in range(len(cand))]
        for part in parts:
            if cfg.get('min_area_m2', 0) > 0 and obstacle_area_m2(part, dist, k) < cfg['min_area_m2']:
                continue
            objects.append(dict(source='depth', cells=part, obst=part, box=cell_box(part)))
    if cfg.get('contain_ioa', 0) > 0:
        kept = []
        for ob in sorted(objects, key=lambda o: -area(o['box'])):
            b = ob['box']
            if area(b) and any(area([max(b[0], q['box'][0]), max(b[1], q['box'][1]), min(b[2], q['box'][2]), min(b[3], q['box'][3])])
                               / area(b) >= cfg['contain_ioa'] for q in kept):
                continue
            kept.append(ob)
        objects = kept
    for i, ob in enumerate(objects):
        ob['id'] = f'd{i}'
        ob['position'], ob['distance_m'] = nearest_point(ob['obst'], dist, xyz)
    t2 = time.perf_counter()
    return objects, dict(sam_ms=(t1 - t0) * 1e3, segment_ms=(t2 - t1) * 1e3, sam_masks=int(len(masks)))


def segment(bgr, depth_mm, k, plane, amr, people, walls, sam, cfg=DEFAULTS, dino=None, log=None):
    """한 프레임 → 물체 목록, 시간.

    amr: [{'id','box'(xyxy 처리 좌표),'position'(xyz 또는 None)}] 깊이 장애물·등록 박스, people: [xyxy] YOLO 사람 박스.
    물체: {'source': 'sam'|'amr', 'id', 'cells', 'obst', 'box', 'distance_m', 'position'}.
    cfg['mode'] == 'depth'이면 segment_depth_first(A, 시험 중).
    """
    if cfg.get('mode') == 'depth':
        return segment_depth_first(bgr, depth_mm, k, plane, people, walls, sam, cfg, dino, log)
    t0 = time.perf_counter()
    tensor, r, pad = letterbox(bgr)
    o0, o1 = sam(tensor)
    t1 = time.perf_counter()
    masks = sam_masks(o0, o1, pad[1])
    keep = np.zeros((H, W), bool) if cfg['wall_keep_in_amr_boxes'] else None
    if keep is not None:
        for a in amr:
            x1, y1, x2, y2 = (int(round(v)) for v in a['box'])
            keep[max(0, y1):y2, max(0, x1):x2] = True
    obst, nodepth, dist, xyz = obstacle_cells(depth_mm, k, plane, walls, keep, cfg)
    valid = ~nodepth
    claimed = np.zeros_like(obst)
    objects = []
    # 이미 차지된 칸이 없어도 기준에 못 미치는 조각은 나중에도 못 미치므로 미리 거른다(결과 같음, 반복 수 감소).
    n_obst = (masks & obst).sum((1, 2))
    n_valid = (masks & valid).sum((1, 2))
    order = np.argsort(-masks.sum((1, 2)), kind='stable')
    candidates = [i for i in order if n_obst[i] >= cfg['obj_min_cells'] and n_obst[i] >= cfg['obj_min_frac'] * n_valid[i]]
    for mk in (masks[i] for i in candidates):
        o = mk & obst & ~claimed
        if o.sum() < cfg['obj_min_cells'] or o.sum() < cfg['obj_min_frac'] * (mk & valid).sum():
            continue
        cells = mk & (obst | nodepth) & ~claimed
        claimed |= cells
        parts = split_by_depth(cells, o, dist, cfg) if cfg.get('split_eps_m', 0) > 0 else [(cells, o)]
        for part_cells, part_o in parts:
            objects.append(dict(source='sam', cells=part_cells, obst=part_o))
    kept, person_cells = [], np.zeros_like(obst)
    for ob in objects:
        ob['box'] = cell_box(ob['cells'])
        if any(box_iou(ob['box'], p) >= cfg['person_iou'] for p in people):
            person_cells |= ob['cells']
            continue
        kept.append(ob)
    for i, ob in enumerate(kept):
        ob['id'] = f's{i}'
    # SAM이 못 덮은 amr 박스 부분(남은 칸이 박스 장애물 칸의 leftover_min_frac 이상일 때만)
    taken = np.any([ob['cells'] for ob in kept], 0) if kept else np.zeros_like(obst)
    taken = taken | person_cells
    for a in amr:
        cells = obst & cell_region(a['box'])
        if cells.sum() < cfg['obj_min_cells']:
            kept.append(dict(source='amr', id=a['id'], cells=cells, obst=cells, box=[int(round(v)) for v in a['box']],
                             fixed_position=a.get('position')))
            continue
        rest = cells & ~taken
        if rest.sum() >= cfg['obj_min_cells'] and rest.sum() >= cfg['leftover_min_frac'] * cells.sum():
            kept.append(dict(source='amr', id=a['id'], cells=rest, obst=rest, box=cell_box(rest)))
    if cfg.get('merge_eps_m', 0) > 0:
        kept = merge_touching(kept, dist, cfg)
    if cfg.get('min_area_m2', 0) > 0:
        kept = [ob for ob in kept if 'fixed_position' in ob or obstacle_area_m2(ob['obst'], dist, k) >= cfg['min_area_m2']]
    for ob in kept:
        if 'fixed_position' in ob:
            pos = ob.pop('fixed_position')
            ob['position'], ob['distance_m'] = pos, (pos[2] if pos else float('nan'))
        else:
            ob['position'], ob['distance_m'] = nearest_point(ob['obst'], dist, xyz)
    t2 = time.perf_counter()
    return kept, dict(sam_ms=(t1 - t0) * 1e3, segment_ms=(t2 - t1) * 1e3, sam_masks=int(len(masks)))


# ---------- 등록 비교 ----------
def padded(box, w, h, padding):
    x1, y1, x2, y2 = (float(v) for v in box)
    px, py = (x2 - x1) * padding, (y2 - y1) * padding
    return (max(0, int(np.floor(x1 - px))), max(0, int(np.floor(y1 - py))),
            min(w, int(np.ceil(x2 + px))), min(h, int(np.ceil(y2 + py))))


def dino_input(bgr, region, pixel_mask=None):
    """amr embedding 전처리(짧은 변 224 cubic + 가운데 자르기, ImageNet 정규화)와 같은 기하의 16×16 전경 칸 표시."""
    x1, y1, x2, y2 = region
    crop = bgr[y1:y2, x1:x2]
    h, w = crop.shape[:2]
    s = DINO_SIZE / min(h, w)
    size = (max(DINO_SIZE, round(w * s)), max(DINO_SIZE, round(h * s)))
    resized = cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC)
    top, left = (size[1] - DINO_SIZE) // 2, (size[0] - DINO_SIZE) // 2
    image = resized[top:top + DINO_SIZE, left:left + DINO_SIZE][:, :, ::-1]
    tensor = (image.transpose(2, 0, 1).astype(np.float32) / 255.0 - MEAN) / STD
    fg = None
    if pixel_mask is not None:
        m = cv2.resize(pixel_mask[y1:y2, x1:x2].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)[top:top + DINO_SIZE, left:left + DINO_SIZE]
        frac = m.reshape(16, PATCH, 16, PATCH).mean((1, 3)).reshape(-1)
        fg = frac >= 0.5 if (frac >= 0.5).any() else None
    return tensor, fg


def embed(dino, inputs):
    """C: 모양 안 patch 평균(모양 없으면 전체 patch 평균), L2 정규화."""
    _, patch = dino(np.stack([t for t, _ in inputs]))
    v = np.stack([patch[i][fg].mean(0) if fg is not None else patch[i].mean(0) for i, (_, fg) in enumerate(inputs)])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def best_photo_mask(bgr, box, sam):
    """등록 사진에서 지정 박스와 겹침이 가장 큰 SAM 모양(IoU 0.25 미만이면 없음), 화소 마스크."""
    tensor, r, pad = letterbox(bgr)
    o0, o1 = sam(tensor)
    p = o0[0].T
    p = p[p[:, 4] >= SAM_CONF]
    if not len(p):
        return None
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    keep = nms(boxes, p[:, 4], SAM_IOU)
    logits = (p[keep, 5:] @ o1[0].reshape(32, -1)).reshape(-1, 160, 160)
    gx1, gy1, gx2, gy2 = ((box[0] * r + pad[0]) / 4, (box[1] * r + pad[1]) / 4, (box[2] * r + pad[0]) / 4, (box[3] * r + pad[1]) / 4)
    rect = np.zeros((160, 160), bool)
    rect[max(0, int(round(gy1))):max(0, int(round(gy2))), max(0, int(round(gx1))):max(0, int(round(gx2)))] = True
    best, best_iou = None, 0.25
    for (bx1, by1, bx2, by2), lg in zip(boxes[keep] / 4, logits):
        m = lg > 0
        inside = np.zeros((160, 160), bool)
        inside[max(0, int(np.ceil(by1))):max(0, int(np.ceil(by2))), max(0, int(np.ceil(bx1))):max(0, int(np.ceil(bx2)))] = True
        m &= inside
        inter = (m & rect).sum()
        iou = inter / (m.sum() + rect.sum() - inter + 1e-9)
        if iou >= best_iou:
            best, best_iou = m, iou
    if best is None:
        return None
    hh, ww = bgr.shape[:2]
    gy = np.clip(((np.arange(hh) * r + pad[1]) / 4).astype(int), 0, 159)
    gx = np.clip(((np.arange(ww) * r + pad[0]) / 4).astype(int), 0, 159)
    return best[np.ix_(gy, gx)]


class Gallery:
    """등록 사진 목록 [{'name','box'(xyxy), 'image'(경로) 또는 'bgr'(배열)}] → 물체별 특징 행렬."""
    def __init__(self, photos, sam, dino, padding=0.1):
        self.names = sorted({p['name'] for p in photos})
        vecs, self.rows = [], []
        for p in photos:
            bgr = p['bgr'] if p.get('bgr') is not None else cv2.imread(str(p['image']), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f'등록 사진을 읽지 못했습니다: {p.get("image")}')
            mask = best_photo_mask(bgr, p['box'], sam)
            vecs.append(embed(dino, [dino_input(bgr, padded(p['box'], bgr.shape[1], bgr.shape[0], padding), mask)])[0])
            self.rows.append(self.names.index(p['name']))
        self.vectors = np.stack(vecs) if vecs else np.zeros((0, 384), np.float32)

    def search(self, v):
        """(N, D) → (N, 물체 수) 물체별 최대 코사인."""
        sim = v @ self.vectors.T
        best = np.full((len(v), len(self.names)), -np.inf, np.float32)
        for j, o in enumerate(self.rows):
            best[:, o] = np.maximum(best[:, o], sim[:, j])
        return best


def photos_from_package(package):
    """ipc_vlm registry_package(JSON) → Gallery 입력 목록과 물체 정보."""
    import base64
    photos, objects = [], []
    for o in package['objects']:
        for im in o['images']:
            bgr = cv2.imdecode(np.frombuffer(base64.b64decode(im['jpeg_b64']), np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"갤러리 사진 해석 실패: {o['name']}/{im['file']}")
            photos.append(dict(name=o['name'], box=im['box'], bgr=bgr))
        objects.append(dict(name=o['name'], category=o.get('category'), description=o.get('description'), images=len(o['images'])))
    return photos, objects


def recognize(bgr, objects, dino, gallery, cfg=DEFAULTS):
    """가까운 물체 max_compare개를 등록 사진과 비교해 'name','score'를 붙인다(기준값 미만이면 name None)."""
    t0 = time.perf_counter()
    near = sorted([o for o in objects if o['distance_m'] == o['distance_m']], key=lambda o: o['distance_m'])[:cfg['max_compare']]
    if near and gallery is not None and len(gallery.names):
        inputs = []
        for o in near:
            pixel = o['cells'].repeat(CELL, 0).repeat(CELL, 1) if o['source'] in ('sam', 'depth') else None
            inputs.append(dino_input(bgr, padded(o['box'], W, H, cfg['padding']), pixel))
        scores = gallery.search(embed(dino, inputs))
        for o, s in zip(near, scores):
            j = int(s.argmax())
            o['score'] = float(s[j])
            o['name'] = gallery.names[j] if s[j] >= cfg['threshold'] and not gallery.names[j].startswith(NEGATIVE_PREFIX) else None
            o['scores'] = {n: float(v) for n, v in zip(gallery.names, s)}  # 여러 프레임 이름 정하기·점수 기록용
    return dict(registry_ms=(time.perf_counter() - t0) * 1e3, compared=len(near))
