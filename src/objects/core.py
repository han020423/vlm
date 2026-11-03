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
DEFAULTS = dict(min_range_m=0.3, max_range_m=5.0, min_height_m=0.05, max_height_m=1.0, obj_min_cells=10, obj_min_frac=0.5,
                leftover_min_frac=0.3, person_iou=0.5, padding=0.1, max_compare=4, threshold=0.61,
                wall_keep_in_amr_boxes=True)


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


# ---------- v5 물체 나누기 ----------
def segment(bgr, depth_mm, k, plane, amr, people, walls, sam, cfg=DEFAULTS):
    """한 프레임 → 물체 목록, 시간.

    amr: [{'id','box'(xyxy 처리 좌표),'position'(xyz 또는 None)}] 깊이 장애물·등록 박스, people: [xyxy] YOLO 사람 박스.
    물체: {'source': 'sam'|'amr', 'id', 'cells', 'obst', 'box', 'distance_m', 'position'}.
    """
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
        objects.append(dict(source='sam', cells=cells, obst=o))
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
            pixel = o['cells'].repeat(CELL, 0).repeat(CELL, 1) if o['source'] == 'sam' else None
            inputs.append(dino_input(bgr, padded(o['box'], W, H, cfg['padding']), pixel))
        scores = gallery.search(embed(dino, inputs))
        for o, s in zip(near, scores):
            j = int(s.argmax())
            o['score'] = float(s[j])
            o['name'] = gallery.names[j] if s[j] >= cfg['threshold'] else None
    return dict(registry_ms=(time.perf_counter() - t0) * 1e3, compared=len(near))
