"""깊이 덩어리를 위치 힌트로 넣는 SAM(EfficientViT-SAM L0)으로 장애물 물체를 나눈다(기록 재생, 오프라인).

규칙(결과를 보기 전에 고정):
  장애물 칸: sam_depth_objects.obstacle_cells와 같음(4×4 화소 칸, 바닥 위 0.05~1.0m, 0.3~5m), amr 벽 제거,
            YOLO 사람 박스 안 칸은 처음부터 뺌.
  amr 깊이 박스마다 최대 3회(회차마다 모든 박스의 힌트를 한 번에 디코더에 넣음):
    1) 박스 안에서 아직 물체가 아닌 장애물 칸의 가장 큰 8-연결 덩어리(10칸 미만이면 그 박스는 끝)
    2) 힌트 = 덩어리 박스(점 2개, 라벨 2·3) + 덩어리 무게중심에 가장 가까운 덩어리 칸 중심(라벨 1)
    3) SAM 모양이 덩어리의 절반 이상을 덮고 모양 안 장애물 칸이 10개 이상이면 SAM 물체
       = 모양 ∩ (장애물 칸 ∪ 깊이 없는 칸) 중 아직 다른 물체가 아닌 칸. 아니면 덩어리 그대로 'depth' 물체
  3회 뒤 박스에 남은 장애물 칸이 10칸 이상이면 그 칸을 감싸는 박스 하나('amr' 물체)
--mode points (SAMPro3D 방식을 한 프레임에): 장애물 칸 3D 위치에서 가장 가까운 칸부터 최원점 샘플링으로 점 16개 →
  점 1개(라벨 1) + 빈 점(라벨 -1) 힌트를 한 번에 디코딩 → (SAM 품질 점수 거르기는 끔, 아래 IOU_MIN 설명) →
  모양 안 깊이 있는 칸의 절반 이상이 장애물이고 장애물 칸 10개 이상인 모양만 → IoU 0.5 이상이거나 작은 쪽의 80% 이상이
  큰 쪽에 들어가면 합침 → 큰 것부터 칸 차지 → 어느 모양에도 안 든 장애물은 amr 박스별 남은 부분(v4와 같음).
SAM 전처리·후처리는 공식 run_efficientvit_sam_onnx.py와 같다(RGB, 긴 변 512, SAM 평균·표준편차, 아래·오른쪽 0 채움,
좌표는 긴 변 1024 기준, 출력 256×256 저해상도 마스크). 리사이즈는 OpenCV bilinear(공식은 torchvision)라 조금 다를 수 있다.

실행(WSL OpenVINO): python3 prompt_sam_objects.py --session <기록> --models <ONNX 폴더> --out <폴더> [--sheet-frames ...]
실행(Jetson TensorRT): python3 prompt_sam_objects.py --backend trt --models <엔진 폴더> ...
"""
import argparse
import ctypes
import json
from pathlib import Path
import statistics as st
import time

import cv2
import numpy as np

import sam_depth_objects as s
from floor_from_scene import optical_plane

ENC_SIZE, PROMPT_SIZE, LOW_RES = 512, 1024, 256
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
ROUNDS, MIN_CELLS, MIN_HIT = 3, 10, 0.5


class TrtModel:
    """여러 이름 입력·가변 형상 TensorRT 엔진."""
    def __init__(self, path, max_shapes):
        import tensorrt as trt
        self.trt = trt
        self.cudart = ctypes.CDLL('/usr/local/cuda/lib64/libcudart.so')
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(Path(path).read_bytes())
        self.context = self.engine.create_execution_context()
        self.stream = ctypes.c_void_p()
        self.check(self.cudart.cudaStreamCreate(ctypes.byref(self.stream)))
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        for name, shape in max_shapes.items():
            self.context.set_input_shape(name, shape)
        self.buffers = {}
        for name in names:
            pointer = ctypes.c_void_p()
            self.check(self.cudart.cudaMalloc(ctypes.byref(pointer), ctypes.c_size_t(int(np.prod(self.context.get_tensor_shape(name))) * 4)))
            self.buffers[name] = pointer
            self.context.set_tensor_address(name, pointer.value)

    def check(self, code):
        if code != 0:
            raise RuntimeError(f'CUDA error {code}')

    def __call__(self, feeds):
        for name, array in feeds.items():
            array = np.ascontiguousarray(array, np.float32)
            feeds[name] = array
            if name in self.inputs and tuple(self.engine.get_tensor_shape(name)).count(-1):
                self.context.set_input_shape(name, array.shape)
            self.check(self.cudart.cudaMemcpyAsync(self.buffers[name], array.ctypes.data_as(ctypes.c_void_p),
                                                   ctypes.c_size_t(array.nbytes), 1, self.stream))
        if not self.context.execute_async_v3(self.stream.value):
            raise RuntimeError('TensorRT 실행 실패')
        out = []
        for name in self.outputs:
            a = np.empty(tuple(self.context.get_tensor_shape(name)), np.float32)
            self.check(self.cudart.cudaMemcpyAsync(a.ctypes.data_as(ctypes.c_void_p), self.buffers[name],
                                                   ctypes.c_size_t(a.nbytes), 2, self.stream))
            out.append(a)
        self.check(self.cudart.cudaStreamSynchronize(self.stream))
        return out


class OvModel:
    def __init__(self, path):
        import openvino as ov
        self.compiled = ov.Core().compile_model(str(path), 'CPU', {'PERFORMANCE_HINT': 'LATENCY'})
        self.request = self.compiled.create_infer_request()

    def __call__(self, feeds):
        result = self.request.infer({k: np.ascontiguousarray(v, np.float32) for k, v in feeds.items()})
        return [np.asarray(result[o], np.float32) for o in self.compiled.outputs]


def encoder_input(bgr):
    h, w = bgr.shape[:2]
    scale = ENC_SIZE / max(h, w)
    nh, nw = int(h * scale + 0.5), int(w * scale + 0.5)
    rgb = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32)
    x = np.zeros((ENC_SIZE, ENC_SIZE, 3), np.float32)
    x[:nh, :nw] = (rgb - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


def masks_to_cells(low_res, h, w):
    """(B,1,256,256) 로짓 → (B,120,160) 칸 마스크. 긴 변 1024 좌표에서 영상 부분만 잘라 칸 격자로 줄인다."""
    scale = PROMPT_SIZE / max(h, w)
    rows, cols = round(h * scale * LOW_RES / PROMPT_SIZE), round(w * scale * LOW_RES / PROMPT_SIZE)
    return np.stack([cv2.resize(m[0, :rows, :cols], (w // s.CELL, h // s.CELL), interpolation=cv2.INTER_LINEAR) > 0
                     for m in low_res])


def largest_component(cells):
    n, labels, stats, cents = cv2.connectedComponentsWithStats(cells.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = labels == k
    ys, xs = np.nonzero(comp)
    i = int(np.argmin((xs - cents[k][0]) ** 2 + (ys - cents[k][1]) ** 2))
    return comp, (xs[i], ys[i])


# 품질 점수 거르기: 처음 0.88(SAM 자동 모드 기본값)로 정했으나 이 모델의 점 1개 힌트 점수는 0.6~0.8이라 모두 탈락했다.
# 기록에 맞춰 값을 고르지 않고 거르기를 끈다(0). 바닥·벽 모양은 아래 깊이 기준(장애물 절반 이상)으로 거른다.
N_POINTS, IOU_MIN, MERGE_IOU, MERGE_CONTAIN = 16, 0.0, 0.5, 0.8


def prepare(bgr, depth_mm, scene, encoder):
    """공통: 인코딩, 장애물 칸(벽·사람 제외)."""
    emb = encoder({'input_image': encoder_input(bgr)})[0]
    obst, nodepth, dist, _ = s.obstacle_cells(depth_mm, scene['camera_k'], optical_plane(scene))
    obst = s.remove_walls(obst, dist, scene)
    for d in scene['detections']:
        if d['class_id'] == 'person':
            x1, y1, x2, y2 = d['box_xyxy']
            obst[int(y1) // s.CELL:int(np.ceil(y2 / s.CELL)), int(x1) // s.CELL:int(np.ceil(x2 / s.CELL))] = False
    return emb, obst, nodepth, dist


def sample_points(obst, dist, K):
    """장애물 칸 3D 위치에서 최원점 샘플링(가장 가까운 칸부터). 반환: 칸 (x, y) 목록."""
    ys, xs = np.nonzero(obst)
    if not len(xs):
        return []
    z = dist[ys, xs]
    u, v = (xs + 0.5) * s.CELL, (ys + 0.5) * s.CELL
    p = np.stack([(u - K[2]) * z / K[0], (v - K[5]) * z / K[4], z], 1)
    chosen = [int(np.argmin(z))]
    d2 = ((p - p[chosen[0]]) ** 2).sum(1)
    while len(chosen) < min(N_POINTS, len(xs)):
        i = int(np.argmax(d2))
        if d2[i] <= 0:
            break
        chosen.append(i)
        d2 = np.minimum(d2, ((p - p[i]) ** 2).sum(1))
    return [(xs[i], ys[i]) for i in chosen]


def merge_masks(masks):
    """IoU 또는 포함 비율로 겹치는 모양을 하나로(합집합)."""
    parent = list(range(len(masks)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    area = [m.sum() for m in masks]
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            inter = (masks[i] & masks[j]).sum()
            if inter and (inter / (area[i] + area[j] - inter) >= MERGE_IOU or inter / min(area[i], area[j]) >= MERGE_CONTAIN):
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(masks)):
        groups.setdefault(find(i), []).append(i)
    return [np.any([masks[i] for i in g], 0) for g in groups.values()]


def extract_points(bgr, depth_mm, scene, encoder, decoder):
    h, w = bgr.shape[:2]
    t0 = time.perf_counter()
    emb, obst, nodepth, dist = prepare(bgr, depth_mm, scene, encoder)
    t1 = time.perf_counter()
    points = sample_points(obst, dist, scene['camera_k'])
    k = PROMPT_SIZE / max(h, w)
    decode_ms, kept = 0.0, []
    if points:
        coords = np.array([[[(px + 0.5) * s.CELL * k, (py + 0.5) * s.CELL * k], [0, 0]] for px, py in points], np.float32)
        labels = np.array([[1, -1]] * len(points), np.float32)
        td = time.perf_counter()
        low, iou = decoder({'image_embeddings': emb, 'point_coords': coords, 'point_labels': labels})
        decode_ms = (time.perf_counter() - td) * 1e3
        valid = ~nodepth
        for mk, q in zip(masks_to_cells(low, h, w), iou[:, 0]):
            o = (mk & obst).sum()
            if q >= IOU_MIN and o >= MIN_CELLS and o >= 0.5 * (mk & valid).sum():
                kept.append(mk)
    t2 = time.perf_counter()
    merged = merge_masks(kept)
    claimed = np.zeros_like(obst)
    objects = []
    for mk in sorted(merged, key=lambda a: -a.sum()):
        own = mk & (obst | nodepth) & ~claimed
        if (own & obst).sum() >= MIN_CELLS:
            claimed |= own
            objects.append(dict(source='sam', cells=own, obst=own & obst, amr_id=None, box=s.cell_box(own)))
    extra, _ = s.amr_leftover(scene, obst, dist, objects)
    objects += [dict(e, amr_id=e['id']) for e in extra]
    for ob in objects:
        if ob['source'] == 'sam' or ob['cells'].sum() >= MIN_CELLS:
            ob['box'] = s.cell_box(ob['cells'])
        ob['distance_m'] = float(np.nanpercentile(dist[ob['obst']], 5)) if ob['obst'].any() else ob.get('distance_m', float('nan'))
    t3 = time.perf_counter()
    timing = dict(encode_depth_ms=(t1 - t0) * 1e3, decoder_ms=decode_ms, filter_ms=(t2 - t1) * 1e3 - decode_ms,
                  merge_leftover_ms=(t3 - t2) * 1e3, total_ms=(t3 - t0) * 1e3, prompts=len(points),
                  masks_kept=len(kept), masks_merged=len(merged))
    return objects, obst, timing


def extract(bgr, depth_mm, scene, encoder, decoder):
    h, w = bgr.shape[:2]
    t0 = time.perf_counter()
    x = encoder_input(bgr)
    t1 = time.perf_counter()
    emb = encoder({'input_image': x})[0]
    t2 = time.perf_counter()
    obst, nodepth, dist, _ = s.obstacle_cells(depth_mm, scene['camera_k'], optical_plane(scene))
    obst = s.remove_walls(obst, dist, scene)
    for d in scene['detections']:
        if d['class_id'] == 'person':
            x1, y1, x2, y2 = d['box_xyxy']
            obst[int(y1) // s.CELL:int(np.ceil(y2 / s.CELL)), int(x1) // s.CELL:int(np.ceil(x2 / s.CELL))] = False
    regions = []
    for d in s.amr_boxes(scene):
        x1, y1, x2, y2 = d['box_xyxy']
        region = np.zeros_like(obst)
        region[int(y1) // s.CELL:int(np.ceil(y2 / s.CELL)), int(x1) // s.CELL:int(np.ceil(x2 / s.CELL))] = True
        regions.append((d, region))
    claimed = np.zeros_like(obst)
    objects, prompts_used, decode_ms = [], 0, 0.0
    t3 = time.perf_counter()
    for _ in range(ROUNDS):
        comps = []
        for d, region in regions:
            found = largest_component(obst & region & ~claimed)
            if found and found[0].sum() >= MIN_CELLS:
                comps.append((d, *found))
        if not comps:
            break
        k = PROMPT_SIZE / max(h, w)
        coords, labels = [], []
        for d, comp, (px, py) in comps:
            ys, xs = np.nonzero(comp)
            box = [xs.min() * s.CELL, ys.min() * s.CELL, (xs.max() + 1) * s.CELL, (ys.max() + 1) * s.CELL]
            coords.append([[box[0] * k, box[1] * k], [box[2] * k, box[3] * k], [(px + 0.5) * s.CELL * k, (py + 0.5) * s.CELL * k]])
            labels.append([2, 3, 1])
        td = time.perf_counter()
        low, _ = decoder({'image_embeddings': emb, 'point_coords': np.array(coords, np.float32), 'point_labels': np.array(labels, np.float32)})
        decode_ms += (time.perf_counter() - td) * 1e3
        prompts_used += len(comps)
        cells_all = masks_to_cells(low, h, w)
        for (d, comp, _), mk in zip(comps, cells_all):
            if comp.sum() and (mk & comp).sum() >= MIN_HIT * comp.sum():
                own = mk & (obst | nodepth) & ~claimed
                if (own & obst).sum() >= MIN_CELLS:
                    claimed |= own
                    objects.append(dict(source='sam', cells=own, obst=own & obst, amr_id=d['id']))
                    continue
            claimed |= comp
            objects.append(dict(source='depth', cells=comp, obst=comp, amr_id=d['id']))
    for d, region in regions:
        rest = obst & region & ~claimed
        if rest.sum() >= MIN_CELLS:
            claimed |= rest
            objects.append(dict(source='amr', cells=rest, obst=rest, amr_id=d['id'], id=d['id']))
    for ob in objects:
        ob['box'] = s.cell_box(ob['cells'])
        ob['distance_m'] = float(np.nanpercentile(dist[ob['obst']], 5)) if ob['obst'].any() else float('nan')
    t4 = time.perf_counter()
    timing = dict(enc_pre_ms=(t1 - t0) * 1e3, encoder_ms=(t2 - t1) * 1e3, depth_ms=(t3 - t2) * 1e3,
                  decoder_ms=decode_ms, rounds_cpu_ms=(t4 - t3) * 1e3 - decode_ms, total_ms=(t4 - t0) * 1e3,
                  prompts=prompts_used)
    return objects, obst, timing


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, required=True)
    ap.add_argument('--models', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--backend', choices=('openvino', 'trt'), default='openvino')
    ap.add_argument('--sheet-frames', type=int, nargs='*', default=[])
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--mode', choices=('components', 'points'), default='components')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.backend == 'trt':
        encoder = TrtModel(args.models / 'l0_encoder_fp16.plan', {'input_image': (1, 3, 512, 512)})
        decoder = TrtModel(args.models / 'l0_decoder_fp16.plan', {'point_coords': (16, 4, 2), 'point_labels': (16, 4)})
    else:
        encoder, decoder = OvModel(args.models / 'l0_encoder.onnx'), OvModel(args.models / 'l0_decoder.onnx')
    scenes = sorted(args.session.glob('*_scene.json'))
    frames, timings, sheets = [], [], {}
    for k, path in enumerate(scenes):
        scene = json.loads(path.read_text())
        base = str(path).replace('_scene.json', '')
        bgr = cv2.imread(base + '_rgb.png', cv2.IMREAD_COLOR)
        depth = cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED)
        if bgr is None or depth is None or scene.get('floor') is None:
            continue
        objects, obst, timing = (extract_points if args.mode == 'points' else extract)(bgr, depth, scene, encoder, decoder)
        if k >= args.warmup:
            timings.append(timing)
        # amr 박스마다 그 박스 장애물 칸의 10% 이상을 가진 SAM 물체 수(섞인 박스가 몇 개로 나뉘었나)
        per_box = {}
        for d in s.amr_boxes(scene):
            x1, y1, x2, y2 = d['box_xyxy']
            region = np.zeros_like(obst)
            region[int(y1) // s.CELL:int(np.ceil(y2 / s.CELL)), int(x1) // s.CELL:int(np.ceil(x2 / s.CELL))] = True
            cells = obst & region
            if cells.sum() >= MIN_CELLS:
                per_box[d['id']] = sum(1 for o in objects if o['source'] == 'sam' and (o['obst'] & cells).sum() >= 0.1 * cells.sum())
        frames.append(dict(frame=k, amr_boxes=len(s.amr_boxes(scene)), objects=[dict(source=o['source'], box=o['box'], distance_m=o['distance_m'], amr_id=o['amr_id']) for o in objects],
                           sam_per_box=per_box))
        if k in args.sheet_frames:
            sheets[k] = s.draw(bgr, depth, scene, objects, obst, k)
    count = lambda src: st.mean(sum(o['source'] == src for o in f['objects']) for f in frames)
    per_box = [n for f in frames for n in f['sam_per_box'].values()]
    report = dict(schema_version=1, backend=args.backend, mode=args.mode, session=args.session.name, frames=len(frames),
                  rules=dict(rounds=ROUNDS, min_cells=MIN_CELLS, min_hit=MIN_HIT, cell_px=s.CELL, n_points=N_POINTS,
                             iou_min=IOU_MIN, merge_iou=MERGE_IOU, merge_contain=MERGE_CONTAIN),
                  per_frame=dict(amr_boxes=st.mean(f['amr_boxes'] for f in frames), sam=count('sam'), depth=count('depth'), amr=count('amr')),
                  amr_boxes_with_sam={str(n): sum(1 for v in per_box if min(v, 3) == n) for n in range(4)},
                  timing={key: s.summary([t[key] for t in timings]) for key in timings[0]})
    (args.out / 'objects.json').write_text(json.dumps(report, ensure_ascii=False, indent=1))
    (args.out / 'frames.json').write_text(json.dumps(frames, ensure_ascii=False))
    pages = [sheets[k] for k in args.sheet_frames if k in sheets]
    for i in range(0, len(pages), 4):
        cv2.imwrite(str(args.out / f'compare_{i // 4}.jpg'), np.vstack(pages[i:i + 4]), [cv2.IMWRITE_JPEG_QUALITY, 82])
    print(json.dumps({k: v for k, v in report.items() if k != 'rules'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
