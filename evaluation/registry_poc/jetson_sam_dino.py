"""FastSAM-s + DINOv2-S로 등록 물체 비교를 기록 영상에 돌려 시간과 결과를 남긴다.

실행 방식: Jetson TensorRT FP16(--backend trt) 또는 PC OpenVINO(--backend openvino, ONNX 직접 읽음).

한 프레임 처리(파일 읽기 제외, 실제 프로그램에서는 ROS로 받는 부분):
  1) 깊이 장애물 박스: amr scene.json의 박스를 make_review.py와 같은 규칙으로 고름(가까운 순 4개, 짧은 변 24px 이상)
  2) FastSAM: 전체 영상 640 letterbox → 마스크들 → 박스마다 겹침(IoU)이 가장 큰 마스크
  3) DINOv2: 박스 crop(10% 여백, amr와 같은 전처리)을 묶어서 한 번에 → CLS / 마스크 안 patch 평균
  4) 갤러리 검색: 물체별 최대 코사인(amr registry와 같은 규칙)
갤러리(핸드폰 사진)도 같은 방식으로 CLS·patch 평균 두 벡터를 만든다.

실행(Jetson 기본 python3: tensorrt·cv2·numpy, 새 설치 없음):
  python3 jetson_sam_dino.py --models <엔진 폴더> --session <amr 기록 폴더> --crops crops.json --labels labels.json \
      --photos photo_boxes.json --photo-dir <사진 폴더> --out <결과 폴더>
"""
import argparse
import csv
import ctypes
import json
from pathlib import Path
import statistics as st
import time

import cv2
import numpy as np

PADDING, MAX_CROPS, MIN_BOX = 0.1, 4, 24
SAM_SIZE, SAM_CONF, SAM_IOU, SAM_MAX = 640, 0.4, 0.9, 100
MASK_MIN_IOU = 0.25
DINO_SIZE, PATCH = 224, 14
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)

cudart = None


def check(code):
    if code != 0:
        raise RuntimeError(f'CUDA error {code}')


class Engine:
    """TensorRT 엔진 하나. 입력 'image', 출력 버퍼는 최대 크기로 한 번 잡는다."""
    def __init__(self, path, max_batch=1):
        global cudart, trt
        import tensorrt as trt
        cudart = cudart or ctypes.CDLL('/usr/local/cuda/lib64/libcudart.so')
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(Path(path).read_bytes())
        self.context = self.engine.create_execution_context()
        self.stream = ctypes.c_void_p()
        check(cudart.cudaStreamCreate(ctypes.byref(self.stream)))
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.outputs = [n for n in self.names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.buffers = {}
        shape = list(self.engine.get_tensor_shape('image'))
        shape[0] = max_batch
        self.context.set_input_shape('image', shape)
        for name in self.names:
            size = int(np.prod(self.context.get_tensor_shape(name))) * 4
            pointer = ctypes.c_void_p()
            check(cudart.cudaMalloc(ctypes.byref(pointer), ctypes.c_size_t(size)))
            self.buffers[name] = pointer
            self.context.set_tensor_address(name, pointer.value)

    def __call__(self, tensor):
        tensor = np.ascontiguousarray(tensor, np.float32)
        self.context.set_input_shape('image', tensor.shape)
        check(cudart.cudaMemcpyAsync(self.buffers['image'], tensor.ctypes.data_as(ctypes.c_void_p),
                                     ctypes.c_size_t(tensor.nbytes), 1, self.stream))
        if not self.context.execute_async_v3(self.stream.value):
            raise RuntimeError('TensorRT 실행 실패')
        results = []
        for name in self.outputs:
            out = np.empty(tuple(self.context.get_tensor_shape(name)), np.float32)
            check(cudart.cudaMemcpyAsync(out.ctypes.data_as(ctypes.c_void_p), self.buffers[name],
                                         ctypes.c_size_t(out.nbytes), 2, self.stream))
            results.append(out)
        check(cudart.cudaStreamSynchronize(self.stream))
        return results


class OpenVinoModel:
    """같은 ONNX를 OpenVINO로 실행. 호출 형식은 Engine과 같다(출력 순서 그대로)."""
    def __init__(self, path, device='CPU', threads=0):
        import openvino as ov
        config = {'PERFORMANCE_HINT': 'LATENCY'}
        if threads:
            config['INFERENCE_NUM_THREADS'] = int(threads)
        self.compiled = ov.Core().compile_model(str(path), device, config)
        self.request = self.compiled.create_infer_request()

    def __call__(self, tensor):
        result = self.request.infer({0: np.ascontiguousarray(tensor, np.float32)})
        return [np.asarray(result[o], np.float32) for o in self.compiled.outputs]


def sim512(bgr, depth=None):
    """IPC 전송(긴 변 512, INTER_AREA, PNG 무손실)을 거친 영상을 다시 640으로 키운 것. 깊이는 최근접."""
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (512, round(h * 512 / w)), interpolation=cv2.INTER_AREA)
    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if depth is None:
        return out
    d = cv2.resize(cv2.resize(depth, (512, round(h * 512 / w)), interpolation=cv2.INTER_NEAREST), (w, h),
                   interpolation=cv2.INTER_NEAREST)
    return out, d


def letterbox(bgr):
    """ultralytics와 같은 가운데 정렬 letterbox(회색 114). 반환: 입력 텐서, 배율, (좌, 위) 여백."""
    h, w = bgr.shape[:2]
    r = SAM_SIZE / max(h, w)
    nw, nh = round(w * r), round(h * r)
    image = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else bgr
    left, top = (SAM_SIZE - nw) // 2, (SAM_SIZE - nh) // 2
    canvas = np.full((SAM_SIZE, SAM_SIZE, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = image
    tensor = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return tensor, r, (left, top)


def nms(boxes, scores, iou):
    order, keep = scores.argsort()[::-1], []
    while order.size and len(keep) < SAM_MAX:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0]); yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2]); yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        order = order[1:][inter / (area[i] + area[order[1:]] - inter + 1e-9) <= iou]
    return np.array(keep, int)


def sam_masks(out0, protos, grid_boxes):
    """FastSAM 원시 출력 → 160×160(letterbox 좌표 1/4) 이진 마스크들과 NMS 뒤 전체 개수.

    깊이 박스와 겹치는 검출만 마스크를 만든다. 안 겹치는 마스크는 박스와 IoU가 0이라 어차피 고를 수 없으므로
    결과는 전체를 만들 때와 같다.
    """
    p = out0[0].T
    p = p[p[:, 4] >= SAM_CONF]
    if not len(p):
        return np.zeros((0, 160, 160), bool), 0
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    keep = nms(boxes, p[:, 4], SAM_IOU)
    boxes, coef = boxes[keep] / 4.0, p[keep, 5:]
    total = len(keep)
    if grid_boxes:
        g = np.array(grid_boxes, np.float32)
        hit = ((boxes[:, None, 0] < g[None, :, 2]) & (boxes[:, None, 2] > g[None, :, 0]) &
               (boxes[:, None, 1] < g[None, :, 3]) & (boxes[:, None, 3] > g[None, :, 1])).any(1)
        boxes, coef = boxes[hit], coef[hit]
    masks = (coef @ protos[0].reshape(32, -1)).reshape(-1, 160, 160) > 0  # sigmoid>0.5와 같음
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        # 자기 상자 밖은 지운다(ultralytics crop_mask와 같은 뜻, 정수 칸 단위)
        inside = np.zeros((160, 160), bool)
        inside[max(0, int(np.ceil(y1))):max(0, int(np.ceil(y2))), max(0, int(np.ceil(x1))):max(0, int(np.ceil(x2)))] = True
        masks[i] &= inside
    return masks, total


def box_to_grid(box, r, pad):
    x1, y1, x2, y2 = box
    return [(x1 * r + pad[0]) / 4, (y1 * r + pad[1]) / 4, (x2 * r + pad[0]) / 4, (y2 * r + pad[1]) / 4]


def best_mask(masks, grid_box):
    """박스 사각형과 IoU가 가장 큰 마스크(기준 미달이면 None)."""
    if not len(masks):
        return None, 0.0
    x1, y1, x2, y2 = (int(round(v)) for v in grid_box)
    rect = np.zeros((160, 160), bool)
    rect[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = True
    inter = (masks & rect).sum((1, 2))
    iou = inter / (masks.sum((1, 2)) + rect.sum() - inter + 1e-9)
    i = int(iou.argmax())
    return (masks[i], float(iou[i])) if iou[i] >= MASK_MIN_IOU else (None, float(iou[i]))


def padded(box, w, h):
    x1, y1, x2, y2 = (float(v) for v in box)
    px, py = (x2 - x1) * PADDING, (y2 - y1) * PADDING
    return (max(0, int(np.floor(x1 - px))), max(0, int(np.floor(y1 - py))),
            min(w, int(np.ceil(x2 + px))), min(h, int(np.ceil(y2 + py))))


def dino_input(bgr, region, mask160, r, pad):
    """amr embedding.preprocess와 같은 전처리 + 같은 기하 변환을 거친 16×16 전경 patch 표시."""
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
    if mask160 is not None:
        # crop 영역의 각 화소가 가리키는 160 격자 칸을 바로 찾아 원본 해상도 마스크를 만든다.
        gy = np.clip(((np.arange(y1, y2) * r + pad[1]) / 4).astype(int), 0, 159)
        gx = np.clip(((np.arange(x1, x2) * r + pad[0]) / 4).astype(int), 0, 159)
        m = mask160[np.ix_(gy, gx)].astype(np.uint8)
        m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)[top:top + DINO_SIZE, left:left + DINO_SIZE]
        frac = m.reshape(16, PATCH, 16, PATCH).mean((1, 3)).reshape(-1)
        fg = frac >= 0.5 if (frac >= 0.5).any() else None
    return tensor, fg


def vectors(cls, patch, fgs):
    """CLS와 전경 patch 평균(마스크 없으면 CLS)을 L2 정규화해 돌려준다."""
    a = cls / np.linalg.norm(cls, axis=1, keepdims=True)
    b = np.stack([patch[i][fg].mean(0) if fg is not None else cls[i] for i, fg in enumerate(fgs)])
    return a, b / np.linalg.norm(b, axis=1, keepdims=True)


def patch_vectors(patch, fgs):
    """A/B/C 비교용: B = 256칸 전체 평균, C = SAM 모양 안 칸 평균(모양 없으면 B와 같음). L2 정규화."""
    norm = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    b = patch.mean(1)
    c = np.stack([patch[i][fg].mean(0) if fg is not None else b[i] for i, fg in enumerate(fgs)])
    return norm(b), norm(c)


def search(vec, gallery, names, rows):
    sim = vec @ gallery.T
    best = np.full((len(vec), len(names)), -np.inf, np.float32)
    for j, o in enumerate(rows):
        best[:, o] = np.maximum(best[:, o], sim[:, j])
    return best


def pct(values, q):
    return float(np.percentile(values, q)) if values else None


def summary(values):
    return dict(n=len(values), mean=st.mean(values), p95=pct(values, 95), max=max(values)) if values else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('models', 'session', 'crops', 'labels', 'photos', 'photo_dir', 'out'):
        ap.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--backend', choices=('trt', 'openvino'), default='trt')
    ap.add_argument('--device', default='CPU', help='openvino 장치')
    ap.add_argument('--threads', type=int, default=0, help='openvino 추론 스레드(0=자동)')
    ap.add_argument('--duration-s', type=float, default=0, help='0이면 기록 한 번, 아니면 이 시간 동안 반복 재생')
    ap.add_argument('--rate-hz', type=float, default=0, help='반복 재생 때 프레임 주기(0=쉬지 않음)')
    ap.add_argument('--sim512', action='store_true', help='기록 영상을 512로 줄였다 640으로 키워 IPC 전송을 흉내냄')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.backend == 'trt':
        sam = Engine(args.models / 'fastsam_s_fp16.plan')
        dino = Engine(args.models / 'dinov2_s_fp16.plan', max_batch=8)
    else:
        sam = OpenVinoModel(args.models / 'fastsam_s.onnx', args.device, args.threads)
        dino = OpenVinoModel(args.models / 'dinov2_s.onnx', args.device, args.threads)

    # 엔진 출력 확인: PC PyTorch 출력과 비교
    check_d = np.load(args.models / 'dinov2_s_check.npz')
    c, p = dino(check_d['x'])
    check_s = np.load(args.models / 'fastsam_s_check.npz')
    o0, o1 = sam(check_s['x'])
    cos = lambda a, b: float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))
    verify = dict(dino_cls_cosine=[cos(c[i], check_d['cls'][i]) for i in range(len(c))],
                  dino_patch_cosine=cos(p, check_d['patch']), fastsam_out0_cosine=cos(o0, check_s['output0']),
                  fastsam_out1_cosine=cos(o1, check_s['output1']))
    print('verify', verify)

    # 갤러리
    photos = json.loads(args.photos.read_text())['photos']
    names = sorted({ph['name'] for ph in photos})
    g_cls, g_fg, g_b, g_c, g_rows, g_mask = [], [], [], [], [], []
    for ph in photos:
        bgr = cv2.imread(str(args.photo_dir / Path(ph['source']).name), cv2.IMREAD_COLOR)
        tensor, r, pad = letterbox(bgr)
        o0, o1 = sam(tensor)
        grid = box_to_grid(ph['box'], r, pad)
        mask, iou = best_mask(sam_masks(o0, o1, [grid])[0], grid)
        t, fg = dino_input(bgr, padded(ph['box'], bgr.shape[1], bgr.shape[0]), mask, r, pad)
        cls, patch = dino(t[None])
        a, b = vectors(cls, patch, [fg])
        pb, pc = patch_vectors(patch, [fg])
        g_cls.append(a[0]); g_fg.append(b[0]); g_b.append(pb[0]); g_c.append(pc[0])
        g_rows.append(names.index(ph['name'])); g_mask.append(iou)
    g_cls, g_fg, g_b, g_c = np.stack(g_cls), np.stack(g_fg), np.stack(g_b), np.stack(g_c)

    labels = json.loads(args.labels.read_text())['labels']
    frames = sorted(args.session.glob('*_scene.json'))
    unique = len(frames)
    if args.duration_s:
        frames = frames * 10000
    timings, rows = [], []
    started, next_at = time.perf_counter(), time.perf_counter()
    for k, scene_path in enumerate(frames):
        if args.duration_s:
            if time.perf_counter() - started > args.duration_s:
                break
            if args.rate_hz:
                time.sleep(max(0.0, next_at - time.perf_counter()))
                next_at = max(next_at + 1 / args.rate_hz, time.perf_counter())
        t0 = time.perf_counter()
        scene = json.loads(scene_path.read_text())
        bgr = cv2.imread(str(scene_path).replace('_scene.json', '_rgb.png'), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        if args.sim512:
            bgr = sim512(bgr)
        t1 = time.perf_counter()
        boxes = [d for d in scene['detections'] if (d['class_id'] == 'obstacle' or d['class_id'].startswith('registered:'))
                 and min(d['box_xyxy'][2] - d['box_xyxy'][0], d['box_xyxy'][3] - d['box_xyxy'][1]) >= MIN_BOX]
        boxes.sort(key=lambda d: d['position_xyz'][2] if d['position_xyz'] and d['position_xyz'][2] == d['position_xyz'][2] else 1e9)
        boxes = boxes[:MAX_CROPS]
        tensor, r, pad = letterbox(bgr)
        t2 = time.perf_counter()
        o0, o1 = sam(tensor)
        t3 = time.perf_counter()
        grids = [box_to_grid(d['box_xyxy'], r, pad) for d in boxes]
        masks, sam_total = sam_masks(o0, o1, grids)
        chosen = [best_mask(masks, g) for g in grids]
        t4 = time.perf_counter()
        inputs = [dino_input(bgr, padded(d['box_xyxy'], bgr.shape[1], bgr.shape[0]), m, r, pad) for d, (m, _) in zip(boxes, chosen)]
        t5 = time.perf_counter()
        if inputs:
            cls, patch = dino(np.stack([x[0] for x in inputs]))
        t6 = time.perf_counter()
        if inputs:
            a, b = vectors(cls, patch, [x[1] for x in inputs])
            s_cls, s_fg = search(a, g_cls, names, g_rows), search(b, g_fg, names, g_rows)
            pb, pc = patch_vectors(patch, [x[1] for x in inputs])
            s_b, s_c = search(pb, g_b, names, g_rows), search(pc, g_c, names, g_rows)
        t7 = time.perf_counter()
        if k >= args.warmup:
            timings.append(dict(wall_s=time.time(), mono_s=t0, frame=scene_path.name, boxes=len(boxes), sam_masks=sam_total, sam_masks_built=int(len(masks)), read_ms=(t1 - t0) * 1e3,
                                sam_pre_ms=(t2 - t1) * 1e3, sam_infer_ms=(t3 - t2) * 1e3, sam_post_ms=(t4 - t3) * 1e3,
                                dino_pre_ms=(t5 - t4) * 1e3, dino_infer_ms=(t6 - t5) * 1e3, search_ms=(t7 - t6) * 1e3,
                                total_ms=(t7 - t1) * 1e3))
        for i, d in enumerate(boxes if k < unique else []):
            crop_id = f"{args.session.name}/{scene['stamp_ns']}/{d['id']}"
            label = labels.get(crop_id, 'ignore')  # ignore도 남긴다(정답을 PC에서 다시 붙여 채점)
            # A cls / B patch_all / C sam_fg_b(모양 없으면 B). sam_fg는 이전 정의(모양 없으면 CLS)
            for variant, scores in (('cls', s_cls), ('sam_fg', s_fg), ('patch_all', s_b), ('sam_fg_b', s_c)):
                j = int(scores[i].argmax())
                rows.append(dict(crop_id=crop_id, label=label, variant=variant, top1=names[j], score=float(scores[i, j]),
                                 amr_score=float(scores[i, names.index('our_amr')]), mask_iou=chosen[i][1],
                                 mask_used=inputs[i][1] is not None))
    keys = ['sam_pre_ms', 'sam_infer_ms', 'sam_post_ms', 'dino_pre_ms', 'dino_infer_ms', 'search_ms', 'total_ms', 'read_ms']
    report = dict(schema_version=1, backend=args.backend, device=args.device if args.backend == 'openvino' else 'jetson gpu',
                  threads=args.threads, duration_s=args.duration_s, rate_hz=args.rate_hz,
                  note='파일 읽기는 total에서 제외', 
                  verify=verify, frames=len(timings), warmup_excluded=args.warmup,
                  boxes_per_frame=st.mean(t['boxes'] for t in timings),
                  gallery_mask_iou=g_mask, timing={k: summary([t[k] for t in timings]) for k in keys},
                  timing_by_boxes={n: summary([t['total_ms'] for t in timings if t['boxes'] == n]) for n in range(MAX_CROPS + 1)},
                  settings=dict(sam_size=SAM_SIZE, sam_conf=SAM_CONF, sam_iou=SAM_IOU, mask_min_iou=MASK_MIN_IOU,
                                dino_size=DINO_SIZE, padding=PADDING, max_crops=MAX_CROPS))
    (args.out / 'timing.json').write_text(json.dumps(report, ensure_ascii=False, indent=1))
    with open(args.out / 'timing_frames.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(timings[0])); w.writeheader(); w.writerows(timings)
    with open(args.out / 'rows.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(report['timing'], indent=1))


if __name__ == '__main__':
    main()
