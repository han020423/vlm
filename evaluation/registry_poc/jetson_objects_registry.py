"""Jetson에서 FastSAM 한 번으로 장애물 물체 나누기(v5)와 등록 물체 비교를 같이 돌려 전체 시간을 잰다.

한 프레임(파일 읽기 제외):
  1) FastSAM(TensorRT) 1회
  2) 같은 결과로 v5 물체 나누기(sam_depth_objects.extract, leftover='amr5')
  3) 가까운 물체 최대 4개(amr 등록 비교 개수와 같음)를 DINOv2(TensorRT)로 한 번에 임베딩.
     SAM 물체는 그 모양 안 patch 평균, 흰 박스(amr 남은 부분)는 CLS
  4) 핸드폰 갤러리 검색(물체별 최대 코사인), 기준값 이상이면 등록 이름
갤러리는 jetson_sam_dino.py와 같은 방식(사진 박스와 겹치는 SAM 마스크 안 patch 평균, 없으면 CLS)으로 시작 때 만든다.

실행(Jetson 기본 python3): python3 jetson_objects_registry.py --sam-models <FastSAM·DINO 엔진 폴더> --session <기록>
    --photos photo_boxes.json --photo-dir <사진 폴더> --out <폴더> [--duration-s 100 --rate-hz 5]
"""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np

import jetson_sam_dino as m
import sam_depth_objects as s

THRESHOLD = 0.558  # 11/02 Jetson SAM 물체 평균 기준값(오매칭 1%, 정답 고친 뒤). 시간 측정용이며 결과 판정용이 아니다
MAX_COMPARE = 4


class CachedSam:
    """extract가 부르는 FastSAM 호출 결과를 등록 비교 단계에서도 다시 쓰게 보관한다."""
    def __init__(self, engine):
        self.engine, self.last, self.ms = engine, None, 0.0

    def __call__(self, tensor):
        t = time.perf_counter()
        self.last = self.engine(tensor)
        self.ms = (time.perf_counter() - t) * 1e3
        return self.last


def build_gallery(sam, dino, photos, photo_dir):
    names = sorted({p['name'] for p in photos})
    vecs, rows = [], []
    for ph in photos:
        bgr = cv2.imread(str(photo_dir / Path(ph['source']).name), cv2.IMREAD_COLOR)
        tensor, r, pad = m.letterbox(bgr)
        o0, o1 = sam(tensor)
        grid = m.box_to_grid(ph['box'], r, pad)
        mask, _ = m.best_mask(m.sam_masks(o0, o1, [grid])[0], grid)
        t, fg = m.dino_input(bgr, m.padded(ph['box'], bgr.shape[1], bgr.shape[0]), mask, r, pad)
        cls, patch = dino(t[None])
        vecs.append(m.vectors(cls, patch, [fg])[1][0])
        rows.append(names.index(ph['name']))
    return names, np.stack(vecs), rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('sam_models', 'session', 'photos', 'photo_dir', 'out'):
        ap.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--duration-s', type=float, default=0)
    ap.add_argument('--rate-hz', type=float, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sam = CachedSam(m.Engine(args.sam_models / 'fastsam_s_fp16.plan'))
    dino = m.Engine(args.sam_models / 'dinov2_s_fp16.plan', max_batch=8)
    names, gallery, grows = build_gallery(sam, dino, json.loads(args.photos.read_text())['photos'], args.photo_dir)

    scenes = sorted(args.session.glob('*_scene.json'))
    loop = scenes * 10000 if args.duration_s else scenes
    timings, labelled = [], 0
    started = next_at = time.perf_counter()
    for k, path in enumerate(loop):
        if args.duration_s:
            if time.perf_counter() - started > args.duration_s:
                break
            if args.rate_hz:
                time.sleep(max(0.0, next_at - time.perf_counter()))
                next_at = max(next_at + 1 / args.rate_hz, time.perf_counter())
        t_read = time.perf_counter()
        scene = json.loads(path.read_text())
        base = str(path).replace('_scene.json', '')
        bgr = cv2.imread(base + '_rgb.png', cv2.IMREAD_COLOR)
        depth = cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED)
        t0 = time.perf_counter()
        objects, obst, nodepth, masks, ot, _ = s.extract(bgr, depth, scene, sam, 'amr5')
        t1 = time.perf_counter()
        near = sorted([o for o in objects if o['distance_m'] == o['distance_m']], key=lambda o: o['distance_m'])[:MAX_COMPARE]
        inputs = []
        for o in near:
            mask160 = None
            if o['source'] == 'sam':
                mask160 = np.zeros((160, 160), bool)
                mask160[20:140, :] = o['cells']
            inputs.append(m.dino_input(bgr, m.padded(o['box'], bgr.shape[1], bgr.shape[0]), mask160, 1.0, (0, 80)))
        t2 = time.perf_counter()
        if inputs:
            cls, patch = dino(np.stack([x[0] for x in inputs]))
        t3 = time.perf_counter()
        if inputs:
            _, fgv = m.vectors(cls, patch, [x[1] for x in inputs])
            best = m.search(fgv, gallery, names, grows)
            labelled += int((best.max(1) >= THRESHOLD).sum())
        t4 = time.perf_counter()
        if k >= args.warmup:
            timings.append(dict(mono_s=t0, frame=path.name, objects=len(objects), compared=len(inputs), read_ms=(t0 - t_read) * 1e3,
                                sam_ms=ot['sam_pre_ms'] + sam.ms, objects_ms=(t1 - t0) * 1e3 - ot['sam_pre_ms'] - sam.ms,
                                dino_pre_ms=(t2 - t1) * 1e3, dino_ms=(t3 - t2) * 1e3, search_ms=(t4 - t3) * 1e3,
                                total_ms=(t4 - t0) * 1e3))
    keys = ['sam_ms', 'objects_ms', 'dino_pre_ms', 'dino_ms', 'search_ms', 'total_ms', 'read_ms', 'objects', 'compared']
    report = dict(schema_version=1, session=args.session.name, frames=len(timings), duration_s=args.duration_s, rate_hz=args.rate_hz,
                  max_compare=MAX_COMPARE, note='total = FastSAM 1회 + v5 물체 나누기 + DINO 비교 + 검색, 파일 읽기 제외',
                  labelled_above_threshold=labelled, timing={k: s.summary([t[k] for t in timings]) for k in keys})
    (args.out / 'timing.json').write_text(json.dumps(report, ensure_ascii=False, indent=1))
    with open(args.out / 'timing_frames.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(timings[0]))
        w.writeheader()
        w.writerows(timings)
    print(json.dumps(report['timing'], indent=1))


if __name__ == '__main__':
    main()
