"""박스 정리 비교(정답 없이): v5 → +② 작은 조각 버리기 → +③ 깊이 덩어리 나누기 → +① 맞닿은 조각 합치기.

같은 프레임의 FastSAM 출력을 재사용하고 뒤처리만 바꾼다. 입력은 노드와 같은 512 전송 흉내(check_objects_core.transmit).
지표(3m 이내 물체, YOLO 사람 박스 제외):
- 박스 수/프레임
- 깜빡임: 앞 프레임(약 1초 전)의 어떤 박스와도 IoU 0.3 미만인 새 박스 비율, 박스 수 변화량 평균
- 큰 박스(화면의 25% 이상) 수/프레임(뭉침 참고)
실행(WSL): python3 evaluation/compare_box_cleanup.py --sessions <기록 폴더>... --out <폴더> [--set cleanup|depth_first] [--render 프레임목록 json]
--set depth_first: v5, +②③, A0(깊이로 먼저 묶기), A1(A0 + SAM 모양으로 나누기)
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'evaluation'))
from src.objects import core
from floor_from_scene import optical_plane
from check_objects_core import transmit, split

VARIANT_SETS = {
    'cleanup': [
        ('v5', {}),
        ('+2_small', dict(min_area_m2=0.02)),
        ('+2+3_split', dict(min_area_m2=0.02, split_eps_m=0.10)),
        ('+2+3+1_merge', dict(min_area_m2=0.02, split_eps_m=0.10, merge_eps_m=0.10)),
    ],
    'depth_first': [
        ('v5', {}),
        ('+2+3_split', dict(min_area_m2=0.02, split_eps_m=0.10)),
        ('A0_depth', dict(mode='depth', min_area_m2=0.02, split_eps_m=0.10)),
        ('A1_depth+sam_split', dict(mode='depth', min_area_m2=0.02, split_eps_m=0.10, sam_split=True)),
    ],
    'dino': [
        ('v5', {}),
        ('A0_depth', dict(mode='depth', min_area_m2=0.02, split_eps_m=0.10)),
        ('A0+dino_split', dict(mode='depth', min_area_m2=0.02, split_eps_m=0.10, dino_split=True)),
    ],
    'a2': [
        ('v5', {}),
        ('A2', dict(mode='depth', sam_split='footprint', min_area_m2=0.02, split_eps_m=0.10, contain_ioa=0.7)),
    ],
    'footprint': [
        ('v5', {}),
        ('A0_depth', dict(mode='depth', min_area_m2=0.02, split_eps_m=0.10)),
        ('A1_depth+sam_split', dict(mode='depth', min_area_m2=0.02, split_eps_m=0.10, sam_split=True)),
        ('A2_depth+sam_footprint', dict(mode='depth', min_area_m2=0.02, split_eps_m=0.10, sam_split='footprint')),
    ],
}
NEAR = 3.0


class CachedSam:
    """프레임마다 FastSAM을 한 번만 돌린다(같은 텐서면 저장한 출력 반환)."""
    def __init__(self, sam):
        self.sam, self.key, self.out = sam, None, None

    def __call__(self, tensor):
        key = hash(tensor.tobytes())
        if key != self.key:
            self.key, self.out = key, self.sam(tensor)
        return self.out


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sessions', nargs='+', type=Path, required=True)
    ap.add_argument('--models', type=Path, default=ROOT / 'models/jetson_sam_dino_20261102')
    ap.add_argument('--backend', default='openvino')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--render', type=Path, help='그림을 그릴 프레임 목록(gt_prepare frames.json)')
    ap.add_argument('--set', choices=sorted(VARIANT_SETS), default='cleanup')
    args = ap.parse_args()
    VARIANTS = VARIANT_SETS[args.set]
    args.out.mkdir(parents=True, exist_ok=True)
    sam, dino = core.load_models(args.models, args.backend)
    sam = CachedSam(sam)
    ncut_log = []
    render = {}
    if args.render:
        for f in json.loads(args.render.read_text())['frames']:
            render[(f['session'], f['frame'])] = f['name']
    results = {name: defaultdict(list) for name, _ in VARIANTS}
    boxes_all = {name: {} for name, _ in VARIANTS}
    for session in args.sessions:
        prev = {name: None for name, _ in VARIANTS}
        for k_, path in enumerate(sorted(session.glob('*_scene.json'))):
            scene = json.loads(path.read_text())
            base = str(path).replace('_scene.json', '')
            bgr, depth = cv2.imread(base + '_rgb.png'), cv2.imread(base + '_depth.png', cv2.IMREAD_UNCHANGED)
            if bgr is None or depth is None or scene.get('floor') is None:
                continue
            small, d, k, dets = transmit(scene, bgr, depth)
            pbgr, pdepth, pk, s = core.to_processing(small, d, k)
            amr, people = split(dets, s)
            plane = optical_plane(scene)
            drawn = []
            for name, extra in VARIANTS:
                cfg = dict(core.DEFAULTS, **extra)
                t0 = time.perf_counter()
                objects, seg_t = core.segment(pbgr, pdepth, pk, plane, amr, people, [], sam, cfg, dino=dino,
                                              log=ncut_log if extra.get('dino_split') else None)
                post_ms = (time.perf_counter() - t0) * 1e3 - seg_t['sam_ms']
                near = [o for o in objects if o['distance_m'] == o['distance_m'] and o['distance_m'] <= NEAR]
                r = results[name]
                r['boxes'].append(len(near))
                r['large'].append(sum((o['box'][2] - o['box'][0]) * (o['box'][3] - o['box'][1]) >= 0.25 * core.W * core.H for o in near))
                r['post_ms'].append(post_ms)
                boxes = [o['box'] for o in near]
                if prev[name] is not None:
                    new = [b for b in boxes if all(iou(b, p) < 0.3 for p in prev[name])]
                    r['new_frac'].append(len(new) / len(boxes) if boxes else 0.0)
                    r['count_change'].append(abs(len(boxes) - len(prev[name])))
                prev[name] = boxes
                key = (session.name, k_)
                boxes_all[name][f'{session.name}:{k_}'] = [dict(box=o['box'], source=o['source'], dist=o['distance_m'],
                                                                merged=o.get('merged', 1)) for o in objects]
                if key in render:
                    im = pbgr.copy()
                    for o in objects:
                        far = not (o['distance_m'] == o['distance_m'] and o['distance_m'] <= NEAR)
                        col = (150, 150, 150) if far else {'sam': (0, 200, 255), 'depth': (255, 120, 0)}.get(o['source'], (255, 255, 255))
                        x1, y1, x2, y2 = (int(v) for v in o['box'])
                        cv2.rectangle(im, (x1, y1), (x2, y2), col, 1 if far else 2)
                    cv2.rectangle(im, (0, 0), (300, 22), (0, 0, 0), -1)
                    cv2.putText(im, f'{name}  boxes<=3m: {len(near)}', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    drawn.append(im)
            if drawn:
                name = render[(session.name, k_)]
                while len(drawn) < 4:
                    drawn.append(np.zeros_like(drawn[0]))
                top = np.hstack(drawn[:2]); bottom = np.hstack(drawn[2:4])
                cv2.imwrite(str(args.out / f'{name}.jpg'), cv2.resize(np.vstack([top, bottom]), (960, 720)), [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(session.name, k_, flush=True) if k_ % 50 == 0 else None
    summary = {}
    for name, r in results.items():
        summary[name] = {key: round(float(np.mean(v)), 3) for key, v in r.items()}
        summary[name]['frames'] = len(r['boxes'])
    if ncut_log:
        summary['ncut'] = dict(count=len(ncut_log), accepted_le_0_5=int(sum(v <= 0.5 for v in ncut_log)),
                               quantiles=[round(float(q), 3) for q in np.percentile(ncut_log, [10, 25, 50, 75, 90])])
    (args.out / 'summary.json').write_text(json.dumps(dict(variants=VARIANTS, summary=summary), indent=1))
    (args.out / 'boxes.json').write_text(json.dumps(boxes_all))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
