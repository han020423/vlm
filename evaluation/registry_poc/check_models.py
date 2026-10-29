"""PoC 모델을 amr 원본 Embedder로 불러 규격·지연·유사도 분포를 확인한다(정답 없는 사전 점검).

실행: WSL python3. amr 기록(~/amr_vision_records)의 장애물 박스를 amr 규칙대로 잘라 쓴다:
가까운 순 최대 4개, 짧은 변 24px 미만 제외, 10% 여백. 유사도 분포는 "서로 다른 박스끼리"의 값이며
같은 물체 여부는 모른다(정답 아님). 기준값을 정하는 데 쓰지 않는다.
"""
import argparse
import json
from pathlib import Path
import statistics as st
import time

import cv2
import numpy as np

import amr_bridge

ROOT = Path(__file__).resolve().parents[2]
MODELS = {'mobileclip2_s0': ROOT / 'models/embedding_poc/mobileclip2_s0',
          'dinov2_small': ROOT / 'models/embedding_poc/dinov2_small'}


def record_crops(records, embedding, limit, padding=0.1, max_crops=4, min_box=24):
    crops = []
    for scene in sorted(Path(records).expanduser().glob('*/*_scene.json')):
        data = json.loads(scene.read_text())
        if data.get('image_rotation_deg', 0) not in (0, None) and data.get('coordinates') not in (None, 'upright_internal'):
            continue
        boxes = [d for d in data['detections'] if d['class_id'] == 'obstacle']
        boxes = [d for d in boxes if min(d['box_xyxy'][2] - d['box_xyxy'][0], d['box_xyxy'][3] - d['box_xyxy'][1]) >= min_box]
        boxes.sort(key=lambda d: d['position_xyz'][2] if d['position_xyz'] and d['position_xyz'][2] == d['position_xyz'][2] else 1e9)
        rgb = cv2.imread(str(scene.with_name(scene.name.replace('_scene.json', '_rgb.png'))), cv2.IMREAD_COLOR)
        if rgb is None:
            continue
        for d in boxes[:max_crops]:
            crops.append(embedding.crop_box(rgb, d['box_xyxy'], padding))
        if len(crops) >= limit:
            break
    return crops[:limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', default='~/amr_vision_records')
    parser.add_argument('--crops', type=int, default=200)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/registry_poc_20261023/check_models.json')
    args = parser.parse_args()
    embedding, registry, source_hashes = amr_bridge.load()
    crops = record_crops(args.records, embedding, args.crops)
    sizes = [c.shape[:2] for c in crops]
    report = dict(amr_source=str(amr_bridge.DEFAULT_SOURCE), amr_source_sha256=source_hashes, crops=len(crops),
                  crop_short_side_median=st.median(min(s) for s in sizes), crop_long_side_median=st.median(max(s) for s in sizes),
                  threads=args.threads, models={})
    for name, path in MODELS.items():
        embedder = embedding.Embedder(path, 'intel:cpu', args.threads)
        embedder.embed(crops[:5])  # 준비
        per = []
        for crop in crops:
            started = time.perf_counter()
            embedder.embed([crop])
            per.append((time.perf_counter() - started) * 1000)
        vectors, _ = embedder.embed(crops)
        sim = vectors @ vectors.T
        off = sim[~np.eye(len(sim), dtype=bool)]
        report['models'][name] = dict(label=embedder.label, dimension=embedder.dimension, details=embedder.details,
                                      ms_mean=st.mean(per), ms_p95=sorted(per)[int(.95 * (len(per) - 1))],
                                      pairwise_cos_median=float(np.median(off)), pairwise_cos_p95=float(np.percentile(off, 95)),
                                      pairwise_cos_max=float(off.max()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'amr_source_sha256'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
