"""등록 사진끼리 한 장씩 빼고 나머지로 검색하는 사전 점검(참고용, 기준값 결정에 쓰지 않음).

실제 검색 입력(Gemini 장애물 crop)과 미등록 물체가 없으므로 모델 간 물체 구분 경향만 본다.
crop·전처리·물체별 최대 코사인은 amr 원본 코드와 같다.
실행(WSL): python3 photo_loo.py --photos <photo_boxes.json> --out <json>
"""
import argparse
import json
from pathlib import Path
import statistics as st

import cv2
import numpy as np

import amr_bridge
from evaluate import MODELS, PADDING


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--photos', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    embedding, _, hashes = amr_bridge.load()
    photos = json.loads(args.photos.read_text())['photos']
    crops = [embedding.crop_box(cv2.imread(p['source'], cv2.IMREAD_COLOR), p['box'], PADDING) for p in photos]
    names = [p['name'] for p in photos]
    objects = sorted(set(names))
    report = dict(note='phone photos leave-one-out; reference only, not for threshold', photos=len(photos),
                  per_object={o: names.count(o) for o in objects}, amr_source_sha256=hashes, models={})
    for model, path in MODELS.items():
        embedder = embedding.Embedder(path, 'intel:cpu', 2)
        vectors, _ = embedder.embed(crops)
        sim = vectors @ vectors.T
        rows = []
        for i, name in enumerate(names):
            best = {o: max(sim[i, j] for j in range(len(names)) if j != i and names[j] == o) for o in objects}
            ranked = sorted(best.items(), key=lambda kv: -kv[1])
            other = max(v for o, v in best.items() if o != name)
            rows.append(dict(index=photos[i]['index'], label=name, top1=ranked[0][0], same=float(best[name]),
                             best_other=float(other), margin=float(best[name] - other)))
        report['models'][model] = dict(
            top1_accuracy=sum(r['top1'] == r['label'] for r in rows) / len(rows),
            same_object_median=st.median(r['same'] for r in rows), other_object_median=st.median(r['best_other'] for r in rows),
            margin_median=st.median(r['margin'] for r in rows), margin_min=min(r['margin'] for r in rows),
            wrong=[r for r in rows if r['top1'] != r['label']], rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n')
    for model, r in report['models'].items():
        print(model, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ('rows', 'wrong')},
              'wrong', [(w['index'], w['label'], w['top1']) for w in r['wrong']])


if __name__ == '__main__':
    main()
