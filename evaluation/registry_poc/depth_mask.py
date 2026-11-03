"""깊이로 배경 지우기 전후 비교: 찾는 쪽 crop만 바꾸고 갤러리·모델·검색은 evaluate.py와 같다.

배경 지우기 규칙(결과를 보기 전에 고정): 박스의 가장 가까운 점 거리 z(amr position_xyz[2]) 기준으로
깊이가 z-NEAR_M보다 가깝거나 z+FAR_M보다 먼 화소를 회색(128)으로 칠한다. 깊이가 비어 있는(0) 화소는 그대로 둔다.
갤러리는 핸드폰 사진이라 깊이가 없어 지우지 않는다(한쪽만 지우는 조건).

실행(WSL): python3 depth_mask.py --review <make_review 폴더> --objects objects.json --gallery-photos photo_boxes.json --out <폴더>
"""
import argparse
import csv
import json
from pathlib import Path
import statistics as st
import tempfile
import time

import cv2
import numpy as np

import amr_bridge
from evaluate import MODELS, PADDING, threshold_for, summarize

NEAR_M, FAR_M, GRAY = 0.15, 1.0, 128


def mask_background(image, depth_mm, box, distance_m):
    """박스(여백 포함) 안에서 물체 거리 범위 밖 화소를 회색으로 칠한 사본."""
    out = image.copy()
    if distance_m is None or distance_m != distance_m:
        return out
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * PADDING, (y2 - y1) * PADDING
    x1, y1 = max(0, int(np.floor(x1 - px))), max(0, int(np.floor(y1 - py)))
    x2, y2 = min(w, int(np.ceil(x2 + px))), min(h, int(np.ceil(y2 + py)))
    d = depth_mm[y1:y2, x1:x2].astype(np.float32) / 1000.0
    far = (d > 0) & ((d < distance_m - NEAR_M) | (d > distance_m + FAR_M))
    out[y1:y2, x1:x2][far] = GRAY
    return out


def auc(pos, neg):
    """등록 물체(맞는 이름) 점수가 미등록 점수보다 높을 확률."""
    if not pos or not neg:
        return None
    neg = np.sort(np.asarray(neg))
    return float(np.mean([np.searchsorted(neg, p, side='left') + 0.5 * (np.searchsorted(neg, p, 'right') - np.searchsorted(neg, p, 'left'))
                          for p in pos]) / len(neg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--objects', type=Path, required=True)
    parser.add_argument('--gallery-photos', type=Path, required=True)
    parser.add_argument('--old-thresholds', type=Path, help='10/23 evaluation.json (다른 날 정한 기준값을 그대로 적용)')
    parser.add_argument('--target-fmr', type=float, default=0.01)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    embedding, registry, hashes = amr_bridge.load()
    crops = json.loads((args.review / 'crops.json').read_text())
    labels = json.loads((args.review / 'labels.json').read_text())
    objects = json.loads(args.objects.read_text())
    names = labels['names']
    old = json.loads(args.old_thresholds.read_text())['conditions'] if args.old_thresholds else {}
    items = [c for c in crops if labels['labels'].get(c['crop_id'], 'ignore') != 'ignore']
    gallery_images = {n: [] for n in names}
    for p in json.loads(args.gallery_photos.read_text())['photos']:
        gallery_images[p['name']].append((p['source'], p['box']))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'masked').mkdir(exist_ok=True)
    # 원본·배경 지운 crop을 한 번 만들어 두 모델에 같이 쓴다.
    pairs, mask_ms, empty_ratio = [], [], []
    for c in items:
        image = cv2.imread(c['rgb'], cv2.IMREAD_COLOR)
        depth = cv2.imread(c['rgb'].replace('_rgb.png', '_depth.png'), cv2.IMREAD_UNCHANGED)
        t0 = time.perf_counter()
        masked = mask_background(image, depth, c['box_xyxy'], c['distance_m'])
        mask_ms.append((time.perf_counter() - t0) * 1000)
        x1, y1, x2, y2 = (int(v) for v in c['box_xyxy'])
        empty_ratio.append(float((depth[y1:y2, x1:x2] == 0).mean()))
        crop_masked = embedding.crop_box(masked, c['box_xyxy'], PADDING)
        cv2.imwrite(str(args.out / 'masked' / Path(c['file']).name), crop_masked, [cv2.IMWRITE_JPEG_QUALITY, 92])
        pairs.append((c, embedding.crop_box(image, c['box_xyxy'], PADDING), crop_masked))
    report = dict(schema_version=1, note=labels.get('labeled_by'), amr_source_sha256=hashes,
                  mask_rule=dict(near_m=NEAR_M, far_m=FAR_M, gray=GRAY, empty_depth='kept'),
                  crops={n: sum(labels['labels'][c['crop_id']] == n for c in items) for n in names + ['unregistered']},
                  mask_ms=dict(mean=st.mean(mask_ms), max=max(mask_ms)),
                  depth_empty_ratio_in_box={lab: st.mean([e for e, c in zip(empty_ratio, items) if labels['labels'][c['crop_id']] == lab])
                                            for lab in ('our_amr', 'unregistered')},
                  conditions={})
    rows_all = []
    with tempfile.TemporaryDirectory() as workdir:
        for model in MODELS:
            embedder = embedding.Embedder(MODELS[model], 'intel:cpu', 2)
            root = Path(workdir) / model
            for name, images in gallery_images.items():
                registry.add_object(root, name, objects[name]['category'], objects[name]['description'], images)
            registry.build_index(root, embedder, PADDING)
            gallery = registry.load_gallery(root, embedder.identity, PADDING)
            for variant, index in (('original', 1), ('masked', 2)):
                rows = []
                for pair in pairs:
                    c = pair[0]
                    vector, _ = embedder.embed([pair[index]])
                    top = gallery.search(vector, top_k=3)[0]
                    rows.append(dict(crop_id=c['crop_id'], file=c['file'], model=model, variant=variant,
                                     label=labels['labels'][c['crop_id']], top1=top[0][0], score=top[0][1],
                                     amr_score=dict(top)['our_amr'] if 'our_amr' in dict(top) else None))
                rows_all += rows
                unreg = [r['score'] for r in rows if r['label'] == 'unregistered']
                pos = [r['score'] for r in rows if r['label'] in names and r['top1'] == r['label']]
                pos_amr = [r['amr_score'] for r in rows if r['label'] == 'our_amr']
                neg_amr = [r['amr_score'] for r in rows if r['label'] == 'unregistered']
                thr = threshold_for(unreg, args.target_fmr)
                entry = dict(threshold_same_session=thr, same_session=summarize(rows, thr, names),
                             auc_our_amr_score=auc(pos_amr, neg_amr),
                             our_amr_score_p50=st.median(pos_amr), unregistered_our_amr_score_p50=st.median(neg_amr),
                             unregistered_top1_p50=st.median(unreg), unregistered_top1_max=max(unreg),
                             correct_registered_p50=st.median(pos) if pos else None)
                if model in old:
                    entry['threshold_1023'] = old[model]['threshold']
                    entry['with_1023_threshold'] = summarize(rows, old[model]['threshold'], names)
                report['conditions'][f'{model}__{variant}'] = entry
    with open(args.out / 'rows.csv', 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows_all[0]))
        writer.writeheader()
        writer.writerows(rows_all)
    (args.out / 'evaluation.json').write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n')
    for key, c in report['conditions'].items():
        s = c['same_session']
        print(key, 'AUC', round(c['auc_our_amr_score'], 3), 'thr', round(c['threshold_same_session'], 3),
              'recall', s['recall'], 'fmr', s['false_match_rate'], 'wrong', s['wrong_name_rate'],
              '| 1023thr', (c.get('with_1023_threshold') or {}).get('recall'), (c.get('with_1023_threshold') or {}).get('false_match_rate'))
    print('mask ms', report['mask_ms'], 'empty', report['depth_empty_ratio_in_box'])


if __name__ == '__main__':
    main()
