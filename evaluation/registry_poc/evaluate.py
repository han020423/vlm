"""등록 물체 검색 PoC 평가: 모델·전처리 조건별로 같은 갤러리·같은 crop을 비교하고 기준값을 정한다.

입력: make_review.py 폴더의 crops.json과 사용자가 확정한 labels.json.
- labels.sessions: 세션별 용도 gallery / calibration / test
- labels.labels: crop별 정답 (등록 이름 / unregistered / ignore)
갤러리: gallery 세션에서 정답이 등록 이름인 crop의 원본 프레임 + 박스를 amr registry.add_object로 등록하고
amr registry.build_index로 색인한다(실제 등록 도구와 같은 JPEG 재저장·crop·전처리·검색).
기준값: calibration 세션의 unregistered crop 1위 유사도에서 목표 오매칭률(--target-fmr) 이하가 되는 최소값.
test 세션에는 그 기준값을 그대로 적용해 확인만 한다(시험 세트로 기준값을 고치지 않음).

실행(WSL): python3 evaluate.py --review <폴더> --objects objects.json --out <결과 폴더>
  [--override dinov2_small:interpolation=linear] 처럼 한 조건에 한 항목만 바꾼 변형을 추가할 수 있다.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import statistics as st
import tempfile

import cv2
import numpy as np

import amr_bridge

ROOT = Path(__file__).resolve().parents[2]
MODELS = {'mobileclip2_s0': ROOT / 'models/embedding_poc/mobileclip2_s0',
          'dinov2_small': ROOT / 'models/embedding_poc/dinov2_small'}
PADDING = 0.1


def variant_dir(base, overrides, workdir):
    """embedding.json 한 항목만 바꾼 모델 폴더(모델 파일은 복사)."""
    if not overrides:
        return base
    target = Path(workdir) / (base.name + '__' + '_'.join(f'{k}-{v}' for k, v in overrides.items()))
    shutil.copytree(base, target)
    spec = json.loads((target / 'embedding.json').read_text())
    for key, value in overrides.items():
        if key not in spec:
            raise SystemExit(f'embedding.json에 없는 항목: {key}')
        spec[key] = type(spec[key])(value) if not isinstance(spec[key], list) else json.loads(value)
    (target / 'embedding.json').write_text(json.dumps(spec, indent=1))
    return target


def threshold_for(scores, target_fmr):
    """unregistered 1위 점수 중 기준값 이상 비율이 target_fmr 이하가 되는 최소 기준값."""
    ordered = sorted(scores, reverse=True)
    allowed = int(np.floor(target_fmr * len(ordered)))
    # 상위 allowed개까지만 기준값 이상이 되도록 그다음 점수보다 아주 조금 크게 둔다.
    return float(np.nextafter(np.float32(ordered[allowed]), np.float32(np.inf))) if allowed < len(ordered) else -1.0


def summarize(rows, threshold, names):
    reg = [r for r in rows if r['label'] in names]
    unreg = [r for r in rows if r['label'] == 'unregistered']
    def rate(n, d):
        return round(n / d, 4) if d else None
    correct = sum(r['top1'] == r['label'] and r['score'] >= threshold for r in reg)
    wrong = sum(r['top1'] != r['label'] and r['score'] >= threshold for r in reg)
    false_match = sum(r['score'] >= threshold for r in unreg)
    return dict(registered=len(reg), unregistered=len(unreg),
                recall=rate(correct, len(reg)), wrong_name_rate=rate(wrong, len(reg)),
                miss_rate=rate(len(reg) - correct - wrong, len(reg)), false_match_rate=rate(false_match, len(unreg)),
                top1_name_accuracy_no_threshold=rate(sum(r['top1'] == r['label'] for r in reg), len(reg)),
                per_object={n: dict(n=sum(r['label'] == n for r in reg),
                                    recall=rate(sum(r['label'] == n and r['top1'] == n and r['score'] >= threshold for r in reg),
                                                sum(r['label'] == n for r in reg))) for n in names})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--objects', type=Path, required=True, help='{"이름": {"category": ..., "description": ...}}')
    parser.add_argument('--gallery-photos', type=Path,
                        help='make_photo_boxes.py의 photo_boxes.json. 주면 gallery 세션 대신 이 사진들로 등록한다(핸드폰 등록 조건)')
    parser.add_argument('--models', nargs='+', default=list(MODELS))
    parser.add_argument('--override', nargs='*', default=[], help='모델:항목=값 (한 변형에 한 항목)')
    parser.add_argument('--target-fmr', type=float, default=0.01)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    embedding, registry, source_hashes = amr_bridge.load()
    crops = {c['crop_id']: c for c in json.loads((args.review / 'crops.json').read_text())}
    labels = json.loads((args.review / 'labels.json').read_text())
    objects = json.loads(args.objects.read_text())
    names, split = labels['names'], labels['sessions']
    if set(names) != set(objects):
        raise SystemExit(f'objects.json 이름이 labels.json과 다릅니다: {sorted(objects)} / {names}')
    gallery_images = {n: [] for n in names}
    evaluate_ids = {'calibration': [], 'test': []}
    for crop_id, label in labels['labels'].items():
        crop = crops[crop_id]
        role = split[crop['session']]
        if label == 'ignore':
            continue
        if role == 'gallery':
            if label in names:
                gallery_images[label].append((crop['rgb'], crop['box_xyxy']))
        elif label in names or label == 'unregistered':
            evaluate_ids[role].append(crop_id)
    if args.gallery_photos:
        gallery_images = {n: [] for n in names}
        for photo in json.loads(args.gallery_photos.read_text())['photos']:
            if photo['name'] in gallery_images:
                gallery_images[photo['name']].append((photo['source'], photo['box']))
    missing = [n for n, images in gallery_images.items() if not images]
    if missing:
        raise SystemExit(f'gallery 세션에 등록 사진이 없는 물체: {missing}')
    conditions = [(m, {}) for m in args.models]
    for item in args.override:
        model, assignment = item.split(':', 1)
        key, value = assignment.split('=', 1)
        conditions.append((model, {key: value}))
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(schema_version=1, amr_source_sha256=source_hashes, target_fmr=args.target_fmr, crop_padding=PADDING,
                  gallery_source=str(args.gallery_photos) if args.gallery_photos else 'gallery sessions',
                  gallery={n: len(v) for n, v in gallery_images.items()},
                  calibration_crops=len(evaluate_ids['calibration']), test_crops=len(evaluate_ids['test']), conditions={})
    with tempfile.TemporaryDirectory() as workdir:
        for model, overrides in conditions:
            key = model + ''.join(f'__{k}={v}' for k, v in overrides.items())
            embedder = embedding.Embedder(variant_dir(MODELS[model], overrides, workdir), 'intel:cpu', args.threads)
            root = Path(workdir) / ('registry_' + key.replace('=', '-'))
            for name, images in gallery_images.items():
                registry.add_object(root, name, objects[name]['category'], objects[name]['description'], images)
            registry.build_index(root, embedder, PADDING)
            gallery = registry.load_gallery(root, embedder.identity, PADDING)
            rows = {}
            for role, ids in evaluate_ids.items():
                rows[role] = []
                for crop_id in ids:
                    crop = crops[crop_id]
                    image = cv2.imread(crop['rgb'], cv2.IMREAD_COLOR)
                    vector, _ = embedder.embed([embedding.crop_box(image, crop['box_xyxy'], PADDING)])
                    top = gallery.search(vector, top_k=3)[0]
                    rows[role].append(dict(crop_id=crop_id, role=role, label=labels['labels'][crop_id],
                                           top1=top[0][0], score=top[0][1], top3=top))
            unreg_scores = [r['score'] for r in rows['calibration'] if r['label'] == 'unregistered']
            if not unreg_scores:
                raise SystemExit('calibration 세션에 unregistered crop이 없어 기준값을 정할 수 없습니다.')
            threshold = threshold_for(unreg_scores, args.target_fmr)
            reg_scores = [r['score'] for r in rows['calibration'] if r['label'] in names and r['top1'] == r['label']]
            report['conditions'][key] = dict(
                embedding_label=embedder.label, overrides=overrides, threshold=threshold,
                calibration=summarize(rows['calibration'], threshold, names),
                test=summarize(rows['test'], threshold, names) if rows['test'] else None,
                calibration_scores=dict(unregistered_p50=st.median(unreg_scores), unregistered_max=max(unreg_scores),
                                        correct_registered_p50=st.median(reg_scores) if reg_scores else None,
                                        correct_registered_min=min(reg_scores) if reg_scores else None))
            with open(args.out / f'rows_{key.replace("=", "-")}.csv', 'w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['crop_id', 'role', 'label', 'top1', 'score', 'top3'])
                writer.writeheader()
                for role_rows in rows.values():
                    for r in role_rows:
                        writer.writerow(dict(r, top3=json.dumps(r['top3'])))
    (args.out / 'evaluation.json').write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n')
    for key, c in report['conditions'].items():
        print(key, 'thr', round(c['threshold'], 4), 'calib', {k: c['calibration'][k] for k in ('recall', 'false_match_rate', 'wrong_name_rate')},
              'test', {k: c['test'][k] for k in ('recall', 'false_match_rate', 'wrong_name_rate')} if c['test'] else None)


if __name__ == '__main__':
    main()
