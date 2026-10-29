"""객체탐지 학습 데이터(AIHub 제외)에서 VLM 추가 시험용 40장을 고른다(WSL).

- addverb(바닥 가까운 로봇 카메라, 640x640 저장본) 24장: 카메라 4대 × 6장, 카메라별 촬영 시각을 고르게 나눠 선택
- LOCO(물류 창고) 16장: 확정 110장(old50)과 같은 사진(SHA-256)은 제외하고 번호 순서를 고르게 나눠 선택
원본은 복사만 하고 수정하지 않는다. 512px 축소는 평가 실행 때 기존 path512_v2와 같은 opencv_area로 한다.
실행: python3 evaluation/select_det_extra40.py --out data/det_extra40_20261027
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
DET = Path('/mnt/c/Users/RND-001/prj/amr_detection/data/processed')
ADDVERB = DET / 'final_five_no_pallet_addverb_full/seed_v1/images'
LOCO = DET / 'final_five_class/loco_all_5593_pool_v1/images'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def even(items, n):
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)] if len(items) >= n else list(items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = ROOT / args.out if not args.out.is_absolute() else args.out
    if out.exists():
        raise SystemExit(f'이미 있습니다: {out}')
    (out / 'images').mkdir(parents=True)
    known = set()
    for ann in ('data/evaluation50_states_confirmed_20261014/annotations_user_review_20261016.json',
                'data/video_binary_holdout_20261015/annotations_user_review_20261016.json'):
        known |= {r['image_sha256'] for r in json.loads((ROOT / ann).read_text(encoding='utf-8'))['images']}
    picked = []
    # addverb 파일명: <해시>_<번호>_<촬영시각ns>_camera<N>_png_jpg.rf.<id>.jpg. 같은 시각의 증강 사본은 하나만 쓴다.
    by_cam = {}
    for p in sorted(ADDVERB.iterdir()):
        parts = p.name.split('_')
        cam = next((x for x in parts if x.startswith('camera')), None)
        if cam is None or len(parts) < 3 or not parts[2].isdigit():
            continue
        by_cam.setdefault(cam, {}).setdefault(int(parts[2]), p)
    for cam in sorted(by_cam):
        frames = [by_cam[cam][t] for t in sorted(by_cam[cam])]
        picked += [('addverb', cam, p) for p in even(frames, 6)]
    loco = [p for p in sorted(LOCO.iterdir()) if p.suffix.lower() in ('.jpg', '.png')]
    loco_pick = []
    for p in even(loco, 24):
        if len(loco_pick) < 16 and sha(p) not in known:
            loco_pick.append(p)
    picked += [('loco', None, p) for p in loco_pick]
    images = []
    for i, (source, cam, p) in enumerate(picked, 1):
        digest = sha(p)
        if digest in known:
            continue
        name = f'{i:02d}_{source}{"_" + cam if cam else ""}{p.suffix.lower()}'
        shutil.copyfile(p, out / 'images' / name)
        images.append(dict(number=i, file='images/' + name, source=source, camera=cam, original=str(p), image_sha256=digest))
    doc = dict(created='2026-10-27', purpose='VLM v1 A1(경로)·C1(바닥 위험물) 추가 시험. 110장과 별도 묶음.',
               selection=__doc__.strip().split('\n')[2:4], approved_for_evaluation=False,
               labels='사용자가 확인 페이지에서 고른 값만 정답으로 쓴다(labels_det_extra40.json).', images=images)
    (out / 'manifest.json').write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    print(len(images), {s: sum(x['source'] == s for x in images) for s in ('addverb', 'loco')})


if __name__ == '__main__':
    main()
