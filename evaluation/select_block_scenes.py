"""amr 기록에서 막힘 분석(대형 VLM 비교)용 시험 장면을 모은다(WSL).

장면은 사람이 기록 사진을 보고 고른 목록(PICKS)이다. 각 항목: (기록 폴더, 정렬 순번, 메모).
원본 rgb·depth·scene.json을 복사만 한다(수정 없음). 정답은 별도 파일(사용자 확인).
실행: python3 evaluation/select_block_scenes.py --out data/block_scenes_20261029
"""
import argparse
import glob
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
H = os.path.expanduser('~')
L1, L2 = f'{H}/laptop_records/20261028_131214_1fbe3595', f'{H}/laptop_records/20261028_143024_1d7e823d'
R = f'{H}/amr_vision_records'
# (폴더, 정렬 순번, 메모). 노트북 기록은 카메라를 손으로 든 높이(약 0.36m), 사무실 기록은 AMR 높이(약 0.25m).
PICKS = [
    (L1, 4, '사람이 바로 앞'), (L1, 8, '사람이 바로 앞'),
    (L1, 34, '상자 더미'), (L1, 36, '상자 더미'), (L1, 38, '상자 더미 + 오른쪽 짐'), (L1, 40, '상자·짐'), (L1, 44, '상자·짐'),
    (L1, 46, '상자 + 화분'), (L1, 48, '상자 + 화분'), (L1, 52, '상자 + 화분'), (L1, 54, '화분 가까이'),
    (L1, 56, '큰 상자 바로 앞'), (L1, 60, '큰 상자 바로 앞'),
    (L1, 64, '화분 + 사람'), (L1, 66, '화분 + 사람'), (L1, 68, '상자 + 사람'), (L1, 70, '사람 다리 바로 앞'),
    (L1, 72, '계단'), (L1, 80, '계단'), (L1, 90, '계단'), (L1, 94, '화분 앞'),
    (L1, 30, '문 쪽 좁은 통로'), (L1, 32, '벽·문'),
    (L1, 0, '열린 로비'), (L1, 16, '열린 로비'), (L1, 20, '열린 로비'), (L1, 24, '열린 로비'), (L1, 28, '열린 통로'),
    (L2, 70, 'AMR·탁자 앞'), (L2, 72, 'AMR·탁자 앞'), (L2, 86, 'AMR 앞'), (L2, 92, 'AMR + 상자'), (L2, 94, 'AMR + 상자'),
    (L2, 96, '상자 앞'), (L2, 98, '상자 가까이'), (L2, 102, '상자 + 사람'), (L2, 106, '책상·사람'), (L2, 108, '책상·사람·AMR'),
    (L2, 0, '열린 로비'), (L2, 12, '열린 로비'), (L2, 28, '열린 로비'), (L2, 40, '열린 로비'), (L2, 54, '열린 로비'),
    (L2, 62, '열린 로비'), (L2, 66, '열린 로비'), (L2, 80, '열린 통로 + 먼 짐'),
]


def office(session, which):
    """사무실 기록은 사람이 고른 시각(정렬 순번)을 그대로 쓴다."""
    return (f'{R}/{session}', which)


PICKS += [
    (*office('20261022_143554_944ec9a4', 2), '사람이 팔 벌려 막음'), (*office('20261022_143554_944ec9a4', 6), '사람 둘이 앞'),
    (*office('20261026_161336_255a3214', 7), '사람 다리 바로 앞'),
    (*office('20261022_161505_ed07f1de', 0), '노란 격자판 바닥'), (*office('20261023_114250_81273f98', 25), '노란 격자판 + 의자'),
    (*office('20261026_134847_47044c75', 20), '노란 격자판'),
    (*office('20261026_140156_89a93166', 10), '문 사이 열린 통로'), (*office('20261026_145614_3df53a81', 100), '문 사이 열린 통로'),
    (*office('20261022_151344_19492fbf', 10), '문 사이 열린 통로'), (*office('20261026_172636_308cab13', 30), '문 사이 + 사람 멀리'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    if out.exists():
        raise SystemExit(f'이미 있습니다: {out}')
    (out / 'frames').mkdir(parents=True)
    items = []
    for i, (folder, idx, note) in enumerate(PICKS):
        files = sorted(glob.glob(folder + '/*_scene.json'))
        scene = files[min(idx, len(files) - 1)]
        name = f'b{i:02d}'
        for suffix in ('_scene.json', '_rgb.png', '_depth.png'):
            src = scene.replace('_scene.json', suffix)
            if os.path.exists(src):
                shutil.copyfile(src, out / 'frames' / (name + suffix))
        items.append(dict(id=name, source=scene, session=os.path.basename(folder), index=idx, note=note,
                          camera='laptop_handheld' if 'laptop_records' in folder else 'amr_mount'))
    (out / 'manifest.json').write_text(json.dumps(dict(created='2026-10-29', purpose='막힘 분석 대형 VLM 비교(2B·4B·8B)',
                                                       items=items), ensure_ascii=False, indent=1), encoding='utf-8')
    print(len(items), 'items')


if __name__ == '__main__':
    main()
