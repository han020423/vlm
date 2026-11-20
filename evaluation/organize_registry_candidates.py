"""build_registry_candidates.py 결과(index.json)를 등록 사진(DB)에 넣을 수 있는 모양으로 폴더별로 정리한다.

- 폴더: Claude 1차 분류(사용자 확인 전) 묶음마다 하나. 사진은 박스 둘레 --pad 여유로 자른 원본 화소(512 기록 사진 기준) JPEG.
- meta.json: 사진마다 원래 번호·원본 프레임·잘린 사진 안 박스(xyxy)·점수·거리·실시간 이름. 갤러리 형식(사진 + 박스)으로 바로 옮길 수 있다.
- 보기.jpg: 폴더마다 잘린 사진만 같은 크기 칸에 번호와 함께 늘어놓은 확인판.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
r = lambda a, b: list(range(a, b + 1))
# Claude 1차 분류(사진만 보고 판단, 사용자 확인 전). results/registry_candidates_20261117/README.md와 같음.
GROUPS = {
    # 11/17 사용자: 1~4 분류 맞음, 낮은 AMR과 프레임 로봇을 our_amr 하나로 합친다.
    '1_our_amr': [84, 86, 87, 92, 95, 104, 107, 111, 112, 115, 118, 161, 168, 169, 173, 174, 179, 182, 183, 185, 186, 189, 190, 194],
    '3_black_chair': [1, 6, 7, 8, 9, 10, 14, 15, 17, 20, 25, 26, 27, 38],
    '4_kiosk': [45, 50, 52, 59, 62, 63, 67, 68, 69, 70, 71, 73, 78, 79],
    # 11/17 사용자: 키오스크 날개(옆판)만 조금 보이는 사진은 뺀다.
    '9_제외_키오스크날개만': [57, 58, 65, 75, 77, 80],
    '5_헷갈리는물체_책상탁자': [2, 3, 4, 5, 12, 13, 22, 31, 32, 39, 43, 76, 101, 114, 116],
    '6_헷갈리는물체_다른의자': [19, 29, 33, 35, 40, 99, 108, 163, 175, 176, 180],
    '7_헷갈리는물체_기타': [18, 34, 36, 37, 41, 42, 47, 51, 53, 54, 60, 61, 72, 83, 91, 96, 105, 106, 109],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('candidates', type=Path)
    ap.add_argument('--pad', type=float, default=0.25)
    a = ap.parse_args()
    index = {int(k): v for k, v in json.loads((a.candidates / 'index.json').read_text(encoding='utf-8')).items()}
    out = a.candidates / 'db_ready'
    used = set()
    font = ImageFont.truetype(FONT, 18)
    groups = dict(GROUPS)
    groups['8_판단못함'] = [n for n in sorted(index) if n not in {x for v in GROUPS.values() for x in v}]
    for group, numbers in groups.items():
        folder = out / group
        folder.mkdir(parents=True, exist_ok=True)
        meta, tiles = [], []
        for n in numbers:
            it = index[n]
            used.add(n)
            im = cv2.imread(str(ROOT / it['frame']))
            x1, y1, x2, y2 = it['box']
            px, py = (x2 - x1) * a.pad, (y2 - y1) * a.pad
            cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
            cx2, cy2 = min(im.shape[1], int(np.ceil(x2 + px))), min(im.shape[0], int(np.ceil(y2 + py)))
            crop = im[cy1:cy2, cx1:cx2]
            name = f'{n:03d}.jpg'
            cv2.imwrite(str(folder / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            meta.append(dict(file=name, no=n, box=[round(x1 - cx1, 1), round(y1 - cy1, 1), round(x2 - cx1, 1), round(y2 - cy1, 1)],
                             live_name=it['cls'], score=it['score'], distance_m=it['distance_m'], frame=it['frame'], frame_box=it['box']))
            # 확인판 칸: 잘린 사진을 220×220 안에 비율 유지로 넣고 번호
            k = 220 / max(crop.shape[:2])
            view = cv2.resize(crop, (max(1, int(crop.shape[1] * k)), max(1, int(crop.shape[0] * k))), interpolation=cv2.INTER_LINEAR)
            tile = np.full((250, 230, 3), 245, np.uint8)
            oy, ox = (220 - view.shape[0]) // 2 + 5, (230 - view.shape[1]) // 2
            tile[oy:oy + view.shape[0], ox:ox + view.shape[1]] = view
            p = Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
            dist = f"{it['distance_m']:.1f}m" if it['distance_m'] is not None else ''
            ImageDraw.Draw(p).text((6, 226), f'#{n}   {dist}', font=font, fill=(0, 0, 0))
            tiles.append(np.array(p)[:, :, ::-1])
        (folder / 'meta.json').write_text(json.dumps(dict(group=group, pad=a.pad, photos=meta), ensure_ascii=False, indent=1), encoding='utf-8')
        while len(tiles) % 6:
            tiles.append(np.full((250, 230, 3), 255, np.uint8))
        grid = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
        cv2.imwrite(str(out / f'보기_{group}.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(group, len(numbers))


if __name__ == '__main__':
    main()
