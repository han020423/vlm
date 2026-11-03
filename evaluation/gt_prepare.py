"""물체 박스 정답 만들기 준비: 기록마다 고르게 프레임을 골라, 좌표 눈금과 후보 박스(amr·v5)를 그린 그림을 만든다(WSL python3).

후보 박스는 정답 위치를 읽기 쉽게 하려는 참고용이다. 정답에는 후보에 없는 물체도 넣는다.
실행: python3 evaluation/gt_prepare.py --records ~/amr_vision_records data/laptop_live_20261030/amr_vision_records --v5 results/sam_depth_objects_20261102/v5 --out results/gt_objects_20261103
"""
import argparse
import glob
import json
import os
import shutil

import cv2

SESSIONS = [('1026a', '20261026_094004_8fd6cec1', '1026a_amr5'), ('1026b', '20261026_145614_3df53a81', '1026b_amr5'),
            ('1030', '20261030_134018_c69164ca', '1030_amr5')]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--records', required=True, nargs='+', help='기록 폴더(여러 개면 세션이 있는 곳을 씀)')
    ap.add_argument('--v5', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--per-session', type=int, default=20)
    ap.add_argument('--select', choices=('even', 'diverse'), default='even',
                    help='even: 고르게, diverse: 장면이 바뀐 프레임만 남긴 뒤 고르게(정지 구간 반복 방지)')
    ap.add_argument('--sessions', nargs='+', help='태그만 처리(예: 1026b 1030)')
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, 'grid'), exist_ok=True)
    os.makedirs(os.path.join(args.out, 'rgb'), exist_ok=True)
    picked = []
    for tag, session, v5 in SESSIONS:
        if args.sessions and tag not in args.sessions:
            continue
        root = next(r for r in map(os.path.expanduser, args.records) if os.path.isdir(os.path.join(r, session)))
        scenes = sorted(glob.glob(os.path.join(root, session, '*_scene.json')))
        v5_frames = {f['frame']: f for f in json.load(open(os.path.join(args.v5, v5, 'frames.json')))}
        n = len(scenes)
        if args.select == 'even':
            idx = [round(i * (n - 1) / (args.per_session - 1)) for i in range(args.per_session)]
        else:
            import numpy as np
            thumbs = np.stack([cv2.resize(cv2.imread(f.replace('_scene.json', '_rgb.png'), cv2.IMREAD_GRAYSCALE), (32, 24),
                                          interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for f in scenes])
            # 직전에 남긴 프레임과 충분히 다를 때만 남긴 뒤(정지 구간 반복 제거), 그중에서 고르게 고른다.
            keys = []
            for t in (24, 20, 16, 12, 8, 4):
                keys = [0]
                for k in range(1, n):
                    if np.abs(thumbs[k] - thumbs[keys[-1]]).mean() > t:
                        keys.append(k)
                if len(keys) >= args.per_session:
                    break
            m = len(keys)
            idx = sorted({keys[round(i * (m - 1) / (args.per_session - 1))] for i in range(args.per_session)})
            print(tag, 'keyframes', m, 'threshold', t)
            idx.sort()
        for k in idx:
            scene = json.load(open(scenes[k]))
            rgb = scenes[k].replace('_scene.json', '_rgb.png')
            name = f'{tag}_{k:03d}'
            shutil.copyfile(rgb, os.path.join(args.out, 'rgb', name + '.png'))
            im = cv2.imread(rgb)
            h, w = im.shape[:2]
            for x in range(0, w, 40):
                cv2.line(im, (x, 0), (x, h), (0, 255, 255) if x % 160 == 0 else (0, 140, 140), 1)
                cv2.putText(im, str(x), (x + 2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 255), 1)
            for y in range(0, h, 40):
                cv2.line(im, (0, y), (w, y), (0, 255, 255) if y % 160 == 0 else (0, 140, 140), 1)
                cv2.putText(im, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 255), 1)
            cands = []
            for d in scene.get('detections', []):
                cands.append(('amr', d['id'] + ':' + d['class_id'].replace('registered:', 'R:'), d['box_xyxy'], (d.get('position_xyz') or [0, 0, None])[2]))
            for i, o in enumerate(v5_frames.get(k, {}).get('objects', [])):
                cands.append(('v5', f"{o['source'][0]}{i}", o['box'], o.get('distance_m')))
            for src, label, b, z in cands:
                col = (0, 200, 0) if src == 'amr' else (255, 120, 0)
                x1, y1, x2, y2 = (int(round(v)) for v in b)
                cv2.rectangle(im, (x1, y1), (x2, y2), col, 1)
                cv2.putText(im, label + (f' {z:.1f}m' if z else ''), (x1 + 2, max(10, y2 - 3) if src == 'v5' else y1 + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
            cv2.putText(im, name, (w - 110, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.imwrite(os.path.join(args.out, 'grid', name + '.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
            picked.append(dict(name=name, session=session, frame=k, stamp_ns=scene['stamp_ns'], rgb=f'rgb/{name}.png',
                               candidates=[dict(source=s, label=l, box=[round(v, 1) for v in b], z=z) for s, l, b, z in cands]))
    path = os.path.join(args.out, 'frames.json')
    old = json.load(open(path))['frames'] if os.path.exists(path) else []
    keep = [f for f in old if f['name'].split('_')[0] not in {p['name'].split('_')[0] for p in picked}]
    json.dump(dict(sessions=SESSIONS, select=args.select, frames=keep + picked), open(path, 'w'), indent=1)
    print(len(picked))


if __name__ == '__main__':
    main()
