"""AIHub 로봇 시점 영상의 사용자 확인 막힘 장면에서 멈춤 사건 자료를 만든다(WSL .venv-awq-host).

정답 프레임 시각 s에서 s, s+3, s+6초를 질문용으로, s+15, s+30초를 expected 정답 확인용으로 뽑는다. 폭 512로 줄인다.
motion은 s와 s+6 사이 평균 밝기 차이다. 값이 크면 영상 속 로봇이 움직이는 중이다.
실행: python evaluation/stop_event_video.py --out results/stop_event_20261105/video
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/video_binary_holdout_20261015'
OFFSETS = (0, 3, 6, 15, 30)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    (a.out / 'images').mkdir(parents=True, exist_ok=True)
    notes = json.loads((DATA / 'annotations_user_review_20261016.json').read_text(encoding='utf-8'))['images']
    video = cv2.VideoCapture(str(ROOT / 'data/videos/S_I_050_Video.mp4'))
    fps = video.get(cv2.CAP_PROP_FPS)
    total = video.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    events = []
    for n in notes:
        if n['expected_states']['path'] == 'clear':
            continue
        files, gray = [], []
        for off in OFFSETS:
            t = n['seconds'] + off
            if t >= total:
                break
            video.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
            ok, frame = video.read()
            if not ok:
                break
            small = cv2.resize(frame, (512, round(frame.shape[0] * 512 / frame.shape[1])), interpolation=cv2.INTER_AREA)
            name = f"v{n['number']:02d}_{off:02d}"
            cv2.imwrite(str(a.out / 'images' / f'{name}.png'), small)
            files.append(name)
            gray.append(cv2.cvtColor(cv2.resize(small, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float32))
        if len(files) < 3:
            continue
        events.append(dict(id=f"v{n['number']:02d}", seconds=n['seconds'], files=files, gap_s=3, motion=round(float(np.abs(gray[0] - gray[2]).mean()), 1),
                           people=n['expected_states']['people'], equipment=n['expected_states']['equipment']))
    (a.out / 'events.json').write_text(json.dumps(events, indent=1), encoding='utf-8')
    print(fps, total, len(events), [(e['id'], e['motion']) for e in events])


if __name__ == '__main__':
    main()
