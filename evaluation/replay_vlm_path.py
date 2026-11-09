"""Jetson: vlm_path 실제 코드(src.vlm_amr_queries.infer_path)로 저장 기록을 재생해 프레임당 시간과 이름을 얻는다.

--frames: 전송과 같은 512px PNG 폴더, --core: check_objects_core 결과(물체 박스·이름·거리), --session: 바닥 평면용 scene.json 폴더.
실제 프로그램처럼 PYTHONPATH=.cache/video/python 으로 실행한다(cv2·numpy 버전).
실행: PYTHONPATH=.cache/video/python .venv-edgellm/bin/python evaluation/replay_vlm_path.py --frames <폴더> --core <json> --session <폴더> --out <json>
"""
import argparse
import base64
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vlm_amr_queries as V
from evaluation.floor_from_scene import floor_message


def objects_of(frame):
    out = []
    for o in frame['objects']:
        x1, y1, x2, y2 = o['box']
        out.append(dict(id=o['id'], class_id=f"registered:{o['name']}" if o.get('name') else 'obstacle', score=o.get('score') or 1.0,
                        bbox=[(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], position=[0., 0., o['distance_m']]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--frames', type=Path, required=True)
    ap.add_argument('--core', type=Path, required=True)
    ap.add_argument('--session', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--rounds', type=int, default=1, help='같은 사진을 몇 바퀴 돌지(엔진 캐시 오류 확인용)')
    a = ap.parse_args()
    import cv2
    import numpy as np
    from experimental.server import LLM, SamplingParams
    core = {c['frame']: c for c in json.loads(a.core.read_text())['frames']}
    scenes = sorted(a.session.glob('*_scene.json'))
    files = sorted(a.frames.glob('*.png'))
    if len(files) != len(core):  # 일부 프레임만 저장된 폴더는 파일 이름(f012.png)의 번호로 맞춘다
        core = [core[int(f.stem[1:])] for f in files]
    else:
        core = [core[k] for k in sorted(core)]
    model = LLM(model=str(ROOT / 'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    rows = []
    try:
        for round_index, (f, c) in ((r, pair) for r in range(a.rounds) for pair in zip(files, core)):
            raw = f.read_bytes()
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            uri = 'data:image/png;base64,' + base64.b64encode(raw).decode()
            floor = floor_message(json.loads(scenes[c['frame']].read_text()))
            tick = time.perf_counter()
            try:
                entry, calls = V.infer_path(model, SamplingParams, uri, frame, objects_of(c), 'ok', floor)
            except RuntimeError as error:
                rows.append(dict(frame=c['frame'], round=round_index, error=str(error)[-70:]))
                continue
            rows.append(dict(frame=c['frame'], round=round_index, path=entry['path'], named=entry['named'], total_ms=(time.perf_counter() - tick) * 1000,
                             call_ms=[x['inference_ms'] for x in calls]))
    finally:
        model.close()
    a.out.write_text(json.dumps(dict(rows=rows), indent=0))
    print('done', len(rows))


if __name__ == '__main__':
    main()
