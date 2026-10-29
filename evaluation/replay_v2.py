"""실시간 v2 코드(src.vlm_amr_queries.infer_v2)로 저장 프레임을 다시 돌려, 평가(MIXXB) 답과 같은지 본다(Jetson).

프레임 폴더: frames.json(512px PNG 파일명) + floor_msgs.json(파일명 → amr floor_plane 형식 메시지).
실행: .venv-edgellm/bin/python evaluation/replay_v2.py --frames <폴더> --margins <MIXXB가 든 margins.json> --out <rows.json>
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--margins', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--variant', default='MIXXBO', help='비교할 평가 안(광학 좌표 평면으로 그린 MIXXBO가 실시간과 같은 조건)')
    args = parser.parse_args()
    import cv2
    import numpy as np
    from experimental.server import LLM, SamplingParams
    frames = json.loads((args.frames / 'frames.json').read_text())
    floors = json.loads((args.frames / 'floor_msgs.json').read_text())
    ref = {r['file']: r['answer'] for r in json.loads(args.margins.read_text()) if r['variant'] == args.variant}
    model = LLM(model=str(ROOT / 'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    rows = []
    try:
        for f in frames:
            raw = (args.frames / f['file']).read_bytes()
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            uri = 'data:image/png;base64,' + base64.b64encode(raw).decode()
            tick = time.perf_counter()
            entry, calls = V.infer_v2(model, SamplingParams, uri, frame, floors[f['file']])
            p = entry['person_in_path']
            rows.append(dict(file=f['file'], p=p.get('in_path'), ref=ref.get(f['file']), path=entry['path'],
                             ms=(time.perf_counter() - tick) * 1000, calls=[(c['query'], c['inference_ms']) for c in calls]))
    finally:
        model.close()
    args.out.write_text(json.dumps(rows, indent=1))
    same = sum(r['p'] == r['ref'] for r in rows)
    print('same as evaluation', args.variant, same, '/', len(rows), 'frame ms mean', round(sum(r['ms'] for r in rows) / len(rows)))


if __name__ == '__main__':
    main()
