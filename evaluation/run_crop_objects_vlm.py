"""잘라낸 물체 사진마다 VLM에 "무엇인가"를 따로 묻는다(Jetson .venv-edgellm).

문구: v1 B1(src.vlm_amr_queries.B1)에서 위치 문구만 "이 사진 가운데"로 바꿈. 답은 영어 소문자 명사 한 단어(B1과 같은 제한).
사진: crop_objects_prepare.py가 만든 PNG를 그대로 보낸다(크기 변경 없음).
실행: .venv-edgellm/bin/python evaluation/run_crop_objects_vlm.py --dir results/vlm_crop_objects_20261102
"""
import argparse
import base64
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vlm_amr_queries as V

CROP_B1 = """Look at the object in the center of this image.
What is it? Answer with ONE common English noun.
Use only visible evidence. No other words."""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dir', type=Path, required=True)
    args = ap.parse_args()
    manifest = json.loads((args.dir / 'manifest.json').read_text())
    from experimental.server import LLM, SamplingParams
    model = LLM(model=str(ROOT / 'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    by_frame = defaultdict(list)
    for item in manifest['items']:
        by_frame[item['frame']].append(item)
    rows, frame_ms = [], []
    try:
        for frame in sorted(by_frame):
            tick_frame = time.perf_counter()
            for item in by_frame[frame]:
                png = (args.dir / 'crops' / item['crop']).read_bytes()
                uri = 'data:image/png;base64,' + base64.b64encode(png).decode()
                calls = []
                answer = V._ask(model, SamplingParams, calls, 'CROP_B1', uri, CROP_B1, V.GUIDES['B1'])
                rows.append(dict(item, answer=answer, ms=calls[0]['inference_ms'], prompt_tokens=calls[0]['prompt_tokens'],
                                 crop_sha256=hashlib.sha256(png).hexdigest()))
                print(item['crop'], answer, round(calls[0]['inference_ms']), flush=True)
            frame_ms.append(dict(frame=frame, crops=len(by_frame[frame]), ms=(time.perf_counter() - tick_frame) * 1000))
    finally:
        model.close()
    out = dict(prompt=CROP_B1, prompt_sha256=hashlib.sha256(CROP_B1.encode()).hexdigest(), guide=V.GUIDES['B1'],
               rows=rows, frames=frame_ms)
    (args.dir / 'vlm.json').write_text(json.dumps(out, indent=1))
    print('done', len(rows))


if __name__ == '__main__':
    main()
