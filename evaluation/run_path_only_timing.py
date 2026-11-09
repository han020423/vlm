"""Jetson: vlm_path(경로 질문 하나)의 속도와 답을 기록 사진으로 잰다(.venv-edgellm). 비교용으로 3질문 시간도 함께 잴 수 있다.

--session: 전송과 같은 512px PNG 폴더(시스템 python3의 src.fast_state.encode_file로 미리 만든다. 가상환경에서는 cv2가 충돌한다).
실행: .venv-edgellm/bin/python evaluation/run_path_only_timing.py --session <PNG 폴더> --out <json>
"""
import argparse
import base64
import collections
import glob
import json
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vlm_amr_queries as V


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    from experimental.server import LLM, SamplingParams
    model = LLM(model=str(ROOT / 'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    rows = []
    try:
        for f in sorted(glob.glob(str(a.session / '*.png'))):
            uri = 'data:image/png;base64,' + base64.b64encode(Path(f).read_bytes()).decode()
            entry, calls = V.infer_path(model, SamplingParams, uri)
            rows.append(dict(file=Path(f).name, path=entry['path'], ms=calls[0]['inference_ms'], prompt_tokens=calls[0]['prompt_tokens']))
    finally:
        model.close()
    ms = sorted(r['ms'] for r in rows[1:])
    out = dict(n=len(rows), ms_p50=ms[len(ms) // 2], ms_p95=ms[int(.95 * (len(ms) - 1))], ms_mean=st.mean(ms), answers=dict(collections.Counter(r['path'] for r in rows)), rows=rows)
    a.out.write_text(json.dumps(out, indent=0))
    print({k: v for k, v in out.items() if k != 'rows'})


if __name__ == '__main__':
    main()
