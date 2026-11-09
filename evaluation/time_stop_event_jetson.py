"""멈춤 큰 질문의 Jetson 2B 시간을 잰다(.venv-edgellm, 다른 프로그램 없이). 질문은 개발 PC 시험과 같다.

실행: .venv-edgellm/bin/python evaluation/time_stop_event_jetson.py --dir results/stop_event_20261105/video
"""
import argparse
import base64
import json
from pathlib import Path
import statistics as st
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.run_stop_event_vlm import parse, prompt_video


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dir', type=Path, required=True)
    a = ap.parse_args()
    events = json.loads((a.dir / 'events.json').read_text())
    from experimental.server import LLM, SamplingParams
    model = LLM(model=str(ROOT / 'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    rows = []
    try:
        for variant, picks in (('one', events), ('three', events[:6]), ('one_again', events)):
            for e in picks:
                names = e['files'][:3 if variant == 'three' else 1]
                content = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode((a.dir / 'images' / f'{n}.png').read_bytes()).decode()}} for n in names]
                content.append({'type': 'text', 'text': prompt_video(e, len(names))})
                tick = time.perf_counter()
                reply = model.chat([{'role': 'user', 'content': content}],
                                   SamplingParams(max_tokens=160, temperature=0, top_k=-1, seed=1, reuse_context=False))
                ms = (time.perf_counter() - tick) * 1000
                obj, status = parse(reply.text)
                rows.append(dict(id=e['id'], variant=variant, ms=ms, prompt_tokens=reply.prompt_tokens, output_tokens=len(reply.token_ids),
                                 finish=reply.finish_reason, status=status, parsed=obj, raw=reply.text))
                print(variant, e['id'], status, reply.finish_reason, round(ms), len(reply.token_ids), flush=True)
    finally:
        model.close()
    (a.dir / 'rows_jetson_2b.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding='utf-8')
    for v in ('one', 'three', 'one_again'):
        x = sorted(r['ms'] for r in rows if r['variant'] == v)
        tok = st.median(r['output_tokens'] for r in rows if r['variant'] == v)
        print(v, len(x), '중앙', round(x[len(x) // 2]), '최대', round(x[-1]), '답 토큰', tok)


if __name__ == '__main__':
    main()
