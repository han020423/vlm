"""목록 밖 위험 생성 사진 27장(output/warehouse_unlisted_27_20261109)을 Jetson 4B 상황 판단으로 묻는다(.venv-edgellm).

실행 노드(scripts/jetson_situation.py)가 물체 결과 없이 묻는 것과 같은 글(src.situation.build_prompt, 사진만)이다.
생성 사진은 한 장이라 같은 사진(512×384)을 3장으로 넣는다. 정답: u·d01~d04·d06 abnormal, n·d05 normal(u09·u10·u14 사람 행동 위험은 사용자 판단으로 normal, 따로 센다).
실행: PYTHONPATH=.cache/video/python .venv-edgellm/bin/python evaluation/run_unlisted_jetson.py --out results/unlisted_20261109
"""
import argparse
import base64
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import situation

SRC = ROOT / 'output/warehouse_unlisted_27_20261109'


def expected(name):
    return 'normal' if name.startswith(('n', 'd05', 'u09', 'u10', 'u14')) else 'abnormal'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model', default='models/qwen3vl4b_int4_awq_128_512')
    ap.add_argument('--status', choices=('general', 'amr', 'amr_pass'), default='general')
    ap.add_argument('--name', default='4b', help='결과 파일 이름의 모델 표시')
    a = ap.parse_args()
    from PIL import Image
    from experimental.server import LLM, SamplingParams
    a.out.mkdir(parents=True, exist_ok=True)
    model = LLM(model=str((ROOT / a.model).resolve()), cache_dir=str((ROOT / 'models/edgellm').resolve()),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    prompt = situation.build_prompt(1.0, [], status=a.status)
    rows = []
    try:
        for path in sorted(SRC.glob('*.png')):
            buf = io.BytesIO()
            Image.open(path).convert('RGB').resize((512, 384), Image.BOX).save(buf, 'PNG')
            uri = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
            content = [{'type': 'image_url', 'image_url': {'url': uri}}] * 3 + [{'type': 'text', 'text': prompt}]
            tick = time.perf_counter()
            reply = model.chat([{'role': 'user', 'content': content}],
                               SamplingParams(max_tokens=170, temperature=0, top_k=-1, seed=1, reuse_context=False))
            answer, state = situation.parse(reply.text)
            rows.append(dict(id=path.stem, expected=expected(path.stem), status=(answer or {}).get('status'), parse=state,
                             answer=answer, raw=reply.text, ms=(time.perf_counter() - tick) * 1000))
            print(path.stem, rows[-1]['expected'], rows[-1]['status'], (answer or {}).get('situation'), round(rows[-1]['ms']), flush=True)
    finally:
        model.close()
    (a.out / f'rows_{a.name}_{a.status}.json').write_text(json.dumps(dict(prompt=prompt, rows=rows), indent=1, ensure_ascii=False), encoding='utf-8')
    print('correct', sum(r['status'] == r['expected'] for r in rows), '/', len(rows))


if __name__ == '__main__':
    main()
