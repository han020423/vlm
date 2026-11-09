"""110장 FastSAM 잘라낸 물체로 이름 목록 비교(Jetson .venv-edgellm). 깊이가 없어 깊이 사실 없이 묻는다. 바꾸는 것은 목록과 뜻풀이뿐이다.

OFFICE: 시험 당시 vlm_path 목록(BCR), WAREHOUSE: 창고 목록.
실행: .venv-edgellm/bin/python evaluation/run_crop_110_vlm.py --dir results/vlm_crop_110_20261105
"""
import argparse
import base64
import json
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vlm_amr_queries as V
from evaluation.crop_110_labels import LABELS
from evaluation.run_crop_objects_vlm_choice import prompt, word_list

WAREHOUSE = ('person', 'robot', 'cart', 'box', 'pallet', 'drum', 'bag', 'bin', 'rack', 'pillar', 'wall', 'door', 'barrier', 'machine', 'other', 'unknown')
WAREHOUSE_PROMPT = """Look at the object in the center of this image.
What is it? Choose ONE word from this list:
""" + ', '.join(WAREHOUSE) + """.
robot means a mobile robot (AMR). cart means a wheeled cart, roll container or hand truck.
barrier means a guard rail, fence or bollard. machine means fixed equipment such as a conveyor.
other means a recognizable object that is not in the list. unknown means it cannot be identified.
Use only visible evidence. No other words."""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dir', type=Path, required=True)
    a = ap.parse_args()
    items = json.loads((a.dir / 'selected.json').read_text())
    variants = {'office': (prompt(word_list('BCR'), None), ('regex', '(' + '|'.join(word_list('BCR')) + ')')),
                'warehouse': (WAREHOUSE_PROMPT, ('regex', '(' + '|'.join(WAREHOUSE) + ')'))}
    from experimental.server import LLM, SamplingParams
    model = LLM(model=str(ROOT / 'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    out = {}
    try:
        for name, (prompt, guide) in variants.items():
            rows = []
            for n in sorted(LABELS):
                uri = 'data:image/png;base64,' + base64.b64encode((a.dir / 'crops' / items[n]['crop']).read_bytes()).decode()
                calls = []
                word = V._ask(model, SamplingParams, calls, 'NAME', uri, prompt, guide)
                rows.append(dict(n=n, crop=items[n]['crop'], answer=word, ms=calls[0]['inference_ms']))
            out[name] = dict(prompt=prompt, ms_median=st.median(r['ms'] for r in rows), rows=rows)
            print(name, 'done', flush=True)
    finally:
        model.close()
    (a.dir / 'vlm_lists.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
