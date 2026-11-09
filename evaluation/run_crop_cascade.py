"""카테고리 답을 두 번째 질문으로 확인하는 시험(Jetson .venv-edgellm). 모든 물체에 ROBOT, PERSON 질문을 묻고 저장해 규칙은 채점할 때 정한다.

실행: .venv-edgellm/bin/python evaluation/run_crop_cascade.py --items results/vlm_crop_kind_20261105/dev.json --out results/vlm_crop_kind_20261105/dev/cascade.json
"""
import argparse
import base64
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vlm_amr_queries as V

QUESTIONS = {'robot': 'Is it a wheeled mobile robot (AMR), forklift or cart?',
             'person': 'Is it a person or part of a person, such as legs, arms, hands or clothing?'}
PROMPT = 'Look at the object in the center of this image.\n{Q}\n{FACTS}Use only visible evidence. Answer yes or no.'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--items', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    items = json.loads(a.items.read_text())
    from experimental.server import LLM, SamplingParams
    model = LLM(model=str(ROOT / 'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    rows = []
    try:
        for it in items:
            uri = 'data:image/png;base64,' + base64.b64encode((ROOT / it['path']).read_bytes()).decode()
            row = dict(key=it['key'])
            for name, question in QUESTIONS.items():
                text = PROMPT.replace('{Q}', question).replace('{FACTS}', (it['facts'] + '\n') if it['facts'] else '')
                calls = []
                row[name] = V._ask(model, SamplingParams, calls, 'KIND', uri, text, ('regex', '(yes|no)'))
                row[name + '_ms'] = calls[0]['inference_ms']
            rows.append(row)
    finally:
        model.close()
    a.out.write_text(json.dumps(rows, indent=0))
    print('done', len(rows))


if __name__ == '__main__':
    main()
