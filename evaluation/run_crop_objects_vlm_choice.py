"""잘라낸 물체 사진 VLM 질문 개선 시험(Jetson .venv-edgellm): B 정해진 목록에서 고르기, BC 목록 + 깊이 사실 한 줄.

기존(run_crop_objects_vlm.py, 자유 명사 한 단어)과 같은 잘라낸 사진·같은 모델로, 바꾸는 것은 질문 글과 답 제한뿐이다.
- B : 목록 단어 중 하나만 답하게 한다(정규식 제한).
- BC: B 글에 crop_objects_facts.py가 만든 깊이 사실 한 줄을 더한다(사실이 없는 사진은 B와 같다).
- BCR: BC에서 목록의 cart, forklift, pallet만 뺀다(운반장비 쏠림 확인).
실행: .venv-edgellm/bin/python evaluation/run_crop_objects_vlm_choice.py --dir results/vlm_crop_objects_20261102 --variant B|BC|BCR
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vlm_amr_queries as V

WORDS = ('person', 'robot', 'forklift', 'cart', 'pallet', 'box', 'shelf', 'pillar', 'wall', 'door',
         'desk', 'chair', 'monitor', 'plant', 'cable', 'other', 'unknown')
REMOVED = ('cart', 'forklift', 'pallet')
CROP_B = """Look at the object in the center of this image.
What is it? Choose ONE word from this list:
{WORDS}.
robot means a mobile robot (AMR). other means a recognizable object that is not in the list. unknown means it cannot be identified.
{FACTS}Use only visible evidence. No other words."""


def word_list(variant):
    return tuple(w for w in WORDS if variant != 'BCR' or w not in REMOVED)


def prompt(words, facts_text):
    return CROP_B.replace('{WORDS}', ', '.join(words)).replace('{FACTS}', (facts_text + '\n') if facts_text else '')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dir', type=Path, required=True)
    ap.add_argument('--variant', choices=('B', 'BC', 'BCR'), required=True)
    args = ap.parse_args()
    manifest = json.loads((args.dir / 'manifest.json').read_text())
    facts = json.loads((args.dir / 'facts.json').read_text()) if args.variant != 'B' else {}
    words = word_list(args.variant)
    guide = ('regex', '(' + '|'.join(words) + ')')
    from experimental.server import LLM, SamplingParams
    model = LLM(model=str(ROOT / 'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    rows = []
    try:
        for item in manifest['items']:
            png = (args.dir / 'crops' / item['crop']).read_bytes()
            uri = 'data:image/png;base64,' + base64.b64encode(png).decode()
            text = prompt(words, (facts.get(item['crop']) or {}).get('text'))
            calls = []
            answer = V._ask(model, SamplingParams, calls, 'CROP_' + args.variant, uri, text, guide)
            rows.append(dict(item, answer=answer, ms=calls[0]['inference_ms'], prompt_tokens=calls[0]['prompt_tokens'],
                             prompt_sha256=hashlib.sha256(text.encode()).hexdigest()))
            print(item['crop'], answer, round(calls[0]['inference_ms']), flush=True)
    finally:
        model.close()
    out = dict(variant=args.variant, prompt=CROP_B, words=words, guide=guide, rows=rows)
    (args.dir / f'vlm_{args.variant}.json').write_text(json.dumps(out, indent=1))
    print('done', len(rows))


if __name__ == '__main__':
    main()
