"""잘라낸 물체를 다섯 종류로 묻는 시험(Jetson .venv-edgellm). 바꾸는 것은 질문과 답 제한뿐이고, 모델·사진은 이전 시험과 같다.

기준: 건물의 일부면 structure, 공간에 놓인 것이면 item. objects: 10/30 물체 466개(깊이 사실 있음), crop110: 110장 물체 92개(깊이 사실 없음).
forward는 선택지를 person부터, reverse는 뒤집어 묻는다. 결과: --out/kind_<자료>_<순서>.json
실행: .venv-edgellm/bin/python evaluation/run_crop_kind_vlm.py --objects results/vlm_crop_objects_20261102 --crop110 results/vlm_crop_110_20261105 --out results/vlm_crop_kind_20261105
"""
import argparse
import base64
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vlm_amr_queries as V
from evaluation.crop_110_labels import LABELS

KINDS = {'person': 'a person or part of a person.',
         'vehicle': 'a robot, forklift, cart or other wheeled transport.',
         'item': 'something placed in the space, such as boxes, pallets, racks, furniture or machines.',
         'structure': 'part of the building, such as a wall, door, pillar or fence.',
         'other': 'anything else, or it cannot be identified.'}
KIND_PROMPT = """Look at the object in the center of this image.
What kind of thing is it? Choose ONE word:
{LINES}
{FACTS}Use only visible evidence. No other words."""


def prompt(order, facts_text):
    lines = '\n'.join(f'{w}: {KINDS[w]}' for w in order)
    return KIND_PROMPT.replace('{LINES}', lines).replace('{FACTS}', (facts_text + '\n') if facts_text else '')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--objects', type=Path, required=True)
    ap.add_argument('--crop110', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    facts = json.loads((a.objects / 'facts.json').read_text())
    selected = json.loads((a.crop110 / 'selected.json').read_text())
    sets = {'objects': [(a.objects / 'crops' / i['crop'], i['crop'], (facts.get(i['crop']) or {}).get('text'))
                        for i in json.loads((a.objects / 'manifest.json').read_text())['items']],
            'crop110': [(a.crop110 / 'crops' / selected[n]['crop'], selected[n]['crop'], None) for n in sorted(LABELS)]}
    from experimental.server import LLM, SamplingParams
    model = LLM(model=str(ROOT / 'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    forward = tuple(KINDS)
    try:
        for name, order in (('forward', forward), ('reverse', forward[::-1])):
            guide = ('regex', '(' + '|'.join(order) + ')')
            for set_name, items in sets.items():
                rows = []
                for path, crop, facts_text in items:
                    uri = 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()
                    calls = []
                    answer = V._ask(model, SamplingParams, calls, 'KIND', uri, prompt(order, facts_text), guide)
                    rows.append(dict(crop=crop, answer=answer, ms=calls[0]['inference_ms'], prompt_tokens=calls[0]['prompt_tokens']))
                (a.out / f'kind_{set_name}_{name}.json').write_text(json.dumps(dict(order=order, prompt=prompt(order, None), rows=rows), indent=1))
                print(set_name, name, 'done', len(rows), flush=True)
    finally:
        model.close()


if __name__ == '__main__':
    main()
