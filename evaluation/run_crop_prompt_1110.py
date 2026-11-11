"""2B 물체 분류 질문(NAME_PROMPT)을 고친 후보와 지금 질문을 같은 잘린 사진으로 비교한다(Jetson .venv-edgellm).

자료
- live1110: 11/10 노트북 실시간 시험에서 2B가 실제로 물은 물체 128개(기록 사진과 시각이 같은 것). 정답은 Claude가 모델 답을 가리고 정함
  (results/b2_category_20261110/items_labeled.json, gt 없음 = 판단 불가로 뺌). 질문 글 고치기에 쓴 자료.
- replay1104: 11/04 기록 재생 물체 304개(results/vlm_crop_1104_20261105, 정답 evaluation/crop_1104_labels.py). 고치기에 안 쓴 확인용.
깊이 사실 문장은 두 자료 모두 실제로 물을 때 쓴 것을 그대로 넣는다. 답 제한·모델·설정은 실시간 노드(src/vlm_amr_queries._ask)와 같다.
실행: .venv-edgellm/bin/python evaluation/run_crop_prompt_1110.py --out results/b2_prompt_20261110
"""
import argparse
import base64
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vlm_amr_queries as V
from evaluation import crop_1104_labels as L1104

# 'now'는 시험 당시 질문(11/10 이전). 11/10에 item_parts를 src NAME_PROMPT로 채택했다.
NOW = V.NAME_PROMPT.replace(', including their legs, stands and frames.', '.')
ITEM_NOW = 'item: boxes, pallets, racks, desks, chairs, monitors, machines or anything else placed in the space.'
STRUCT_NOW = 'structure: part of the building, such as a wall, door, pillar or fence.'
ITEM_PARTS = ('item: boxes, pallets, racks, desks, chairs, monitors, machines or anything else placed in the space, '
              'including their legs, stands and frames.')
STRUCT_FIXED = 'structure: part of the building itself, such as a wall, glass wall, door, pillar, stairs or fence.'
assert ITEM_NOW in NOW and STRUCT_NOW in NOW
PROMPTS = {'now': NOW,
           'item_parts': NOW.replace(ITEM_NOW, ITEM_PARTS),
           'struct_fixed': NOW.replace(STRUCT_NOW, STRUCT_FIXED),
           'both': NOW.replace(ITEM_NOW, ITEM_PARTS).replace(STRUCT_NOW, STRUCT_FIXED)}


def live1110():
    folder = ROOT / 'results/b2_category_20261110'
    for x in json.loads((folder / 'items_labeled.json').read_text()):
        if x['gt']:
            yield f"n{x['no']:03d}", folder / 'crops' / x['crop'], x.get('facts'), {x['gt']}, x['cat']


def replay1104():
    folder = ROOT / 'results/vlm_crop_1104_20261105'
    facts = {(r['frame'], n['id']): n.get('facts') for r in json.loads((folder / 'replay_category.json').read_text())['rows']
             for n in r.get('named') or []}
    for i, item in enumerate(json.loads((folder / 'manifest.json').read_text())['items']):
        truth = L1104.truth(i)
        if truth:
            yield f'r{i:03d}', folder / 'crops' / item['crop'], facts.get((item['frame'], item['id'])), truth, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--prompts', default=','.join(PROMPTS))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sets = {'live1110': list(live1110()), 'replay1104': list(replay1104())}
    from experimental.server import LLM, SamplingParams
    model = LLM(model=str(ROOT / 'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    summary = {}
    try:
        for name in a.prompts.split(','):
            template = PROMPTS[name]
            for set_name, items in sets.items():
                rows = []
                for key, path, facts, truth, live in items:
                    uri = 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()
                    calls = []
                    prompt = template.replace('{FACTS}', (facts + '\n') if facts else '')
                    answer = V._ask(model, SamplingParams, calls, 'NAME', uri, prompt, V.NAME_GUIDE)
                    rows.append(dict(key=key, answer=answer, truth=sorted(truth), live=live, ms=calls[0]['inference_ms']))
                ok = sum(r['answer'] in r['truth'] for r in rows)
                said = [r for r in rows if r['answer'] == 'structure']
                real = [r for r in rows if 'structure' in r['truth']]
                s = dict(n=len(rows), correct=ok, structure_said=len(said), structure_said_ok=sum('structure' in r['truth'] for r in said),
                         structure_real=len(real), structure_found=sum(r['answer'] == 'structure' for r in real),
                         vehicle_real=sum('vehicle' in r['truth'] for r in rows),
                         vehicle_found=sum(r['answer'] == 'vehicle' and 'vehicle' in r['truth'] for r in rows))
                if set_name == 'live1110':
                    s['same_as_live'] = sum(r['answer'] == r['live'] for r in rows)
                summary[f'{name}/{set_name}'] = s
                print(name, set_name, s, flush=True)
                (a.out / f'{name}_{set_name}.json').write_text(json.dumps(dict(prompt=template, rows=rows), indent=1), encoding='utf-8')
    finally:
        (a.out / 'summary.json').write_text(json.dumps(dict(prompts=PROMPTS, summary=summary), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
