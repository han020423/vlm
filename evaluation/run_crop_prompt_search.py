"""물체 종류 질문 개선 시험(Jetson .venv-edgellm). 후보마다 선택지 순서 그대로(forward)와 뒤집기(reverse)로 묻는다.

--items: score_crop_prompt_search.py prepare가 만든 자료(dev 또는 holdout), --variants: 돌릴 후보 이름, 이미 있는 결과는 건너뛴다.
실행: .venv-edgellm/bin/python evaluation/run_crop_prompt_search.py --items results/vlm_crop_kind_20261105/dev.json --out results/vlm_crop_kind_20261105/dev --variants L K
"""
import argparse
import base64
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vlm_amr_queries as V
from evaluation.run_crop_objects_vlm_choice import CROP_B, word_list
from evaluation.run_crop_kind_vlm import KINDS

KIND_WORDS = tuple(KINDS)
HEAD = 'Look at the object in the center of this image.\n'
TAIL = 'Use only visible evidence. No other words.'


def facts_line(facts):
    return (facts + '\n') if facts else ''


def lines(order):
    return '\n'.join(f'{w}: {KINDS[w]}' for w in order)


def kind(order, facts):
    return f'{HEAD}What kind of thing is it? Choose ONE word:\n{lines(order)}\n{facts_line(facts)}{TAIL}'


def echo(order, facts):
    return f'{HEAD}What kind of thing is it? Choose ONE word:\n{lines(order)}\n{facts_line(facts)}Use only visible evidence.\nWhat kind of thing is it? Answer with ONE word.'


def short(order, facts):
    return f'{HEAD}What kind of thing is it? Choose ONE word from this list:\n{", ".join(order)}.\n{facts_line(facts)}{TAIL}'


RULES = {'person': 'If it is a person or part of a person, answer person.',
         'vehicle': 'If it is a robot, forklift, cart or other wheeled transport, answer vehicle.',
         'structure': 'If it is part of the building, such as a wall, door, pillar or fence, answer structure.',
         'item': 'If it is something placed in the space, such as boxes, pallets, racks, furniture or machines, answer item.'}


def rule(order, facts):
    text = '\n'.join(RULES[w] for w in order if w != 'other')
    return f'{HEAD}{text}\nOtherwise answer other.\n{facts_line(facts)}{TAIL}'


def word(order, facts):
    return CROP_B.replace('{WORDS}', ', '.join(order)).replace('{FACTS}', facts_line(facts))


PERSON = 'person includes parts of a person such as legs, arms, hands or clothing. '
GROUPS = {'people': ('person',), 'transport': ('robot',), 'goods': ('box', 'shelf', 'desk', 'chair', 'monitor', 'plant', 'cable'),
          'building': ('pillar', 'wall', 'door'), 'unclear': ('other', 'unknown')}


def word_person(order, facts):
    return word(order, facts).replace('robot means', PERSON + 'robot means')


def word_echo(order, facts):
    return word(order, facts).replace(TAIL, 'Use only visible evidence.\nWhat is it? Answer with ONE word from the list.')


def word_forced(order, facts):
    return word(order, facts).replace(' other means a recognizable object that is not in the list. unknown means it cannot be identified.', '')


def word_group(order, facts):
    names = sorted(GROUPS, key=lambda g: min(order.index(w) for w in GROUPS[g]))
    text = '\n'.join(f"{g}:{', '.join(w for w in order if w in GROUPS[g])}" for g in names)
    return word(order, facts).replace(', '.join(order) + '.', text).replace('Choose ONE word from this list', 'Choose ONE word from these groups')


PROTO = {'person': 'a person or part of a person, such as legs, arms, hands or clothing.',
         'robot': 'a robot, forklift, cart or other wheeled transport.',
         'box': 'anything placed in the space, such as boxes, pallets, racks, furniture or machines.',
         'wall': 'part of the building, such as a wall, door, pillar or fence.',
         'other': 'anything else.'}


PROTO2 = {**PROTO, 'box': 'boxes, pallets, racks, desks, chairs, monitors, machines or anything else placed in the space.'}


def proto2(order, facts):
    return proto(order, facts).replace(PROTO['box'], PROTO2['box'])


CAT = {'person': 'a person or part of a person, such as legs, arms, hands or clothing.',
       'vehicle': 'a low wheeled mobile robot (AMR), forklift, cart or other wheeled transport.',
       'item': 'boxes, pallets, racks, desks, chairs, monitors, machines or anything else placed in the space.',
       'structure': 'part of the building, such as a wall, door, pillar or fence.',
       'object': 'boxes, pallets, racks, desks, chairs, monitors, machines or anything else placed in the space.',
       'building': 'part of the building, such as a wall, door, pillar or fence.',
       'other': 'anything else.'}


def cat_lines(order):
    return '\n'.join(f'{w}: {CAT[w]}' for w in order)


def cat(order, facts):
    return f'{HEAD}What kind of thing is it? Choose ONE word:\n{cat_lines(order)}\n{facts_line(facts)}{TAIL}'


def cat_with(**changes):
    defs = {**CAT, **changes}
    return lambda order, facts: HEAD + 'What kind of thing is it? Choose ONE word:\n' + '\n'.join(f'{w}: {defs[w]}' for w in order) + f'\n{facts_line(facts)}{TAIL}'


def head(make, text):
    return lambda order, facts: make(order, facts).replace(HEAD, text)


def cat_chain(order, facts):
    return f'{HEAD}Name it with ONE common noun, then choose its kind:\n{cat_lines(order)}\n{facts_line(facts)}Use only visible evidence. Answer as noun: kind'


def chain_guide(order):
    return ('regex', '[a-z]{2,10}: (' + '|'.join(order) + ')')


def proto(order, facts):
    text = '\n'.join(f'{w}: {PROTO[w]}' for w in order)
    return f'{HEAD}What kind of thing is it? Choose ONE word:\n{text}\n{facts_line(facts)}{TAIL}'


FOUR = ('person', 'vehicle', 'item', 'structure')
VEH2 = 'a mobile robot (AMR), forklift, cart or other machine on wheels.'
L_WORDS = word_list('BCR')
L_FORCED = tuple(w for w in L_WORDS if w not in ('other', 'unknown'))
ROBOT = 'robot means a low wheeled mobile robot (AMR).'


def word_pf(order, facts):
    return word_person(order, facts).replace(' other means a recognizable object that is not in the list. unknown means it cannot be identified.', '')


def word_pf_body(order, facts):
    return word_pf(order, facts).replace(' or clothing', '').replace('legs, arms, hands', 'legs, arms or hands')


def word_pf_low(order, facts):
    return word_pf(order, facts).replace('robot means a mobile robot (AMR).', ROBOT)


VARIANTS = {'L': (word, L_WORDS),
            'L_person': (word_person, L_WORDS),
            'L_echo': (word_echo, L_WORDS),
            'L_group': (word_group, L_WORDS),
            'L_noother': (word_forced, tuple(w for w in L_WORDS if w not in ('other', 'unknown'))),
            'L_rack': (word, L_WORDS + ('rack', 'pallet')),
            'L_pf': (word_pf, L_FORCED),
            'L_pf_body': (word_pf_body, L_FORCED),
            'L_pf_low': (word_pf_low, L_FORCED),
            'P': (proto, tuple(w for w in PROTO if w != 'other')),
            'P_other': (proto, tuple(PROTO)),
            'C_def': (cat, ('person', 'vehicle', 'item', 'structure')),
            'C_name': (cat, ('person', 'vehicle', 'object', 'building')),
            'C_other': (cat, ('person', 'vehicle', 'item', 'structure', 'other')),
            'C_chain': (cat_chain, ('person', 'vehicle', 'item', 'structure'), dict(guide=chain_guide)),
            'D_veh': (cat_with(vehicle='a robot, forklift, cart or other wheeled transport.'), FOUR),
            'D_veh2': (cat_with(vehicle='a mobile robot (AMR), forklift, cart or other machine on wheels.'), FOUR),
            'D_item': (cat_with(item='boxes, pallets, racks, desks, chairs, machines or anything else placed in the space.'), FOUR),
            'D_bias1': (cat, FOUR, dict(bias={'vehicle': 1.0})),
            'D_bias2': (cat, FOUR, dict(bias={'vehicle': 2.0})),
            'E_b05': (cat_with(vehicle=VEH2), FOUR, dict(bias={'vehicle': .5})),
            'E_b10': (cat_with(vehicle=VEH2), FOUR, dict(bias={'vehicle': 1.0})),
            'E_other': (cat_with(vehicle=VEH2), FOUR + ('other',)),
            'E_first': (cat_with(vehicle=VEH2), ('vehicle', 'person', 'item', 'structure')),
            'E_body': (cat_with(vehicle=VEH2, person='a whole person or any visible body part, such as legs, arms, hands or clothing.'), FOUR),
            'V_blur': (head(cat_with(vehicle=VEH2), 'Look at the sharp, unblurred object in this image.\n'), FOUR),
            'V_red': (head(cat_with(vehicle=VEH2), 'Look at the object inside the red box in this image.\n'), FOUR),
            'P2': (proto2, tuple(w for w in PROTO if w != 'other')),
            'P2_other': (proto2, tuple(PROTO)),
            'M_low': (word_pf_low, tuple(w for w in L_FORCED if w != 'monitor')),
            'M_body': (word_pf_body, tuple(w for w in L_FORCED if w != 'monitor')),
            'K': (kind, KIND_WORDS),
            'K_echo': (echo, KIND_WORDS),
            'K_short': (short, KIND_WORDS),
            'K_noother': (kind, tuple(w for w in KIND_WORDS if w != 'other')),
            'K_rule': (rule, KIND_WORDS)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--items', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--variants', nargs='+', required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    items = json.loads(a.items.read_text())
    from experimental.server import LLM, SamplingParams
    model = LLM(model=str(ROOT / 'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    try:
        for name in a.variants:
            make, words, *rest = VARIANTS[name]
            extra = rest[0] if rest else {}
            for direction, order in (('forward', words), ('reverse', words[::-1])):
                path = a.out / f'{name}_{direction}.json'
                if path.exists():
                    continue
                guide, rows = extra.get('guide', lambda o: ('regex', '(' + '|'.join(o) + ')'))(order), []
                for it in items:
                    uri = 'data:image/png;base64,' + base64.b64encode((ROOT / it['path']).read_bytes()).decode()
                    calls = []
                    answer = V._ask(model, SamplingParams, calls, 'KIND', uri, make(order, it['facts']), guide, extra.get('bias'))
                    rows.append(dict(key=it['key'], answer=answer, ms=calls[0]['inference_ms']))
                path.write_text(json.dumps(dict(prompt=make(order, None), rows=rows), indent=0))
                print(name, direction, 'done', len(rows), flush=True)
    finally:
        model.close()


if __name__ == '__main__':
    main()
