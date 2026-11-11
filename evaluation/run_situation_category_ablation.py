"""4B 상황 판단에 2B 분류를 넣는 방법을 하나씩 켜서 비교한다(Jetson .venv-edgellm). run_situation_category_replay.py의 후속.

조건(같은 노트북 기록 장면, 같은 사진 3장):
- before: 분류 안 씀.
- hint: 이름 없는 물체에 2B 분류 후보(item·vehicle·person) 힌트만(구조물은 힌트 없음, 빼지 않음).
- drop: 2B가 structure라고 한 물체를 대상·번호에서 빼기만.
- both: hint + drop(11/10 결과).
- struct_hint: 빼지 않고 structure도 '(possibly part of the building)' 후보로 준다 + hint.
- hint_desc: hint에서 item 괄호만 '(possibly a movable object or furniture, not part of the building)'로(11/11).
질문 글과 번호 상자가 같으면 답도 같으므로(온도 0) 이전 결과(--prev rows.json)나 이번 실행에서 이미 물은 답을 다시 쓴다.
실행: .venv-edgellm/bin/python evaluation/run_situation_category_ablation.py --prev results/situation_category_ablation_20261111/rows.json --out results/situation_category_desc_20261111
"""
import argparse
import base64
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import situation as S
from evaluation.run_situation_category_replay import DATA

BASE_HINTS = dict(S.CATEGORY_HINTS)
# 11/10 시험 당시 괄호 말(src가 바뀌어도 같은 비교가 되도록 고정)
HINTS_1110 = {'person': 'possibly a person', 'vehicle': 'possibly a vehicle', 'item': 'possibly an item'}
ITEM_DESC = 'possibly a movable object or furniture, not part of the building'
VARIANTS = {'before': dict(drop=False, hint=False), 'hint': dict(drop=False, hint=True), 'drop': dict(drop=True, hint=False),
            'both': dict(drop=True, hint=True), 'struct_hint': dict(drop=False, hint=True, structure='possibly part of the building'),
            'hint_desc': dict(drop=False, hint=True, hints={'item': ITEM_DESC})}  # 11/11: item 괄호만 2B 정의에 맞춤


def scenes():
    ipc = DATA / 'ipc'
    stamps = sorted(int(p.name.split('_')[0]) for p in (ipc / 'record').glob('*_image.png'))
    objects = {}
    for line in (ipc / 'record/objects.jsonl').open(encoding='utf-8'):
        row = json.loads(line)
        objects[row['stamp_ns']] = row['objects']
    results = []
    for line in (ipc / 'responses.jsonl').open(encoding='utf-8'):
        row = json.loads(line)
        named = (row.get('amr_queries') or {}).get('named') or []
        if named:
            results.append((row['stamp_ns'], named))
    scene = json.loads(next((DATA / 'amr').glob('*_scene.json')).read_text())
    k, scale = scene['camera_k'], scene['image_width'] / 512
    for i in range(2, len(stamps)):
        three, last = stamps[i - 2:i + 1], stamps[i]
        if last not in objects or not all(.8e9 <= b - a <= 1.2e9 for a, b in zip(three, three[1:])):
            continue
        named = [r for r in results if last - 3e9 <= r[0] <= last]
        yield three, S.attach_categories(objects[last], named, last), k, scale


def prompt_for(attached, k, scale, v):
    S.CATEGORY_HINTS = dict(HINTS_1110, **v.get('hints', {}), **({'structure': v['structure']} if v.get('structure') else {}))
    try:
        _, marked = S.pick(attached, drop_structure=v['drop'])
        return marked, S.build_prompt(1.0, marked, k, scale, 'amr', category_hint=v['hint'])
    finally:
        S.CATEGORY_HINTS = BASE_HINTS


def key(stamps, prompt, marked):
    # 사진(장면) + 질문 글 + 번호 상자. 사진만 묻는 글은 장면마다 같으므로 장면 시각을 꼭 넣는다.
    return json.dumps(stamps) + '|' + prompt + '|' + json.dumps([[round(x, 1) for x in o['bbox']] for o in marked])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prev', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cache = {}
    for r in json.loads(a.prev.read_text(encoding='utf-8')):
        # 이전 결과 형식: replay(before·after) 또는 이 스크립트(조건 이름별)
        for side in (v for v in r.values() if isinstance(v, dict) and 'prompt' in v):
            if side.get('answer') is not None or side.get('status') is not None:
                cache[key(r['stamps'], side['prompt'], side['marked'])] = dict(answer=side['answer'], status=side['status'])
    model = None
    rows, asked = [], 0
    try:
        for three, attached, k, scale in scenes():
            row = dict(stamps=three, categories=[o.get('category') for o in attached if o.get('class_id') == 'obstacle'])
            for name, v in VARIANTS.items():
                marked, prompt = prompt_for(attached, k, scale, v)
                ck = key(three, prompt, marked)
                if ck not in cache:
                    if model is None:
                        import cv2
                        import numpy as np
                        from experimental.server import LLM, SamplingParams
                        model = LLM(model=str(ROOT / 'models/qwen3vl4b_int4_awq_128_512'), cache_dir=str(ROOT / 'models/edgellm'),
                                    engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                                    max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
                    raws = [(DATA / f'ipc/record/{s}_image.png').read_bytes() for s in three]
                    if marked:
                        last = cv2.imdecode(np.frombuffer(raws[-1], np.uint8), cv2.IMREAD_COLOR)
                        raws[-1] = cv2.imencode('.png', S.draw_marks(last, marked))[1].tobytes()
                    content = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(r).decode()}} for r in raws]
                    content.append({'type': 'text', 'text': prompt})
                    tick = time.perf_counter()
                    reply = model.chat([{'role': 'user', 'content': content}],
                                       SamplingParams(max_tokens=170, temperature=0, top_k=-1, seed=1, reuse_context=False))
                    answer, state = S.parse(reply.text)
                    cache[ck] = dict(answer=answer, status=(answer or {}).get('status') if state == 'ok' else None,
                                     ms=(time.perf_counter() - tick) * 1000)
                    asked += 1
                row[name] = dict(prompt=prompt, marked=[dict(class_id=o.get('class_id'), category=o.get('category'), bbox=o['bbox'],
                                                             z=o['position'][2]) for o in marked], **cache[ck])
            rows.append(row)
    finally:
        (a.out / 'rows.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding='utf-8')
        print('scenes', len(rows), 'new questions', asked, flush=True)
        for name in VARIANTS:
            changed = [r for r in rows if r[name]['prompt'] != r['before']['prompt'] or r[name]['marked'] != r['before']['marked']]
            print(name, 'abnormal', sum(r[name]['status'] == 'abnormal' for r in rows), 'prompt changed', len(changed),
                  'n->a', sum(r['before']['status'] == 'normal' and r[name]['status'] == 'abnormal' for r in rows),
                  'a->n', sum(r['before']['status'] == 'abnormal' and r[name]['status'] == 'normal' for r in rows), flush=True)


if __name__ == '__main__':
    main()
