"""상황 분석 프롬프트 끝에 status(normal/abnormal)를 더해 전체 자료에 묻는다(Ubuntu-22.04 .venv-awq-host, 개발 PC GPU).

자료: 쓰러짐 10, 위험 14, 실제 기록 25, 110장. 조건: photo(사진만), hints(참고 측정값 또는 탐지 결과 포함).
측정값 문구는 Sensor hints 판을 쓴다. 결과는 한 줄씩 rows_<모델>.jsonl에 쌓인다.
--no-blocked: 이상 목록에서 막힌 길을 뺀다. 막힘은 AMR 정지 시간으로 알리고, status는 위험만 본다(11/09).
실행: python evaluation/run_status_vlm.py --model models/qwen3vl4b_source_ebb281ec --name 4b --out results/status_20261106
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import run_fallen_vlm as F, run_hazard_vlm as H, run_real_event_vlm as E, run_situation_110 as S
from evaluation.run_real_event_vlm import parse

OLD = 'Measured facts. Trust these and do not re-estimate them:'
NEW = 'Sensor hints. They can be wrong or incomplete. Use them as hints, and rely on the images for what is happening:'
STEP = """4. expected: clears_soon, stays or unknown.
5. status: abnormal only if the image shows a problem a person should check now: a person lying or collapsed, spilled goods or liquid, a stack or shelf load about to fall, smoke or fire, a blocked or closed way, or something clearly unusual. Otherwise answer normal. People working, vehicles moving, stored goods and racks are normal.
"""
JSON_OLD = '"expected":"<one value>"}'
JSON_NEW = '"expected":"<one value>","status":"normal or abnormal"}'
SRC = {'fallen': ROOT / 'results/fallen_gen_20261106', 'hazard': ROOT / 'results/hazard_gen_20261106', 'real': ROOT / 'results/real_event_20261106'}
RAW = {'fallen': ROOT / 'output/warehouse_camera_test_20261106', 'hazard': ROOT / 'output/warehouse_hazards_14_20261106'}


BLOCKED = ' a blocked or closed way,'
# 11/09 범용 기준: 목록 대신 원칙(다침·망가짐·앞길 막힘)과 일반 신호, 예시는 전체 목록이 아님, 자기 설명과 판단을 잇는다.
STEP_GENERAL = """4. expected: clears_soon, stays or unknown.
5. status: compare the scene with normal work here. Answer abnormal if a person should check it now: something could hurt a person or damage goods or equipment, or the way ahead is blocked or closed. Look for anything fallen, dropped, broken, spilled, leaking, tilted, burning or smoking, a person who looks hurt, stuck or in danger, or something left or set up across the way ahead, such as cones, barriers, a parked vehicle or goods. Examples: a person lying on the floor, goods scattered on the floor, a puddle or leak, a leaning stack, smoke, a barrier across the aisle. These are examples, not a full list. If your see or implication describes such a thing, answer abnormal. Otherwise answer normal. People working or walking past, vehicles moving through, and goods stored on racks or pallets beside the way are normal.
"""


# 11/09 범용 기준에서 막힘을 빼 위험만 status로 보고, 막힘은 6번 way 칸으로 따로 묻는다(안전용 차단막도 막힘).
STEP_WAY = """4. expected: clears_soon, stays or unknown.
5. status: compare the scene with normal work here. Answer abnormal if something could hurt a person or damage goods or equipment, and a person should check it now. Look for anything fallen, dropped, broken, spilled, leaking, tilted, burning or smoking, or a person who looks hurt, stuck or in danger. Examples: a person lying on the floor, goods scattered on the floor, a puddle or leak, a leaning stack, smoke. These are examples, not a full list. If your see or implication describes such a thing, answer abnormal. Otherwise answer normal. People working or walking past, vehicles moving through, and goods stored on racks or pallets beside the way are normal.
6. way: blocked if something stands, lies or is set up across the way ahead so the robot cannot pass, even if it was placed there on purpose for safety, such as cones, a barrier, a closed door, a parked vehicle or goods left on the floor. open if the way ahead is free, or if people or vehicles are only passing through.
"""
JSON_WAY = '"expected":"<one value>","status":"normal or abnormal","way":"open or blocked"}'


# 11/09 way 판단을 사진에 칠한 진행 통로(초록) 기준으로 묻는다(evaluation/corridor_prepare.py).
WAY_LINE = STEP_WAY[STEP_WAY.index('6. way:'):]
STEP_CORRIDOR = STEP_WAY.replace(WAY_LINE, """6. way: the green area drawn on the floor is the robot's travel path, about 1.5 m wide and up to about 4 m ahead. blocked if something stands, lies or is set up on or across the green path so the robot cannot pass, even if it was placed there on purpose for safety, such as cones, a barrier, a closed door, a parked vehicle or goods left on the floor. open if the green path is free, if things are only beside it, or if people or vehicles are only passing through.
""")


def change(text, blocked=True, general=False, way=False, corridor=False):
    step = STEP_CORRIDOR if corridor else STEP_WAY if way else STEP_GENERAL if general else STEP if blocked else STEP.replace(BLOCKED, '')
    way = way or corridor
    text = text.replace(OLD, NEW).replace('4. expected: clears_soon, stays or unknown.\n', step)
    assert '5. status:' in text and JSON_OLD in text
    return text.replace(JSON_OLD, JSON_WAY if way else JSON_NEW)


def jobs():
    fallen_yolo = json.loads((SRC['fallen'] / 'yolo.json').read_text(encoding='utf-8'))
    hazard_yolo = json.loads((SRC['hazard'] / 'yolo.json').read_text(encoding='utf-8'))
    for name in F.SCENES:
        yield 'fallen', name, 'photo', F.build(name, 'photo', fallen_yolo)
        yield 'fallen', name, 'hints', F.build(name, 'yolo', fallen_yolo)
    for name in H.SCENES:
        yield 'hazard', name, 'photo', H.build(name, 'photo', hazard_yolo)
        yield 'hazard', name, 'hints', H.build(name, 'facts', hazard_yolo)
    for e in json.loads((SRC['real'] / 'events.json').read_text(encoding='utf-8')):
        yield 'real', e['id'], 'photo', E.prompt(e, False)
        yield 'real', e['id'], 'hints', E.prompt_clean(e)
    found = S.detections()
    for it in S.items():
        yield '110', it['id'], 'photo', S.PROMPT
        yield '110', it['id'], 'hints', S.with_yolo(S.PROMPT, found[it['id']])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--no-blocked', action='store_true')
    a = ap.parse_args()
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    a.out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForImageTextToText.from_pretrained(str(ROOT / a.model), dtype='auto', device_map='cuda')
    processor = AutoProcessor.from_pretrained(str(ROOT / a.model))
    events = {e['id']: e for e in json.loads((SRC['real'] / 'events.json').read_text(encoding='utf-8'))}
    paths = {i['id']: i['path'] for i in S.items()}
    path = a.out / f'rows_{a.name}.jsonl'
    done = {(r['group'], r['id'], r['variant']) for r in map(json.loads, path.open(encoding='utf-8'))} if path.exists() else set()
    with path.open('a', encoding='utf-8') as log:
        for group, name, variant, text in jobs():
            if (group, name, variant) in done:
                continue
            if group == 'real':
                pics = [Image.open(SRC['real'] / 'images' / f'{n}.png').convert('RGB') for n in events[name]['files']]
            elif group == '110':
                img = Image.open(paths[name]).convert('RGB')
                pics = [img.resize((512, round(img.height * 512 / img.width)), Image.BOX)]
            else:
                base = Image.open(RAW[group] / f'{name}.png').convert('RGB').resize((512, 384), Image.BOX)
                pics = [base, base, Image.open(SRC[group] / 'images' / f'{name}.png').convert('RGB')]
            content = [{'type': 'image', 'image': p} for p in pics] + [{'type': 'text', 'text': change(text, not a.no_blocked)}]
            enc = processor.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True, tokenize=True,
                                                return_dict=True, return_tensors='pt').to(model.device)
            torch.cuda.synchronize()
            tick = time.time()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=170, do_sample=False)
            torch.cuda.synchronize()
            reply = processor.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)[0]
            obj, status = parse(reply)
            log.write(json.dumps(dict(group=group, id=name, variant=variant, ms=(time.time() - tick) * 1000, status=status, parsed=obj, raw=reply), ensure_ascii=False) + '\n')
            log.flush()


if __name__ == '__main__':
    main()
