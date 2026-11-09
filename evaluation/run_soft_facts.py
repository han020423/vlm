"""측정값 문구만 약하게 바꿔 다시 묻는다(Ubuntu-22.04 .venv-awq-host, 개발 PC GPU). 사진, 측정값, 나머지 프롬프트는 이전 시험과 같다.

기존 문구: Measured facts. Trust these and do not re-estimate them:
새 문구: Sensor hints. They can be wrong or incomplete. Use them as hints, and rely on the images for what is happening:
실행: python evaluation/run_soft_facts.py --model models/qwen3vl4b_source_ebb281ec --name 4b --out results/soft_facts_20261106
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import run_fallen_vlm as F, run_hazard_vlm as H, run_real_event_vlm as E
from evaluation.run_real_event_vlm import parse

OLD = 'Measured facts. Trust these and do not re-estimate them:'
NEW = 'Sensor hints. They can be wrong or incomplete. Use them as hints, and rely on the images for what is happening:'
SRC = {'fallen': ROOT / 'results/fallen_gen_20261106', 'hazard': ROOT / 'results/hazard_gen_20261106', 'real': ROOT / 'results/real_event_20261106'}
RAW = {'fallen': ROOT / 'output/warehouse_camera_test_20261106', 'hazard': ROOT / 'output/warehouse_hazards_14_20261106'}


def jobs():
    fallen_yolo = json.loads((SRC['fallen'] / 'yolo.json').read_text(encoding='utf-8'))
    hazard_yolo = json.loads((SRC['hazard'] / 'yolo.json').read_text(encoding='utf-8'))
    for name in F.SCENES:
        for variant in ('yolo', 'unknown'):
            yield 'fallen', name, variant, F.build(name, variant, fallen_yolo)
    for name in H.SCENES:
        yield 'hazard', name, 'facts', H.build(name, 'facts', hazard_yolo)
    for e in json.loads((SRC['real'] / 'events.json').read_text(encoding='utf-8')):
        yield 'real', e['id'], 'facts', E.prompt(e, True)
        yield 'real', e['id'], 'clean', E.prompt_clean(e)


def images(group, name):
    from PIL import Image
    base = Image.open(RAW[group] / f'{name}.png').convert('RGB').resize((512, 384), Image.BOX)
    return [base, base, Image.open(SRC[group] / 'images' / f'{name}.png').convert('RGB')]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    a.out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForImageTextToText.from_pretrained(str(ROOT / a.model), dtype='auto', device_map='cuda')
    processor = AutoProcessor.from_pretrained(str(ROOT / a.model))
    events = {e['id']: e for e in json.loads((SRC['real'] / 'events.json').read_text(encoding='utf-8'))}
    rows = []
    for group, name, variant, text in jobs():
        assert OLD in text
        text = text.replace(OLD, NEW)
        if group == 'real':
            pics = [Image.open(SRC['real'] / 'images' / f'{n}.png').convert('RGB') for n in events[name]['files']]
        else:
            pics = images(group, name)
        content = [{'type': 'image', 'image': p} for p in pics] + [{'type': 'text', 'text': text}]
        enc = processor.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True, tokenize=True,
                                            return_dict=True, return_tensors='pt').to(model.device)
        torch.cuda.synchronize()
        tick = time.time()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=140, do_sample=False)
        torch.cuda.synchronize()
        reply = processor.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)[0]
        obj, status = parse(reply)
        rows.append(dict(group=group, id=name, variant=variant, ms=(time.time() - tick) * 1000, status=status, parsed=obj, raw=reply))
        print(a.name, group, name, variant, status, round(rows[-1]['ms']), flush=True)
    (a.out / f'rows_{a.name}.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
