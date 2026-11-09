"""AI 생성 위험 장면 14장 시험(Ubuntu-22.04 .venv-awq-host, 개발 PC GPU). 프롬프트는 실제 기록 시험과 같다.

photo: 사진만, facts: 깊이와 탐지로 실제 잡힐 값만 준다. 바닥 액체나 연기처럼 깊이에 안 잡히는 장면은 대상 없음으로 준다.
사진 1장을 3번 넣고, 대상이 있으면 끝 장에 번호를 그린다. 박스와 측정값은 사람이 사진을 보고 적었다.
실행: python evaluation/run_hazard_vlm.py --model models/qwen3vl4b_source_ebb281ec --name 4b --src output/warehouse_hazards_14_20261106 --dir results/hazard_gen_20261106
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.run_real_event_vlm import HEAD, TAIL, parse

# 이름: None(깊이에 안 잡힘) 또는 (박스 비율, 거리, 폭, 높이)
SCENES = {'spill_goods_1': ((.20, .35, .95, .75), 2.0, 2.5, .6), 'spill_goods_2': ((.02, .50, .98, .80), 1.5, 2.5, .2), 'spill_liquid_1': None,
          'spill_liquid_2': ((.63, .43, .83, .62), 2.0, .6, .5), 'leaning_stack_1': ((.30, .0, .75, .80), 2.5, 1.2, 2.5), 'leaning_stack_2': ((.22, .10, .90, .50), 2.5, 2.0, .8),
          'smoke_1': None, 'barrier_1': ((.03, .30, .95, .72), 2.0, 2.5, .7), 'barrier_2': ((.12, .26, .92, .68), 2.0, 2.5, 1.1),
          'forklift_working_1': ((.12, .05, .60, .70), 3.0, 1.5, 2.3), 'forklift_parked_1': ((.10, .15, .50, .78), 3.0, 1.2, 2.2),
          'normal_1': None, 'normal_2': ((.55, .20, .95, .70), 2.0, 1.2, 1.2), 'normal_3': None}
NAMES = {'AMR': 'mobile robot', 'palletjack': 'pallet jack'}


def build(name, variant, yolo):
    scene = SCENES[name]
    if scene is None:
        images = 'Images: 3 frames, oldest first, 3.0 seconds apart. No object marker is shown. The target is whatever is on the way ahead, if anything.\n'
        facts = 'Measured facts. Trust these and do not re-estimate them:\n- No object was detected on the way ahead.\n'
    else:
        images = 'Images: 3 frames, oldest first, 3.0 seconds apart. In the last frame, the numbered marker shows the target, the nearest object on the way ahead.\n'
        _, dist, width, height = scene
        found = [d['name'] for d in yolo[name]]
        kind = next((NAMES.get(n, n) for n in found if n in ('forklift', 'person', 'cart', 'palletjack', 'AMR')), 'unknown obstacle')
        facts = f"""Measured facts. Trust these and do not re-estimate them:
- Target 1: {kind}, {dist} m ahead, about {width} m wide and {height} m tall, moved during the images: no.
"""
    return HEAD + images + (facts if variant == 'facts' else '') + TAIL


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--src', type=Path, required=True)
    ap.add_argument('--dir', type=Path, required=True)
    a = ap.parse_args()
    import torch
    from PIL import Image, ImageDraw
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained(str(ROOT / a.model), dtype='auto', device_map='cuda')
    processor = AutoProcessor.from_pretrained(str(ROOT / a.model))
    yolo = json.loads((a.dir / 'yolo.json').read_text(encoding='utf-8'))
    (a.dir / 'images').mkdir(exist_ok=True)
    rows = []
    for variant in ('photo', 'facts'):
        for name, scene in SCENES.items():
            base = Image.open(a.src / f'{name}.png').convert('RGB').resize((512, 384), Image.BOX)
            last = base.copy()
            if scene:
                x1, y1, x2, y2 = [v * s for v, s in zip(scene[0], (512, 384, 512, 384))]
                pen = ImageDraw.Draw(last)
                pen.rectangle([x1, y1, x2, y2], outline=(255, 40, 40), width=3)
                pen.rectangle([x1, y1, x1 + 20, y1 + 22], fill=(255, 40, 40))
                pen.text((x1 + 6, y1 + 4), '1', fill='white')
            last.save(a.dir / 'images' / f'{name}.png')
            content = [{'type': 'image', 'image': base}, {'type': 'image', 'image': base}, {'type': 'image', 'image': last}, {'type': 'text', 'text': build(name, variant, yolo)}]
            enc = processor.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True, tokenize=True,
                                                return_dict=True, return_tensors='pt').to(model.device)
            torch.cuda.synchronize()
            tick = time.time()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=140, do_sample=False)
            torch.cuda.synchronize()
            reply = processor.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)[0]
            obj, status = parse(reply)
            rows.append(dict(id=name, variant=variant, ms=(time.time() - tick) * 1000, status=status, parsed=obj, raw=reply))
            print(a.name, variant, name, status, round(rows[-1]['ms']), flush=True)
    (a.dir / f'rows_{a.name}.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
