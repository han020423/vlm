"""AI 생성 사진 10장으로 쓰러진 사람을 알아보는지 시험한다(Ubuntu-22.04 .venv-awq-host, 개발 PC GPU). 프롬프트는 실제 기록 시험과 같다.

사진 1장을 3번 넣어 멈춘 장면으로 쓰고, 끝 장에 대상 번호를 그린다. 대상 박스와 측정값은 사진을 보고 사람이 적었다.
photo: 사진만, yolo: 측정값 + amr 탐지 종류, unknown: 측정값 + 종류를 unknown obstacle로 줌.
실행: python evaluation/run_fallen_vlm.py --model models/qwen3vl4b_source_ebb281ec --name 4b --src output/warehouse_camera_test_20261106 --dir results/fallen_gen_20261106
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.run_real_event_vlm import HEAD, TAIL, parse

# 이름: (박스 비율 x1, y1, x2, y2, 거리, 폭, 높이, 탐지 종류)
SCENES = {'fallen_1': (.21, .40, .82, .60, 1.5, 1.7, .4, 'person'), 'fallen_2': (.32, .48, .74, .59, 2.0, 1.7, .4, 'person'),
          'fallen_3': (.03, .43, .78, .60, 1.5, 1.7, .4, 'person'), 'fallen_4': (.42, .45, .75, .62, 2.5, 1.5, .5, 'person'),
          'kneeling_1': (.45, .18, .74, .72, 1.5, .7, 1.2, 'person'), 'sitting_1': (.45, .26, .65, .66, 2.0, .6, 1.2, 'person'),
          'standing_1': (.47, .03, .60, .66, 2.0, .5, 1.7, 'person'), 'walking_1': (.55, .14, .75, .66, 2.0, .6, 1.7, 'person'),
          'objects_1': (.26, .52, .83, .70, 1.5, 1.3, .2, 'unknown obstacle'), 'objects_2': (.26, .44, .80, .56, 1.5, 1.4, .3, 'unknown obstacle')}
NAMES = {'AMR': 'mobile robot', 'palletjack': 'pallet jack'}


def build(name, variant, yolo):
    x1, y1, x2, y2, dist, width, height, kind = SCENES[name]
    images = 'Images: 3 frames, oldest first, 3.0 seconds apart. In the last frame, the numbered marker shows the target, the nearest object on the way ahead.\n'
    if variant == 'photo':
        return HEAD + images + TAIL
    kind = 'unknown obstacle' if variant == 'unknown' else kind
    others = [f"{NAMES.get(d['name'], d['name'])}" for d in yolo[name] if d['name'] != 'person'] if variant == 'yolo' else []
    return HEAD + images + f"""Measured facts. Trust these and do not re-estimate them:
- Target 1: {kind}, {dist} m ahead, about {width} m wide and {height} m tall, moved during the images: no.
- Other nearby objects: {'; '.join(others) or 'none'}.
""" + TAIL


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
    for variant in ('photo', 'yolo', 'unknown'):
        for name in SCENES:
            base = Image.open(a.src / f'{name}.png').convert('RGB').resize((512, 384), Image.BOX)
            last = base.copy()
            x1, y1, x2, y2 = [v * s for v, s in zip(SCENES[name][:4], (512, 384, 512, 384))]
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
