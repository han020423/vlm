"""실제 촬영 기록 사건에 상황 분석 질문을 묻는다(Ubuntu-22.04 .venv-awq-host, 개발 PC GPU).

facts: 사진 3장 + 기록의 측정값 전부, photo: 같은 사진 3장만. 번호 표시는 끝 장에 있다.
기록의 카메라는 움직이고 있어 멈춤 문장은 넣지 않는다.
--clean: 물체 종류를 사진 기준으로 고치고(KINDS, 사람이 알려 주는 값이라 실제보다 유리하다), 움직임·옆길을 빼고, 지게차·팔레트 잭 오탐을 주변 물체에서 뺀다.
실행: python evaluation/run_real_event_vlm.py --model models/qwen3vl4b_source_ebb281ec --name 4b --dir results/real_event_20261106
"""
import argparse
import json
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[1]
NORMAL = 'People, forklifts and robots pass through aisles. Goods are stored on racks and in marked areas.'
HEAD = f"""You are a site analyst for a mobile robot in a logistics site. You advise. You do not control the robot.
Normal here: {NORMAL}

"""
TAIL = """
Ignore these when you judge:
- objects far behind the target
- objects at the image edge that are not in the way
- signs, posters and frames on walls
- floor paint and lane markings

Work in this order:
1. see: what the target is and what is around it.
2. implication: what the facts and images together mean.
3. situation: what is happening around the target. Say whether people or equipment are working there, moving through, or whether it is left in the way or is part of the building.
4. expected: clears_soon, stays or unknown.

Answer with this JSON only, with exactly these keys:
{"see":"<max 15 words>","implication":"<max 15 words>","situation":"<max 15 words>","expected":"<one value>"}

Do not write about the robot in see, implication or situation.
Say only what is visible or measured. If you cannot tell, say so."""
KEYS = ('see', 'implication', 'situation', 'expected')
KINDS = {'1030_077': 'person', '1030_127': 'person', '1104_007': 'desk', '1104_017': 'yellow plastic tray', '1104_028': 'mobile robot',
         '1104_038': 'yellow plastic tray', '1104_076': 'cardboard box', '1104_087': 'table', '1104_097': 'table with a box',
         '1104_110': 'table and chairs', '1104_120': 'desk'}


def prompt(e, use_facts):
    images = f"Images: 3 frames, oldest first, {e['gap_s']} seconds apart. In the last frame, the numbered markers show objects. Object 1 is the target, the nearest object on the way ahead.\n"
    if not use_facts:
        return HEAD + images + TAIL
    t = e['target']
    others = '; '.join(e['others']) or 'none'
    facts = f"""Measured facts. Trust these and do not re-estimate them:
- Target 1: {t['kind']}, {t['distance_m']} m ahead, about {t['width_m']} m wide and {t['height_m']} m tall, moved during the images: {t['moved']}.
- Open floor beside the target: {e['side_path']}.
- Other nearby objects: {others}.
"""
    return HEAD + images + facts + TAIL


def prompt_clean(e):
    t = e['target']
    kind = KINDS.get(e['id'], t['kind'])
    others = [o for o in e['others'] if 'forklift' not in o and 'pallet jack' not in o]
    facts = f"""Measured facts. Trust these and do not re-estimate them:
- Target 1: {kind}, {t['distance_m']} m ahead, about {t['width_m']} m wide and {t['height_m']} m tall.
- Other nearby objects: {'; '.join(others) or 'none'}.
"""
    images = f"Images: 3 frames, oldest first, {e['gap_s']} seconds apart. In the last frame, the numbered markers show objects. Object 1 is the target, the nearest object on the way ahead.\n"
    return HEAD + images + facts + TAIL


def parse(reply):
    m = re.search(r'\{.*\}', reply, re.S)
    if not m:
        return None, 'no_json'
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return None, 'bad_json'
    return obj, 'ok' if all(k in obj for k in KEYS) else 'missing_keys'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--dir', type=Path, required=True)
    ap.add_argument('--clean', action='store_true')
    a = ap.parse_args()
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained(str(ROOT / a.model), dtype='auto', device_map='cuda')
    processor = AutoProcessor.from_pretrained(str(ROOT / a.model))
    events = json.loads((a.dir / 'events.json').read_text(encoding='utf-8'))
    rows = []
    for variant in ('clean',) if a.clean else ('facts', 'photo'):
        for e in events:
            content = [{'type': 'image', 'image': Image.open(a.dir / 'images' / f'{n}.png').convert('RGB')} for n in e['files']]
            content.append({'type': 'text', 'text': prompt_clean(e) if a.clean else prompt(e, variant == 'facts')})
            enc = processor.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True, tokenize=True,
                                                return_dict=True, return_tensors='pt').to(model.device)
            torch.cuda.synchronize()
            tick = time.time()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=140, do_sample=False)
            torch.cuda.synchronize()
            reply = processor.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)[0]
            obj, status = parse(reply)
            rows.append(dict(id=e['id'], variant=variant, ms=(time.time() - tick) * 1000, prompt_tokens=int(enc['input_ids'].shape[1]),
                             output_tokens=int(out.shape[1] - enc['input_ids'].shape[1]), status=status, parsed=obj, raw=reply))
            print(a.name, variant, e['id'], status, round(rows[-1]['ms']), flush=True)
    (a.dir / f"rows_{a.name}{'_clean' if a.clean else ''}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
