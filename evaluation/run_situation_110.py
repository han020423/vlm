"""상황 분석 프롬프트를 110장에 묻는다(Ubuntu-22.04 .venv-awq-host, 개발 PC GPU). 측정값이 없는 자료라 측정값 칸과 번호 표시는 뺀다.

--yolo: 저장된 amr 탐지(results/people_equipment_compare_20261105/rows_110.json)의 종류와 개수를 글로 더한다. 박스 위치는 넣지 않는다.
실행: python evaluation/run_situation_110.py --model models/qwen3vl4b_source_ebb281ec --name 4b --out results/situation_110_20261106
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[1]
SETS = {'old50': ROOT / 'data/evaluation50_states_confirmed_20261014/annotations_user_review_20261016.json',
        'dev60': ROOT / 'data/video_binary_holdout_20261015/annotations_user_review_20261016.json'}
NORMAL = 'People, forklifts and robots pass through aisles. Goods are stored on racks and in marked areas.'
PROMPT = f"""You are a site analyst for a mobile robot in a logistics site. You advise. You do not control the robot.
Normal here: {NORMAL}

Image: 1 frame from the camera at the front of the robot.
The target is the nearest thing in the way ahead.

Ignore these when you judge:
- objects far behind the target
- objects at the image edge that are not in the way
- signs, posters and frames on walls
- floor paint and lane markings

Work in this order:
1. see: what the target is and what is around it.
2. implication: what the image means for the way ahead.
3. situation: what is happening around the target. Say whether people or equipment are working there, moving through, or whether it is left in the way or is part of the building.
4. expected: clears_soon, stays or unknown.

Answer with this JSON only, with exactly these keys:
{{"see":"<max 15 words>","implication":"<max 15 words>","situation":"<max 15 words>","expected":"<one value>"}}

Do not write about the robot in see, implication or situation.
Say only what is visible. If you cannot tell, say so."""
KEYS = ('see', 'implication', 'situation', 'expected')
ANCHOR = 'The target is the nearest thing in the way ahead.'
NAMES = {'AMR': 'mobile robot', 'palletjack': 'pallet jack'}


def detections():
    rows = json.loads((ROOT / 'results/people_equipment_compare_20261105/rows_110.json').read_text(encoding='utf-8'))
    out = {}
    for r in rows:
        count = Counter(r['names'])
        out[f"{r['set']}_{r['number']:02d}"] = ', '.join(f'{n} {NAMES.get(k, k)}' for k, n in count.most_common()) or 'none'
    return out


def with_yolo(prompt, found):
    return prompt.replace(ANCHOR, f'Detector found: {found}. It can miss small or far objects.\n{ANCHOR}')


def items():
    out = []
    for name, path in SETS.items():
        for im in json.loads(path.read_text(encoding='utf-8'))['images']:
            out.append(dict(id=f"{name}_{im['number']:02d}", path=str(path.parent / im['file']), states=im['expected_states']))
    return out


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
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--yolo', action='store_true')
    a = ap.parse_args()
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    a.out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForImageTextToText.from_pretrained(str(ROOT / a.model), dtype='auto', device_map='cuda')
    processor = AutoProcessor.from_pretrained(str(ROOT / a.model))
    rows = []
    found = detections() if a.yolo else {}
    for it in items():
        text = with_yolo(PROMPT, found[it['id']]) if a.yolo else PROMPT
        img = Image.open(it['path']).convert('RGB')
        img = img.resize((512, round(img.height * 512 / img.width)), Image.BOX)
        enc = processor.apply_chat_template([{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': text}]}],
                                            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors='pt').to(model.device)
        torch.cuda.synchronize()
        tick = time.time()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=140, do_sample=False)
        torch.cuda.synchronize()
        reply = processor.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)[0]
        obj, status = parse(reply)
        rows.append(dict(it, detected=found.get(it['id']), ms=(time.time() - tick) * 1000, prompt_tokens=int(enc['input_ids'].shape[1]), output_tokens=int(out.shape[1] - enc['input_ids'].shape[1]),
                         status=status, parsed=obj, raw=reply))
        print(a.name, it['id'], status, round(rows[-1]['ms']), flush=True)
    (a.out / f"rows_{a.name}{'_yolo' if a.yolo else ''}.json").write_text(json.dumps(dict(prompt=text, rows=rows), indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
