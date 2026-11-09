"""멈춤 사건 큰 질문을 2B·4B로 묻는다(Ubuntu-22.04 .venv-awq-host, 개발 PC GPU, transformers). 바꾸는 것은 모델과 번호 표시 유무다.

marked: 사진에 번호 박스, plain: 번호 없이 글로 물체의 화면 위치를 준다.
실행: python evaluation/run_stop_event_vlm.py --model models/qwen3vl4b_source_ebb281ec --name 4b --dir results/stop_event_20261105
"""
import argparse
import json
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[1]
NORMAL = 'People, forklifts and robots pass through aisles. Goods are stored on racks and in marked areas.'
HEAD = """You advise a mobile robot. You do not control it.
Normal here: {NORMAL}
hazard = can injure people or damage the robot or its load.
anomaly = unusual but not necessarily dangerous.

"""
TAIL = """
Work in this order: see, situation, judge, answer.
see: one short sentence about object {T}.
situation: one short sentence about what is happening in front of the robot, at most 15 words.
state: moving, stopped, being_worked_on or unknown.
expected: clears_soon, stays or unknown.
side_path: left, right, none or unknown.
hazard: none, caution or stop.
anomaly: true or false.
Do not estimate distance yourself. If the evidence is not visible, answer unknown.
Return JSON only, with no other text."""
KEYS = ('see', 'situation', 'state', 'expected', 'side_path', 'hazard', 'anomaly')


def facts(event, marked):
    rows = []
    for f in event['facts']:
        moved = 'unknown' if f['moved'] is None else 'yes' if f['moved'] else 'no'
        place = '' if marked else f", image position {f['side']}"
        rows.append(f"object {f['id']}: {f['kind'].replace('registered:', '')}, {f['distance_m']} m ahead, moved {moved}{place}")
    return '\n'.join(rows)


def prompt(event, marked):
    images = f"Images: 3 frames, oldest first, {event['gap_s']} seconds apart."
    images += ' Numbered markers are tracked objects.' if marked else ''
    body = f"""{images}
Tracker facts:
{facts(event, marked)}
Trust these for distance.
Trigger: the robot has been stopped for {round(event['gap_s'] * 2)} seconds.
Object {event['target']} is the nearest object in its path.
"""
    return HEAD.replace('{NORMAL}', NORMAL) + body + TAIL.replace('{T}', str(event['target']))


def prompt_video(event, count):
    images = 'Image: 1 frame.' if count == 1 else f"Images: {count} frames, oldest first, {event['gap_s']} seconds apart."
    body = f"""{images}
Trigger: the robot has stopped because something may be in its path.
"""
    tail = TAIL.replace('object {T}', 'the nearest thing in the path')
    return HEAD.replace('{NORMAL}', NORMAL) + body + tail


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
    ap.add_argument('--video', action='store_true', help='영상 자료: 사진 1장 전체와 사진 3장 앞 6건, 추적 정보 없음')
    a = ap.parse_args()
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained(str(ROOT / a.model), dtype='auto', device_map='cuda')
    processor = AutoProcessor.from_pretrained(str(ROOT / a.model))
    events = json.loads((a.dir / 'events.json').read_text(encoding='utf-8'))
    rows = []
    jobs = [(v, e) for v in ('marked', 'plain') for e in events]
    if a.video:
        jobs = [('one', e) for e in events] + [('three', e) for e in events[:6]]
    for variant, e in jobs:
        if True:
            marked = variant == 'marked'
            if a.video:
                names = e['files'][:1 if variant == 'one' else 3]
                content = [{'type': 'image', 'image': Image.open(a.dir / 'images' / f'{n}.png').convert('RGB')} for n in names]
                content.append({'type': 'text', 'text': prompt_video(e, len(names))})
            else:
                content = [{'type': 'image', 'image': Image.open(a.dir / 'images' / f'{n}_{variant}.png').convert('RGB')} for n in e['files']]
                content.append({'type': 'text', 'text': prompt(e, marked)})
            enc = processor.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True, tokenize=True,
                                                return_dict=True, return_tensors='pt').to(model.device)
            torch.cuda.synchronize()
            tick = time.time()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=160, do_sample=False)
            torch.cuda.synchronize()
            reply = processor.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)[0]
            obj, status = parse(reply)
            rows.append(dict(id=e['id'], model=a.name, variant=variant, ms=(time.time() - tick) * 1000, prompt_tokens=int(enc['input_ids'].shape[1]),
                             output_tokens=int(out.shape[1] - enc['input_ids'].shape[1]), status=status, parsed=obj, raw=reply))
            print(a.name, variant, e['id'], status, round(rows[-1]['ms']), flush=True)
    (a.dir / f'rows_{a.name}.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
