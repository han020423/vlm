"""막힘 장면 분석: 2B·4B·8B를 같은 입력·같은 방식(transformers, 개발 PC GPU)으로 비교한다.

입력(보고서 세션 ④ 안): 512px 사진 + 진행 통로(초록, 폭 1.5m × 앞 0.3~4m) + 통로 안 탐지 물체 번호 박스,
글로 번호별 탐지 이름(틀릴 수 있음)·거리·좌중우. 출력: JSON(blocked, main_cause, side_gap, objects, summary).
움직임·의도·위험·권고는 묻지 않는다.
실행(Ubuntu-22.04 .venv-awq-host): python evaluation/block_analysis.py --model <폴더> --name 4b --data data/block_scenes_20261029 --out results/block_scenes_20261029
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROMPT = """You are looking at the view of a mobile robot in an indoor facility.
The green area on the floor is the robot's travel path: about 1.5 m wide and up to about 4 m ahead of the camera.
Numbered red boxes mark objects that the depth sensor found inside the travel path.
{MARKS}
Decide whether the travel path is blocked, i.e. something stands in the green area so the robot cannot go straight ahead.
Objects only beside the green area or beyond its far end do not block it.
Return ONLY a JSON object with these keys:
"blocked": "yes", "no" or "unclear",
"main_cause": the nearest thing blocking the path, one of "person", "vehicle", "cargo", "structure", "floor_hazard", "other", "none",
"side_gap": where open floor is visible beside the blocking thing, one of "left", "right", "both", "none", "unclear",
"objects": a list of {{"mark": number, "category": one of "person", "vehicle", "cargo", "structure", "floor_hazard", "other", "name": one short English noun}},
"summary": one short English sentence describing what is in the travel path.
Categories: person = people; vehicle = robots, forklifts, carts, pallet trucks; cargo = boxes, pallets, stored goods;
structure = walls, doors, stairs, pillars, racks; floor_hazard = low or flat items lying on the floor; other = plants, furniture and anything else.
Use visible evidence only. Do not guess movement, intent or safety."""
NO_MARKS = 'The depth sensor found no object inside the travel path; the robot may still be blocked by something it missed.'
KEYS = {'blocked': ('yes', 'no', 'unclear'),
        'main_cause': ('person', 'vehicle', 'cargo', 'structure', 'floor_hazard', 'other', 'none'),
        'side_gap': ('left', 'right', 'both', 'none', 'unclear')}


def build_input(frame_dir, item_id, half_w=.75, near_z=.3, far_z=4.0):
    """기록 한 장 → (512px BGR 이미지, 프롬프트, 표시한 물체 목록)."""
    import cv2
    from evaluation.floor_from_scene import optical_plane
    from src.corridor import corridor_polygon, draw_corridor
    scene = json.loads((frame_dir / f'{item_id}_scene.json').read_text())
    img = cv2.imread(str(frame_dir / f'{item_id}_rgb.png'))
    h, w = img.shape[:2]
    r = min(1., 512 / max(h, w))
    img = cv2.resize(img, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA) if r < 1 else img
    if scene.get('floor') and scene.get('camera_k'):
        img = draw_corridor(img, corridor_polygon(scene['camera_k'], optical_plane(scene), half_w, near_z, far_z), r)
    marks = []
    for det in scene.get('detections') or []:
        p = det.get('position_xyz')
        if not p or not all(isinstance(v, float) and math.isfinite(v) for v in p):
            continue
        if abs(p[0]) <= half_w and near_z <= p[2] <= far_z:
            marks.append(dict(det=det, x=p[0], z=p[2]))
    marks.sort(key=lambda m: m['z'])
    lines = []
    for i, m in enumerate(marks, 1):
        b = [int(v * r) for v in m['det']['box_xyxy']]
        cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), (0, 0, 255), 2)
        cv2.putText(img, str(i), (b[0] + 3, b[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
        side = 'left' if m['x'] < -.25 else 'right' if m['x'] > .25 else 'center'
        label = m['det']['class_id']
        label = 'unidentified object' if label == 'obstacle' else ('registered object ' + label.split(':', 1)[1]) if label.startswith('registered:') else label
        lines.append(f'Mark {i}: detector says "{label}" (may be wrong), about {max(.5, round(m["z"] * 2) / 2):.1f} m ahead, {side}.')
        m['mark'] = i
    text = PROMPT.replace('{MARKS}', '\n'.join(lines) if lines else NO_MARKS)
    return img, text, [dict(mark=m['mark'], class_id=m['det']['class_id'], x=m['x'], z=m['z']) for m in marks]


def parse(text, keys=KEYS):
    """모델 출력에서 JSON 객체를 꺼내고 값이 허용 범위인지 표시한다."""
    s, e = text.find('{'), text.rfind('}')
    try:
        obj = json.loads(text[s:e + 1])
    except (ValueError, TypeError):
        return None, 'json_error'
    bad = [k for k, allowed in keys.items() if obj.get(k) not in allowed]
    return obj, ('invalid:' + ','.join(bad)) if bad else 'ok'


# v2(evaluation/block_prompt_v2.py): 막힘은 깊이가 정하고 원인·옆 틈·요약만 묻는다. 탐지 결과(번호 전부)·높이·벽을 넘긴다.
KEYS_V2 = {'main_cause': KEYS['main_cause'][:-1], 'side_gap': KEYS['side_gap']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/block_scenes_20261029')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/block_scenes_20261029')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--prompt', choices=('v1', 'v2', 'v3', 'v2ref'), default='v1',
                        help='v1: 막힘까지 묻기(10-29 첫 비교), v2: 막힘은 깊이가 정하고 원인·옆 틈만(탐지·높이·벽 전부 넘김), '
                             'v3: v2 입력 + 깊이 표시가 실제로 막는지(blocks_path) 확인, v2ref: v2 + 등록 물체의 등록 사진을 두 번째 이미지로')
    parser.add_argument('--blocked-only', action='store_true', help='정답이 막힘(yes)인 장면만')
    args = parser.parse_args()
    import cv2
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    items = json.loads((args.data / 'manifest.json').read_text(encoding='utf-8'))['items']
    if args.blocked_only:
        gt = json.loads((args.data / 'labels_block_scenes.json').read_text(encoding='utf-8'))['labels']
        items = [it for it in items if gt[it['id']]['blocked'] == 'yes']
    if args.limit:
        items = items[:args.limit]
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(str(args.model), dtype='auto', device_map='cuda')
    processor = AutoProcessor.from_pretrained(str(args.model))
    load_s = time.time() - t0
    rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    inputs_dir = args.out / 'inputs'
    inputs_dir.mkdir(exist_ok=True)
    if args.prompt in ('v2', 'v3', 'v2ref'):
        from evaluation import block_prompt_v2, block_prompt_v3, block_prompt_v2ref
        inputs_dir = args.out / 'inputs_v2'
        inputs_dir.mkdir(exist_ok=True)
    for it in items:
        refs = []
        if args.prompt == 'v2ref':
            img, text, refs = block_prompt_v2ref.build(args.data / 'frames', it['id'])
        if args.prompt in ('v2', 'v3', 'v2ref'):
            if args.prompt != 'v2ref':
                img, text = (block_prompt_v3 if args.prompt == 'v3' else block_prompt_v2).build(args.data / 'frames', it['id'])
            scene = json.loads((args.data / 'frames' / f"{it['id']}_scene.json").read_text())
            _, mk, _ = block_prompt_v2.findings(scene)
            marks = [dict(mark=i, class_id=d['class_id'], x=d['position_xyz'][0], z=d['position_xyz'][2]) for i, d in mk]
        else:
            img, text, marks = build_input(args.data / 'frames', it['id'])
        cv2.imwrite(str(inputs_dir / f"{it['id']}.png"), img)
        images = [img] + [r for _, r in refs]
        msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))} for im in images]
                 + [{'type': 'text', 'text': text}]}]
        enc = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                            return_tensors='pt').to(model.device)
        torch.cuda.synchronize()
        tick = time.time()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=256, do_sample=False)
        torch.cuda.synchronize()
        ms = (time.time() - tick) * 1000
        reply = processor.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)[0]
        obj, status = parse(reply, block_prompt_v3.KEYS_V3 if args.prompt == 'v3' else KEYS_V2 if args.prompt in ('v2', 'v2ref') else KEYS)
        rows.append(dict(id=it['id'], model=args.name, ms=ms, prompt_tokens=int(enc['input_ids'].shape[1]),
                         output_tokens=int(out.shape[1] - enc['input_ids'].shape[1]), marks=marks, prompt_text=text, refs=[n for n, _ in refs],
                         raw=reply, parsed=obj, status=status))
        print(it['id'], status, round(ms), (obj or {}).get('blocked', (obj or {}).get('blocks_path')), (obj or {}).get('main_cause'), (obj or {}).get('side_gap'), flush=True)
    peak = torch.cuda.max_memory_allocated() / 1e9
    template = PROMPT
    if args.prompt == 'v2':
        template = block_prompt_v2.PROMPT_V2
    elif args.prompt == 'v3':
        template = block_prompt_v3.PROMPT_V3
    elif args.prompt == 'v2ref':
        template = block_prompt_v2.PROMPT_V2 + '\n[v2ref: 등록 물체가 있으면 등록 사진을 Image 2부터 덧붙이고 Reference photos 단락 추가]'
    (args.out / f'rows_{args.name}.json').write_text(json.dumps(dict(model=str(args.model), name=args.name, prompt_version=args.prompt,
                                                                     load_s=load_s, peak_gpu_gb=peak, prompt=template, rows=rows),
                                                                ensure_ascii=False, indent=1))
    print('done', args.name, 'peak GPU GB', round(peak, 2))


if __name__ == '__main__':
    main()
