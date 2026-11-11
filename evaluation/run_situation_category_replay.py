"""4B 상황 판단에 2B 분류를 넣기 전과 후를 노트북 기록으로 비교한다(Jetson .venv-edgellm).

기록(data/laptop_live_20261110/ipc): 1초 간격 사진(record/*_image.png), 그 사진의 Jetson 물체(record/objects.jsonl),
2B 결과(responses.jsonl). 끝 장에 물체 결과가 있는 사진마다 앞 두 장(1초·2초 전)과 묶어 실시간 노드처럼 묻는다.
- before: 지금까지(분류 없음).
- after: src.situation.attach_categories로 끝 장 시각까지 3초 안 2B 결과를 붙이고, 구조물 빼기(drop_structure) + 후보 힌트(category_hint).
두 질문 글이 같으면 답도 같으므로(온도 0) 묻지 않고 '같음'으로 센다. 카메라 K는 같은 시험의 amr 기록 값을 쓴다.
실행: .venv-edgellm/bin/python evaluation/run_situation_category_replay.py --out results/situation_category_20261110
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

DATA = ROOT / 'data/laptop_live_20261110'


def cases():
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
        _, before = S.pick(objects[last])
        named = [r for r in results if last - 3e9 <= r[0] <= last]    # 실시간에는 끝 장 뒤 결과가 아직 없다
        attached = S.attach_categories(objects[last], named, last)
        _, after = S.pick(attached, drop_structure=True)
        yield dict(stamps=three, k=k, scale=scale,
                   before=dict(marked=before, prompt=S.build_prompt(1.0, before, k, scale, 'amr')),
                   after=dict(marked=after, prompt=S.build_prompt(1.0, after, k, scale, 'amr', category_hint=True),
                              categories=[o.get('category') for o in attached if o.get('class_id') == 'obstacle']))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    import cv2
    import numpy as np
    from experimental.server import LLM, SamplingParams
    model = LLM(model=str(ROOT / 'models/qwen3vl4b_int4_awq_128_512'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    rows = []
    try:
        for case in cases():
            row = dict(stamps=case['stamps'], categories=case['after']['categories'])
            same = case['before']['prompt'] == case['after']['prompt']
            for tag in ('before', 'after'):
                side = case[tag]
                row[tag] = dict(prompt=side['prompt'], marked=[dict(class_id=o.get('class_id'), category=o.get('category'), bbox=o['bbox'],
                                                                    z=o['position'][2]) for o in side['marked']])
                if same and tag == 'after':
                    row['after'].update(answer=row['before']['answer'], status=row['before']['status'], ms=None, same_prompt=True)
                    continue
                raws = [(DATA / f'ipc/record/{s}_image.png').read_bytes() for s in case['stamps']]
                if side['marked']:
                    last = cv2.imdecode(np.frombuffer(raws[-1], np.uint8), cv2.IMREAD_COLOR)
                    raws[-1] = cv2.imencode('.png', S.draw_marks(last, side['marked']))[1].tobytes()
                content = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(r).decode()}} for r in raws]
                content.append({'type': 'text', 'text': side['prompt']})
                tick = time.perf_counter()
                reply = model.chat([{'role': 'user', 'content': content}],
                                   SamplingParams(max_tokens=170, temperature=0, top_k=-1, seed=1, reuse_context=False))
                answer, state = S.parse(reply.text)
                row[tag].update(answer=answer, status=(answer or {}).get('status') if state == 'ok' else None,
                                raw=reply.text, ms=(time.perf_counter() - tick) * 1000)
            row['same_prompt'] = same
            rows.append(row)
            if not same:
                print(case['stamps'][-1], row['before']['status'], '->', row['after']['status'], '|',
                      (row['after']['answer'] or {}).get('situation'), flush=True)
    finally:
        (a.out / 'rows.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding='utf-8')
        changed = [r for r in rows if not r['same_prompt']]
        print('cases', len(rows), 'prompt changed', len(changed),
              'status changed', sum(r['before']['status'] != r['after']['status'] for r in changed), flush=True)


if __name__ == '__main__':
    main()
