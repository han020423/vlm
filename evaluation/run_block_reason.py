"""막힘 질문 지금 판(scene) vs 새 판(stop_fact) 비교(12/23). 개발 PC GPU, WSL Ubuntu-22.04 .venv-awq-host, 16비트 Qwen3-VL-4B 원본.

장면 폴더(scenes.json + img/)는 results/block_reason_20261223(장면 만들기 방법은 reports/RESULT_20261223_block_reason.md).
운영과 같게: 사진 3장(로봇 장면은 기록에 한 장만 남아 한 장), 끝 장 번호 상자(src/situation.draw_marks), status amr_strict4, 2B 분류 후보 켬,
답 170토큰·탐욕 디코딩. 노트북 장면은 운영처럼 src/situation.pick으로 번호 상자를 고르고, 로봇 장면은 그때 4B가 받은 번호 상자를 그대로 쓴다.
사진이 한 장인 장면은 두 판 모두 'Images: 3 frames ...' 줄을 'Image: 1 frame.'으로 바꾼다(같은 조건).

실행: python evaluation/run_block_reason.py run --dir results/block_reason_20261223 --model models/qwen3vl4b_source_ebb281ec
      python evaluation/run_block_reason.py score --dir results/block_reason_20261223
"""
import argparse
import json
from pathlib import Path
import re
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import situation as S  # noqa: E402

# scene = 지금 판, stop_fact = 새 판(지금 코드: v3 + 12/23 3차 뒤쪽 정지 문장), v3 = 지금 코드에서 뒤쪽 문장만 v3 문구로 되돌린 것(커밋 5ea13ac 글과 같음).
# 2차 판(9487d94, 원인 고르기 pick_cause 등)은 되돌렸다. 그 답은 rows_v5.jsonl(variant cause).
VARIANTS = ('scene', 'stop_fact', 'v3', 'stop_fact2')  # stop_fact2 = 12/28 문장 다듬은 판
REAR_NOW = ('. The cause is behind the robot and is not in the images. The things in the images did not stop it.'
            ' In see, say the cause is behind the robot and cannot be seen. In situation, say to check behind the robot.')
REAR_V3 = '. The camera looks ahead and cannot see behind the robot. If nothing ahead explains the stop, say the cause is behind the robot.'
STATUS = 'amr_strict4'
# 판정과 어긋난 말(11/26 c26_blockfact.CONTRA에서 할 일 'should clear path'·기다림 'until the path is clear'만 뺌): 이미 멈춘 막힘인데 '막지 않는다·길이 비었다'
CONTRA = [r'\bnot (?:\w+ )?(?:block|obstruct)', r'\bno (?:\w+ )?(?:obstruction|obstacle|blockage|block)', r'\bunobstructed',
          r'(?<!should )(?<!to )(?<!or )\bclear (?:path|way|aisle|corridor|floor|passage)',
          r'(?<!until )(?<!until the )\b(?:path|way|aisle|corridor|floor|passage) (?:is |remains |looks |appears |ahead )?(?:clear|open|free|empty)\b',
          r'\bclear ahead', r'\bnot in the (?:way|path)', r'\bnothing (?:block|obstruct|in the way)', r'\bfree to pass', r'\bcan pass', r'\bempty (?:floor|corridor|aisle|path|hallway)']
# 번호로 부름: 'Target 1', 'object 2', 'objects 2, 3', 'box 1', '#3', 'marker 2', '1번'
NUMBERED = r'\b(?:target|objects?|box(?:es)?|markers?|items?|numbers?)\s*#?\d(?![\d.]|\s?m\b)|#\d|\d번'  # 'object 0.6m'(거리)는 뺌
# 넘겨준 정지 사실을 되풀이: 로봇이 멈췄다·안 움직인다(새 판은 이미 알려 줌, 지금 판도 같은 기준으로 셈)
RESTATE = r'\brobot (?:has )?(?:stopped|halted|remains (?:stopped|stationary)|will not move|is stopped|not moving)|\bstopped robot\b|\brobot halted\b'
FIELDS = ('see', 'implication', 'situation')


def frames_of(scene, folder):
    import cv2
    return [cv2.imread(str(folder / 'img' / f), cv2.IMREAD_COLOR) for f in scene['files']]


def marked_of(scene, variant='scene'):
    """(번호 순 물체, None). 노트북 장면은 운영처럼 pick, 로봇 장면은 그때 4B가 받은 번호 상자 그대로."""
    if scene['group'] == 'robot':
        marked = [dict(o) for o in scene['marked']]
    else:
        marked = S.pick(scene['objects'])[1]  # 2B 분류는 장면을 만들 때 붙였다(c26 packet)
    if scene.get('swap_target_to') and marked:  # 일부러 틀린 이름 장면(_wrong): 번호 상자 1의 이름만 바꾼다
        marked[0] = dict(marked[0], class_id=scene['swap_target_to'], category=None)
    return marked, None


def prompt_of(scene, variant, marked, how=None):
    k, scale, gap = scene.get('camera_k'), scene.get('scale', 1.), scene['gap_s']
    if variant == 'scene':
        text = S.build_prompt(gap, marked, k, scale, STATUS, True)
    else:
        text = S.build_block_prompt(gap, marked, scene['fact'], scene['last_ns'], k, scale, STATUS, True,
                                    version='stop_fact2' if variant == 'stop_fact2' else 'stop_fact')
        if variant == 'v3' and REAR_NOW in text:
            text = text.replace(REAR_NOW, REAR_V3)
    if len(scene['files']) == 1:
        old = f'Images: 3 frames, oldest first, {gap} seconds apart.'
        assert text.count(old) == 1
        text = text.replace(old, 'Image: 1 frame.').replace(' The first frames can be from before the robot stopped.', '')
        text = text.replace('In the last frame, the numbered', 'In the frame, the numbered').replace('In the last frame, numbered', 'In the frame, numbered')
        text = text.replace(' The last frame was taken when it stopped.', ' The frame was taken when it stopped.')
    return text


def run(a):
    import base64
    import cv2
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained(str(ROOT / a.model), dtype='auto', device_map='cuda').eval()
    processor = AutoProcessor.from_pretrained(str(ROOT / a.model))
    scenes = json.loads((a.dir / 'scenes.json').read_text(encoding='utf-8'))
    out_path = a.dir / f'rows_{a.name}.jsonl'
    done = set()
    if out_path.exists():
        done = {(r['id'], r['variant']) for r in map(json.loads, out_path.read_text(encoding='utf-8').splitlines())}
    (a.dir / 'marked').mkdir(exist_ok=True)
    with out_path.open('a', encoding='utf-8', newline='\n') as out:
        for scene in scenes:
            if a.only and scene['id'] not in a.only.split(','):
                continue
            raw = frames_of(scene, a.dir)
            for variant in a.variants.split(','):
                if (scene['id'], variant) in done:
                    continue
                marked, how = marked_of(scene, variant)
                imgs = list(raw)
                if marked:
                    imgs[-1] = S.draw_marks(imgs[-1], marked)
                cv2.imwrite(str(a.dir / 'marked' / f"{scene['id']}_{variant}.png"), imgs[-1])
                prompt = prompt_of(scene, variant, marked, how)
                content = [{'type': 'image', 'image': 'data:image/png;base64,' + base64.b64encode(cv2.imencode('.png', im)[1].tobytes()).decode()}
                           for im in imgs]
                content.append({'type': 'text', 'text': prompt})
                enc = processor.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors='pt').to(model.device)
                torch.cuda.synchronize()
                tick = time.perf_counter()
                with torch.inference_mode():
                    ids = model.generate(**enc, max_new_tokens=170, do_sample=False)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - tick) * 1000
                gen = ids[:, enc['input_ids'].shape[1]:]
                text = processor.batch_decode(gen, skip_special_tokens=True)[0]
                answer, state = S.parse(text)
                row = dict(id=scene['id'], group=scene['group'], variant=variant, answer=answer, parse=state, raw=text, ms=round(ms),
                           gen=int(gen.shape[1]), prompt_tokens=int(enc['input_ids'].shape[1]),
                           marked=[S.readable(o, True) for o in marked], cause_how=how, prompt=prompt)
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
                out.flush()
                print(scene['id'], variant, state, round(ms), '|', ' | '.join(str((answer or {}).get(k)) for k in FIELDS + ('expected', 'status')), flush=True)


def text_of(answer):
    return ' '.join(str((answer or {}).get(k, '')) for k in FIELDS)


def contra(answer):
    t = text_of(answer).lower()
    return [m.group(0) for p in CONTRA for m in [re.search(p, t)] if m]


def numbered(answer):
    return re.findall(NUMBERED, text_of(answer), re.I)


STOP = set('a an the on in at of to and or with is are be it its this that there no not near by from for as has have was were will'
           ' ahead m meter meters robot stopped stop'.split())


def given_words(prompt):
    """새 정보 세기용: 지시문의 사실·참고값 줄(지시 설명 제외)에 있는 낱말."""
    keep = [line for line in prompt.splitlines() if line.startswith(('- ', 'The robot has already', 'Object names', 'No object'))]
    return set(re.findall(r'[a-z]+', ' '.join(keep).lower()))


def restated(answer):
    return re.findall(RESTATE, text_of(answer), re.I)


def copy_only(row):
    """see·implication·situation 내용 낱말이 모두 넘겨준 사실·참고값 줄에 있는 낱말이면(새 말이 없으면) True."""
    words = {w for w in re.findall(r'[a-z]+', text_of(row['answer']).lower()) if w not in STOP and len(w) > 2}
    return bool(words) and words <= given_words(row['prompt'])


def score(a):
    rows = {}
    for f in sorted(a.dir.glob('rows_*.jsonl')):
        for r in map(json.loads, f.read_text(encoding='utf-8').splitlines()):
            rows.setdefault(r['id'], {})[r['variant']] = r
    ids = [i for i in rows if all(v in rows[i] for v in VARIANTS)]
    out = {}
    for v in VARIANTS:
        rs = [rows[i][v] for i in ids]
        out[v] = dict(n=len(rs), contra=sum(bool(contra(r['answer'])) for r in rs), numbered=sum(bool(numbered(r['answer'])) for r in rs),
                      copy_only=sum(copy_only(r) for r in rs), restate=sum(bool(restated(r['answer'])) for r in rs), parse_fail=sum(r['parse'] != 'ok' for r in rs),
                      abnormal=sum((r['answer'] or {}).get('status') == 'abnormal' for r in rs),
                      expected={e: sum((r['answer'] or {}).get('expected') == e for r in rs) for e in ('clears_soon', 'stays', 'unknown')},
                      ms_median=round(statistics.median(r['ms'] for r in rs)), ms_max=max(r['ms'] for r in rs),
                      gen_median=statistics.median(r['gen'] for r in rs), prompt_tokens_median=statistics.median(r['prompt_tokens'] for r in rs))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    for i in ids:
        for v in VARIANTS:
            r = rows[i][v]
            print(i, v, 'contra', contra(r['answer']), 'num', numbered(r['answer']), 'restate', restated(r['answer']), 'copy', copy_only(r), '|', text_of(r['answer']),
                  '|', (r['answer'] or {}).get('expected'), (r['answer'] or {}).get('status'))
    (a.dir / 'score.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')


def translate(a):
    """IPC 번역 노드(scripts/event_translator.Translator, quickmt 추가 학습 모델 CPU int8, beam 2)와 같은 방식으로 see·implication·situation 번역.
    Windows .venv-translate 파이썬으로 실행. 결과: <dir>/ko_<name>.json {"id|variant": {see_ko, ...}}."""
    sys.path.insert(0, str(ROOT / 'scripts'))
    from event_translator import Translator
    tr = Translator(a.model)
    out = {}
    for r in map(json.loads, (a.dir / f'rows_{a.name}.jsonl').read_text(encoding='utf-8').splitlines()):
        texts = [str((r['answer'] or {}).get(k) or '') for k in FIELDS]
        out[f"{r['id']}|{r['variant']}"] = dict(zip((k + '_ko' for k in FIELDS), tr(texts)))
    (a.dir / f'ko_{a.name}.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(len(out), tr.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cmd', choices=('run', 'score', 'translate'))
    ap.add_argument('--dir', type=Path, required=True)
    ap.add_argument('--model', default='models/qwen3vl4b_source_ebb281ec', help='run: 4B 폴더, translate: 번역 모델 폴더')
    ap.add_argument('--name', default='4b')
    ap.add_argument('--only', help='run: 이 장면 id만(쉼표 구분)')
    ap.add_argument('--variants', default=','.join(VARIANTS), help='run: 물을 판(쉼표 구분)')
    a = ap.parse_args()
    a.dir = a.dir if a.dir.is_absolute() else ROOT / a.dir
    {'run': run, 'score': score, 'translate': translate}[a.cmd](a)


if __name__ == '__main__':
    main()
