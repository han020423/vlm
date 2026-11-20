"""Hy-MT2-1.8B 용어집 프롬프트 시험(11/19). 바꾼 것은 프롬프트에 용어집을 넣은 것 하나(모델·디코딩·스레드는 run_translate_hymt2.py와 같음).

용어집(GLOSSARY)은 시험 100문장의 오류만이 아니라 전체 4B 로그에 자주 나오는 현장 단어로 만들었다.
문장에 들어 있는 용어만 모델 README의 Terminology 프롬프트 형식으로 앞에 붙인다.
A: 기존 100문장(results/translate_quickmt_20261119) — 용어집 있음만 새로 돌림(없음은 translate_hymt2_20261119 결과).
B: A에 없는 새 100문장(abnormal 30 + 나머지 70, seed 3) — 용어집 없음·있음 둘 다(용어집이 A에만 맞춘 것인지 확인용).
실행: .venv-translate/Scripts/python.exe evaluation/run_translate_hymt2_glossary.py
"""
import json
from pathlib import Path
import random
import re
import statistics
import time

from llama_cpp import Llama

from run_translate_quickmt import KEYS, load_answers

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/hymt2_1.8b_gguf_a0c709d9/Hy-MT2-1.8B-Q4_K_M.gguf'
BASE = ROOT / 'results/translate_hymt2_20261119'
OUT = ROOT / 'results/translate_hymt2_glossary_20261119'
THREADS = 4
PLAIN = ('Translate the following text into Korean. Note that you should only output the translated result '
         'without any additional explanation:\n\n')
GLOSSARY = {
    'aisle': '통로', 'hallway': '복도', 'path': '경로', 'floor': '바닥', 'on floor': '바닥에',
    'block': '막다', 'blocks': '막고 있다', 'blocking': '막고 있는', 'blocked': '막힌', 'blockage': '막힘',
    'obstructing': '막고 있는', 'obstructs': '막고 있다', 'obstacle': '장애물', 'obstacles': '장애물',
    'obstruction': '장애물', 'obstructions': '장애물',
    'person': '사람', 'people': '사람', 'desk': '책상', 'table': '테이블', 'chair': '의자', 'kiosk': '키오스크',
    'monitor': '모니터', 'server': '서버', 'rack': '랙', 'shelf': '선반', 'pallet': '팔레트', 'pallet jack': '팔레트 잭',
    'cart': '카트', 'box': '상자', 'cardboard box': '종이 상자', 'cable': '케이블', 'cables': '케이블', 'wires': '전선',
    'mop': '걸레', 'bin': '쓰레기통', 'pillar': '기둥', 'stairs': '계단', 'stand': '스탠드', 'jacket': '재킷',
    'fire extinguisher': '소화기', 'laser line': '레이저 선', 'foreground': '앞쪽', 'background': '뒤쪽',
    'target': '대상', 'robot': '로봇', 'equipment': '장비', 'stationary': '정지해 있는', 'static': '정지된',
    'hazard': '위험', 'hazards': '위험', 'trip': '걸려 넘어지게 하다', 'tripping': '걸려 넘어짐',
    'lying': '누워 있는', 'fallen': '넘어진', 'spilled': '쏟아진', 'smoke': '연기', 'cluttered': '어수선한',
}


def terms(text):
    low = text.lower()
    return [(k, v) for k, v in GLOSSARY.items() if re.search(rf'\b{re.escape(k)}\b', low)]


def glossary_prompt(text):
    found = terms(text)
    if not found:
        return PLAIN
    head = 'Reference the following translations:\n' + ''.join(f'{k} translates to {v}\n' for k, v in found)
    return head + ('\nTranslate the following text into Korean. Note that you must ONLY output the translated result '
                   'without any additional explanation:\n\n')


def pick_new(exclude, n_abnormal=30, n_total=100, seed=3):
    seen, items = set(exclude), []
    for row in load_answers():
        for k in KEYS:
            if row[k] not in seen:
                seen.add(row[k])
                items.append(dict(field=k, text=row[k], status=row.get('status'), file=row['file']))
    rng = random.Random(seed)
    chosen = rng.sample([x for x in items if x['status'] == 'abnormal'], n_abnormal)
    rest = [x for x in items if x['status'] != 'abnormal']
    for i, k in enumerate(KEYS):
        chosen += rng.sample([x for x in rest if x['field'] == k], (n_total - n_abnormal) // 3 + (i < (n_total - n_abnormal) % 3))
    return chosen


def stats(ms):
    ms = sorted(ms)
    return dict(n=len(ms), mean=round(statistics.mean(ms), 1), p50=round(ms[len(ms) // 2], 1), p95=round(ms[int(len(ms) * .95) - 1], 1))


def main():
    model = Llama(str(MODEL), n_ctx=1024, n_threads=THREADS, verbose=False)

    def tr(prompt, text):
        t = time.perf_counter()
        r = model.create_chat_completion([{'role': 'user', 'content': prompt + text}], temperature=0, max_tokens=64, repeat_penalty=1.05)
        return r['choices'][0]['message']['content'].strip(), (time.perf_counter() - t) * 1000

    tr(PLAIN, 'Warm up sentence.')
    a = [json.loads(l) for l in open(BASE / 'translations.jsonl', encoding='utf-8')]
    b = pick_new({x['text'] for x in a})
    timing = {}
    for name, items, runs in (('A', a, ('glossary',)), ('B', b, ('plain', 'glossary'))):
        for run in runs:
            ms = []
            for x in items:
                prompt = PLAIN if run == 'plain' else glossary_prompt(x['text'])
                x['hymt2' if run == 'plain' else 'hymt2_glossary'], t = tr(prompt, x['text'])
                x['terms'] = [k for k, _ in terms(x['text'])]
                ms.append(t)
            timing[f'{name}_{run}'] = stats(ms)
            print(name, run, timing[f'{name}_{run}'], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, items in (('A', a), ('B', b)):
        (OUT / f'translations_{name}.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in items),
                                                        encoding='utf-8', newline='\n')
    meta = dict(model='tencent/Hy-MT2-1.8B-GGUF@a0c709d9 Q4_K_M', threads=THREADS, glossary=GLOSSARY,
                decoding='greedy, repeat_penalty 1.05, max_tokens 64', timing_ms=timing)
    (OUT / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    lines = ['# Hy-MT2 용어집 프롬프트 비교표 (11/19)', '',
             'A = 기존 100문장, B = 새 100문장. 바꾼 것은 용어집 하나. 원문은 고치지 않음.', '']
    for name, items in (('A', a), ('B', b)):
        lines += [f'## {name}', '', '| # | 필드 | 판정 | 영어 원문 | 용어집 없음 | 용어집 있음 |', '|---|---|---|---|---|---|']
        lines += [f"| {i} | {x['field']} | {x['status']} | {x['text']} | {x['hymt2']} | {x['hymt2_glossary']} |"
                  for i, x in enumerate(items, 1)]
        lines.append('')
    (OUT / 'review.md').write_text('\n'.join(lines), encoding='utf-8', newline='\n')
    print('saved', OUT)


if __name__ == '__main__':
    main()
