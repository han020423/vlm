"""4B 문장 영→한 번역 시험: Hy-MT2-1.8B Q4_K_M(llama.cpp, CPU)(11/19). quickmt와 같은 100문장으로 비교한다.

문장은 run_translate_quickmt.py가 고른 results/translate_quickmt_20261119/translations.jsonl을 그대로 쓴다.
프롬프트는 모델 README의 기본 번역 프롬프트(영어판). 같은 입력에 같은 출력이 나오게 greedy(temperature 0)로 돌린다
(README 권장은 0.7, repetition_penalty 1.05는 따름). 이벤트 하나 = 세 문장을 차례로 번역한 합계 시간.
실행: .venv-translate/Scripts/python.exe evaluation/run_translate_hymt2.py
"""
import argparse
import json
from pathlib import Path
import platform
import random
import statistics
import time

import llama_cpp
from llama_cpp import Llama

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/hymt2_1.8b_gguf_a0c709d9/Hy-MT2-1.8B-Q4_K_M.gguf'
QUICK = ROOT / 'results/translate_quickmt_20261119'
OUT = ROOT / 'results/translate_hymt2_20261119'
PROMPT = ('Translate the following text into Korean. Note that you should only output the translated result '
          'without any additional explanation:\n\n')


def stats(ms):
    ms = sorted(ms)
    return dict(n=len(ms), mean=round(statistics.mean(ms), 1), p50=round(ms[len(ms) // 2], 1),
                p95=round(ms[int(len(ms) * .95) - 1], 1), max=round(ms[-1], 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--threads', default='1,2,4')
    parser.add_argument('--events', type=int, default=20)
    args = parser.parse_args()
    items = [json.loads(l) for l in open(QUICK / 'translations.jsonl', encoding='utf-8')]
    events = [items[i:i + 3] for i in random.Random(2).sample(range(0, len(items) - 2), args.events)]
    OUT.mkdir(parents=True, exist_ok=True)
    timing = {}
    for threads in map(int, args.threads.split(',')):
        t0 = time.perf_counter()
        model = Llama(str(MODEL), n_ctx=512, n_threads=threads, verbose=False)
        load_ms = (time.perf_counter() - t0) * 1000

        def tr(text):
            t = time.perf_counter()
            r = model.create_chat_completion([{'role': 'user', 'content': PROMPT + text}], temperature=0,
                                             max_tokens=64, repeat_penalty=1.05)
            return r['choices'][0]['message']['content'].strip(), (time.perf_counter() - t) * 1000, r['usage']['completion_tokens']

        tr('Warm up sentence.')
        single, tokens = [], []
        for item in items:
            item['quickmt'] = item.pop('ko', item.get('quickmt'))
            item['hymt2'], ms, n = tr(item['text'])
            single.append(ms)
            tokens.append(n)
        per_event = [sum(tr(x['text'])[1] for x in ev) for ev in events]
        timing[threads] = dict(load_ms=round(load_ms), sentence=stats(single), event_3=stats(per_event),
                               mean_out_tokens=round(statistics.mean(tokens), 1))
        print(threads, 'threads', timing[threads], flush=True)
        del model
    meta = dict(model='tencent/Hy-MT2-1.8B-GGUF@a0c709d9 Q4_K_M', license='Apache-2.0', runtime=f'llama-cpp-python {llama_cpp.__version__}',
                cpu=platform.processor(), decoding='greedy, repeat_penalty 1.05, max_tokens 64', prompt=PROMPT, timing_ms=timing)
    (OUT / 'translations.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in items),
                                            encoding='utf-8', newline='\n')
    (OUT / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    lines = ['# quickmt-en-ko vs Hy-MT2-1.8B 번역 비교표 (11/19)', '',
             '같은 100문장(4B 답, abnormal 30 + 나머지 70). 원문은 고치지 않음.', '',
             '| # | 필드 | 판정 | 영어 원문 | quickmt | Hy-MT2 |', '|---|---|---|---|---|---|']
    for i, x in enumerate(items, 1):
        lines.append(f"| {i} | {x['field']} | {x['status']} | {x['text']} | {x['quickmt']} | {x['hymt2']} |")
    (OUT / 'review.md').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print('saved', OUT)


if __name__ == '__main__':
    main()
