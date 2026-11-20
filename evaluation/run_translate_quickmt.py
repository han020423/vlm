"""4B 문장(see·implication·situation) 영→한 번역 시험: quickmt-en-ko(CTranslate2, CPU)(11/19).

문장은 IPC 시험 로그 data/*/ipc/*/situation.jsonl의 4B 답에서 뽑는다(같은 문장은 하나로).
abnormal 답 문장 30개 + 나머지 70개(see·implication·situation 비슷한 수)를 고정 seed로 고른다.
시간은 실제 쓰임새대로 잰다: 문장 하나씩(batch 1), 이벤트 하나 = 세 문장 한 번에(batch 3). 스레드 수별로 잰다.
실행: .venv-translate/Scripts/python.exe evaluation/run_translate_quickmt.py
"""
import argparse
import glob
import json
from pathlib import Path
import platform
import random
import statistics
import time

import ctranslate2
import sentencepiece as spm

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/quickmt_en_ko_a32fa395'
OUT = ROOT / 'results/translate_quickmt_20261119'
KEYS = ('see', 'implication', 'situation')


def load_answers():
    rows = []
    for path in sorted(glob.glob(str(ROOT / 'data/*/ipc/*/situation.jsonl'))):
        for line in open(path, encoding='utf-8'):
            try:
                answer = json.loads(line).get('answer') or {}
            except json.JSONDecodeError:
                continue
            if all(answer.get(k) for k in KEYS):
                rows.append(dict(answer, file=str(Path(path).relative_to(ROOT)).replace('\\', '/')))
    return rows


def pick(rows, n_abnormal=30, n_total=100, seed=1):
    seen, items = set(), []
    for row in rows:
        for k in KEYS:
            if row[k] not in seen:
                seen.add(row[k])
                items.append(dict(field=k, text=row[k], status=row.get('status'), file=row['file']))
    rng = random.Random(seed)
    abnormal = [x for x in items if x['status'] == 'abnormal']
    chosen = rng.sample(abnormal, n_abnormal)
    rest = [x for x in items if x['status'] != 'abnormal']
    for i, k in enumerate(KEYS):
        pool = [x for x in rest if x['field'] == k]
        chosen += rng.sample(pool, (n_total - n_abnormal) // 3 + (i < (n_total - n_abnormal) % 3))
    return len(items), chosen


class Translator:
    def __init__(self, threads):
        self.src = spm.SentencePieceProcessor(model_file=str(MODEL / 'src.spm.model'))
        self.tgt = spm.SentencePieceProcessor(model_file=str(MODEL / 'tgt.spm.model'))
        self.model = ctranslate2.Translator(str(MODEL), device='cpu', compute_type='int8', intra_threads=threads)

    def __call__(self, texts):
        tokens = self.src.encode(texts, out_type=str)
        out = self.model.translate_batch(tokens, beam_size=2, max_decoding_length=128)
        return [self.tgt.decode(r.hypotheses[0]) for r in out]


def timed(fn, *a):
    t = time.perf_counter()
    out = fn(*a)
    return out, (time.perf_counter() - t) * 1000


def stats(ms):
    ms = sorted(ms)
    return dict(n=len(ms), mean=round(statistics.mean(ms), 1), p50=round(ms[len(ms) // 2], 1),
                p95=round(ms[int(len(ms) * .95) - 1], 1), max=round(ms[-1], 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--threads', default='1,2,4')
    args = parser.parse_args()
    rows = load_answers()
    n_unique, chosen = pick(rows)
    events = [[r[k] for k in KEYS] for r in random.Random(2).sample(rows, 50)]
    OUT.mkdir(parents=True, exist_ok=True)
    timing = {}
    t0 = time.perf_counter()
    first = Translator(1)
    load_ms = (time.perf_counter() - t0) * 1000
    for threads in map(int, args.threads.split(',')):
        tr = Translator(threads)
        tr(['Warm up sentence.'])
        single, per_event = [], []
        for item in chosen:
            out, ms = timed(tr, [item['text']])
            single.append(ms)
            item['ko'] = out[0]
        for ev in events:
            per_event.append(timed(tr, ev)[1])
        timing[threads] = dict(sentence=stats(single), event_3=stats(per_event))
        print(threads, 'threads', timing[threads], flush=True)
    del first
    meta = dict(model='quickmt/quickmt-en-ko@a32fa395', compute_type='int8', beam_size=2, cpu=platform.processor(),
                ctranslate2=ctranslate2.__version__, answers=len(rows), unique_sentences=n_unique,
                load_ms=round(load_ms), timing_ms=timing)
    (OUT / 'translations.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in chosen),
                                            encoding='utf-8', newline='\n')
    (OUT / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    lines = ['# quickmt-en-ko 번역 검토표 (11/19)', '',
             f'4B 답 {len(rows)}개, 서로 다른 문장 {n_unique}개 중 100개(abnormal 답 30 + 나머지 70). 원문은 고치지 않음.', '',
             '| # | 필드 | 판정 | 영어 원문 | quickmt 번역 |', '|---|---|---|---|---|']
    for i, x in enumerate(chosen, 1):
        lines.append(f"| {i} | {x['field']} | {x['status']} | {x['text']} | {x['ko']} |")
    (OUT / 'review.md').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print('load_ms', round(load_ms), 'saved', OUT)


if __name__ == '__main__':
    main()
