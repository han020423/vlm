#!/usr/bin/env python3
"""4B 문장 번역 혼합 방식 속도 시험(11/19, 노트북·IPC용). quickmt(2차 학습) 기본, 모르는 단어가 든 문장만 Hy-MT2(용어집).

필요한 것(같은 폴더): quickmt/(CTranslate2 모델 + src/tgt.spm.model), Hy-MT2-1.8B-Q4_K_M.gguf, bench_data.json
bench_data.json: events(3문장씩 묶은 이벤트), groups(이벤트별 log/synth), sentences(합성 시험 문장), vocab(학습 데이터 영어 단어), glossary
단어 바꾸기 표는 아직 없으므로, Hy-MT2로 가는 비율은 표가 없을 때(가장 많이 가는 경우)다.
실행: python3 bench_translate_hybrid.py [--threads 4]
"""
import argparse
import json
from pathlib import Path
import platform
import re
import statistics
import time

import ctranslate2
from llama_cpp import Llama
import sentencepiece as spm

HERE = Path(__file__).resolve().parent
PLAIN = ('Translate the following text into Korean. Note that you should only output the translated result '
         'without any additional explanation:\n\n')


def words(text):
    return set(re.findall(r'[a-z]+', text.lower()))


def stats(ms):
    ms = sorted(ms)
    if not ms:
        return None
    return dict(n=len(ms), mean=round(statistics.mean(ms), 1), p50=round(ms[len(ms) // 2], 1),
                p95=round(ms[max(0, int(len(ms) * .95) - 1)], 1), max=round(ms[-1], 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    data = json.loads((HERE / 'bench_data.json').read_text(encoding='utf-8'))
    vocab, glossary = set(data['vocab']), data['glossary']

    t = time.perf_counter()
    src = spm.SentencePieceProcessor(model_file=str(HERE / 'quickmt/src.spm.model'))
    tgt = spm.SentencePieceProcessor(model_file=str(HERE / 'quickmt/tgt.spm.model'))
    qmt = ctranslate2.Translator(str(HERE / 'quickmt'), device='cpu', compute_type='int8', intra_threads=args.threads)
    load_q = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    hy = Llama(str(HERE / 'Hy-MT2-1.8B-Q4_K_M.gguf'), n_ctx=1024, n_threads=args.threads, verbose=False)
    load_h = (time.perf_counter() - t) * 1000

    def quick(texts):
        res = qmt.translate_batch(src.encode(texts, out_type=str), beam_size=2, max_decoding_length=128)
        return [tgt.decode(r.hypotheses[0]) for r in res]

    def hymt(text):
        found = [(k, v) for k, v in glossary.items() if re.search(rf'\b{re.escape(k)}\b', text.lower())]
        prompt = PLAIN if not found else ('Reference the following translations:\n' + ''.join(f'{k} translates to {v}\n' for k, v in found)
                                          + '\nTranslate the following text into Korean. Note that you must ONLY output the translated result '
                                            'without any additional explanation:\n\n')
        r = hy.create_chat_completion([{'role': 'user', 'content': prompt + text}], temperature=0, max_tokens=64, repeat_penalty=1.05)
        return r['choices'][0]['message']['content'].strip()

    def event(texts):
        """이벤트 하나: 모르는 단어 없는 문장은 quickmt로 한 번에, 있는 문장은 Hy-MT2로 하나씩."""
        unknown = [bool(words(x) - vocab) for x in texts]
        t0 = time.perf_counter()
        known = [x for x, u in zip(texts, unknown) if not u]
        out_q = iter(quick(known)) if known else iter(())
        out = [hymt(x) if u else next(out_q) for x, u in zip(texts, unknown)]
        return out, (time.perf_counter() - t0) * 1000, sum(unknown)

    quick(['Warm up sentence.'])
    hymt('Warm up sentence.')
    ms_q1 = []
    for x in data['sentences'][:60]:
        t0 = time.perf_counter(); quick([x]); ms_q1.append((time.perf_counter() - t0) * 1000)
    ms_h1 = []
    for x in data['sentences'][:20]:
        t0 = time.perf_counter(); hymt(x); ms_h1.append((time.perf_counter() - t0) * 1000)
    by_n, rows = {}, []
    for ev in data['events']:
        out, ms, n = event(ev)
        by_n.setdefault(n, []).append(ms)
        rows.append(dict(texts=ev, out=out, ms=round(ms, 1), hymt2_sentences=n))
    for r, g in zip(rows, data['groups']):
        r['group'] = g
    all_ms = [r['ms'] for r in rows]
    groups = {g: dict(events=len(v), events_with_hymt2=sum(r['hymt2_sentences'] > 0 for r in v), event_ms=stats([r['ms'] for r in v]))
              for g in dict.fromkeys(data['groups']) for v in [[r for r in rows if r['group'] == g]]}
    result = dict(host=platform.node(), cpu=platform.processor() or platform.machine(), threads=args.threads,
                  load_ms=dict(quickmt=round(load_q), hymt2=round(load_h)),
                  quickmt_sentence_ms=stats(ms_q1), hymt2_sentence_ms=stats(ms_h1),
                  events=len(rows), events_with_hymt2=sum(r['hymt2_sentences'] > 0 for r in rows),
                  sentences_to_hymt2=sum(r['hymt2_sentences'] for r in rows),
                  event_ms_all=stats(all_ms), groups=groups, event_ms_by_hymt2_sentences={str(k): stats(v) for k, v in sorted(by_n.items())})
    out_dir = HERE / f'result_t{args.threads}'
    out_dir.mkdir(exist_ok=True)
    (out_dir / 'events.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    (out_dir / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
