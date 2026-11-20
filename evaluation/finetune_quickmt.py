"""quickmt-en-ko를 4B 문장 정답 번역으로 추가 학습(eole, CPU)하고 평가 200문장으로 비교한다(11/19).

정답: data/translation_ko_20261119/units.jsonl + ko_*.json(style_guide.md 기준 번역).
나누기: split=eval 200문장(앞의 quickmt·Hy-MT2 비교와 같은 A·B)은 학습·체크포인트 고르기에 쓰지 않는다.
나머지 1,132문장 중 100문장(seed 1)을 dev로 떼어 체크포인트를 고르고, 1,032문장으로 학습한다.
체크포인트마다 CTranslate2 int8로 바꿔 dev chrF로 고른 뒤, 원래 모델·Hy-MT2(용어집)와 평가 200문장에서 비교한다.
실행: .venv-translate/Scripts/python.exe evaluation/finetune_quickmt.py [--steps 300 --lr 5e-5]
2차(11/19): --extra로 합성 이상 상황 문장(synth_train_*.jsonl)을 학습에 더하고, --synth-test(따로 만든 합성 시험 문장)와
--compare(1차 학습 모델 CT2 폴더)로 원래·1차·이번 모델을 비교한다. 학습 설정(스텝·lr·배치)은 1차와 같게 둔다.
"""
import argparse
import json
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys
import time

import ctranslate2
import sacrebleu
import sentencepiece as spm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/translation_ko_20261119'
BASE = ROOT / 'models/quickmt_en_ko_a32fa395'
HY = ROOT / 'results/translate_hymt2_glossary_20261119'
VENV = Path(sys.executable).parent


def load_refs(data=DATA):
    units = [json.loads(l) for l in open(data / 'units.jsonl', encoding='utf-8')]
    ko = {}
    for path in sorted(data.glob('ko_*.json')):
        ko.update(json.loads(path.read_text(encoding='utf-8')))
    missing = [u['id'] for u in units if not ko.get(str(u['id']))]
    assert not missing, f'정답 없음: {missing[:10]}'
    for u in units:
        u['ref'] = ko[str(u['id'])]
    return units


class Ct2:
    def __init__(self, path, threads=4):
        self.src = spm.SentencePieceProcessor(model_file=str(BASE / 'src.spm.model'))
        self.tgt = spm.SentencePieceProcessor(model_file=str(BASE / 'tgt.spm.model'))
        self.model = ctranslate2.Translator(str(path), device='cpu', compute_type='int8', intra_threads=threads)

    def __call__(self, texts, batch=32):
        out = []
        for i in range(0, len(texts), batch):
            res = self.model.translate_batch(self.src.encode(texts[i:i + batch], out_type=str), beam_size=2, max_decoding_length=128)
            out += [self.tgt.decode(r.hypotheses[0]) for r in res]
        return out


def chrf(hyp, ref):
    return round(sacrebleu.corpus_chrf(hyp, [ref]).score, 2)


def english_left(text):
    return bool(re.search(r'[A-Za-z]{2,}', re.sub(r'\bAMR\b|Firefox', '', text)))


def write_lines(path, lines):
    path.write_text(''.join(x.replace('\n', ' ') + '\n' for x in lines), encoding='utf-8', newline='\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--batch-tokens', type=int, default=1024)
    parser.add_argument('--save-every', type=int, default=50)
    parser.add_argument('--out', default='results/quickmt_ft_20261119')
    parser.add_argument('--data', default=str(DATA), help='정답 폴더(시험용으로 바꿀 때만)')
    parser.add_argument('--extra', default='', help='학습에 더할 합성 문장 파일 패턴(정답 폴더 기준), 예: synth_train_*.jsonl')
    parser.add_argument('--synth-test', default='', help='합성 시험 문장 파일(정답 폴더 기준)')
    parser.add_argument('--compare', default='', help='비교할 이전 학습 모델 CT2 폴더')
    args = parser.parse_args()
    out = ROOT / args.out
    units = load_refs(Path(args.data))
    ev = [u for u in units if u['split'] == 'eval']
    rest = [u for u in units if u['split'] == 'train']
    random.Random(1).shuffle(rest)
    dev, train = rest[:100], rest[100:]
    data = Path(args.data)
    synth_test = [json.loads(l) for l in open(data / args.synth_test, encoding='utf-8')] if args.synth_test else []
    held = {u['text'] for u in ev + dev} | {x['text'] for x in synth_test}
    extra = [json.loads(l) for pat in filter(None, [args.extra]) for p in sorted(data.glob(pat)) for l in open(p, encoding='utf-8')]
    words = lambda t: set(re.findall(r'[a-z]+', t.lower()))
    test_words = [words(x['text']) for x in synth_test]
    near = lambda t: any(len(words(t) & w) / len(words(t) | w) >= .8 for w in test_words)  # 합성 시험과 거의 같은 문장은 학습에서 뺌
    extra = [dict(text=x['text'], ref=x['ko']) for x in extra if x['text'] not in held and not near(x['text'])]
    train = [u for u in train if not near(u['text'])] + extra
    print(f'extra {len(extra)}', flush=True)
    print(f'train {len(train)}, dev {len(dev)}, eval {len(ev)}', flush=True)
    work = out / 'work'
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for name, items in (('train', train), ('dev', dev)):
        write_lines(work / f'{name}.en', [u['text'] for u in items])
        write_lines(work / f'{name}.ko', [u['ref'] for u in items])
    vocab = json.loads((BASE / 'eole-model/vocab.json').read_text(encoding='utf-8'))
    for side in ('src', 'tgt'):  # build_vocab가 파일을 요구한다. 실제로는 train_from의 어휘를 그대로 쓴다.
        write_lines(work / f'{side}.vocab', [f'{t}\t1' for t in vocab[side]])
        shutil.copy(BASE / f'{side}.spm.model', work / f'{side}.spm.model')
    w = work.as_posix()
    config = f"""save_data: {w}/data
overwrite: true
seed: 1234
report_every: 10
tensorboard: false  # train_from 설정(true)을 이어받아 저장소 루트에 tensorboard/를 만들지 않게
src_vocab: {w}/src.vocab
tgt_vocab: {w}/tgt.vocab
src_vocab_size: 20000
tgt_vocab_size: 20000
vocab_size_multiple: 8
share_vocab: false
n_sample: 0
data:
  corpus_1:
    path_src: {w}/train.en
    path_tgt: {w}/train.ko
  valid:
    path_src: {w}/dev.en
    path_tgt: {w}/dev.ko
transforms: [sentencepiece, filtertoolong]
transforms_configs:
  sentencepiece:
    src_subword_model: {w}/src.spm.model
    tgt_subword_model: {w}/tgt.spm.model
  filtertoolong:
    src_seq_length: 256
    tgt_seq_length: 256
training:
  train_from: {(BASE / 'eole-model').as_posix()}
  reset_optim: all
  model_path: {w}/model
  keep_checkpoint: 20
  save_checkpoint_steps: {args.save_every}
  train_steps: {args.steps}
  valid_steps: {args.save_every}
  world_size: 1
  gpu_ranks: []
  batch_type: tokens
  batch_size: {args.batch_tokens}
  valid_batch_size: 2048
  batch_size_multiple: 1
  accum_count: [1]
  accum_steps: [0]
  compute_dtype: fp32
  optim: adamw
  learning_rate: {args.lr}
  decay_method: none
  adam_beta2: 0.998
  bucket_size: 2048
  num_workers: 0
  dropout_steps: [0]
  dropout: [0.1]
  attention_dropout: [0.1]
  max_grad_norm: 2
  label_smoothing: 0.1
  normalization: tokens
"""
    (work / 'config.yaml').write_text(config, encoding='utf-8', newline='\n')
    t0 = time.time()
    with open(out / 'train.log', 'w', encoding='utf-8') as log:
        subprocess.run([sys.executable, str(ROOT / 'evaluation/eole_train_win.py'), 'train', '-config', str(work / 'config.yaml')], check=True, stdout=log, stderr=subprocess.STDOUT)
    train_s = time.time() - t0
    print(f'train {train_s:.0f} s', flush=True)

    dev_scores, best = {}, None
    for step_dir in sorted((work / 'model').glob('step_*'), key=lambda p: int(p.name.split('_')[1])):
        ct2 = work / f'ct2_{step_dir.name}'
        subprocess.run([str(VENV / 'python.exe'), '-m', 'ctranslate2.converters.eole_ct2', '--model_path', step_dir.as_posix(),  # 역슬래시면 eole 설정 치환에서 JSON이 깨짐
                        '--output_dir', ct2.as_posix(), '--quantization', 'int8', '--force'], check=True, capture_output=True)
        score = chrf(Ct2(ct2)([u['text'] for u in dev]), [u['ref'] for u in dev])
        dev_scores[step_dir.name] = score
        print(step_dir.name, 'dev chrF', score, flush=True)
        if best is None or score > dev_scores[best]:
            best = step_dir.name
    base_dev = chrf(Ct2(BASE)([u['text'] for u in dev]), [u['ref'] for u in dev])
    print('base dev chrF', base_dev, 'best', best, flush=True)

    hy = {}
    for name in ('A', 'B'):
        for l in open(HY / f'translations_{name}.jsonl', encoding='utf-8'):
            x = json.loads(l)
            hy[x['text']] = x['hymt2_glossary']
    texts, refs = [u['text'] for u in ev], [u['ref'] for u in ev]
    tuned = Ct2(work / f'ct2_{best}', threads=4)
    prev = Ct2(Path(args.compare)) if args.compare else None
    systems = dict(base=Ct2(BASE)(texts), **(dict(prev=prev(texts)) if prev else {}), tuned=tuned(texts), hymt2_glossary=[hy[t] for t in texts])
    ms = []
    tuned([texts[0]])
    for t in texts:
        s = time.perf_counter()
        tuned([t], batch=1)
        ms.append((time.perf_counter() - s) * 1000)
    abn = [i for i, u in enumerate(ev) if 'abnormal' in u['status']]
    summary = dict(train=len(train), dev=len(dev), n_eval=len(ev), steps=args.steps, lr=args.lr, batch_tokens=args.batch_tokens,
                   train_s=round(train_s), dev_chrf=dict(base=base_dev, **dev_scores), best=best,
                   eval={k: dict(chrf=chrf(v, refs), chrf_abnormal=chrf([v[i] for i in abn], [refs[i] for i in abn]),
                                 exact=sum(a == b for a, b in zip(v, refs)), english_left=sum(map(english_left, v)))
                         for k, v in systems.items()},
                   extra=len(extra), tuned_ms_per_sentence=dict(mean=round(statistics.mean(ms), 1), p95=round(sorted(ms)[int(len(ms) * .95) - 1], 1)))
    if synth_test:
        st, sr = [x['text'] for x in synth_test], [x['ko'] for x in synth_test]
        sab = [i for i, x in enumerate(synth_test) if x['kind'] == 'abnormal']
        ssys = dict(base=Ct2(BASE)(st), **(dict(prev=prev(st)) if prev else {}), tuned=tuned(st))
        summary['synth_test'] = {k: dict(chrf=chrf(v, sr), chrf_abnormal=chrf([v[i] for i in sab], [sr[i] for i in sab]),
                                         exact=sum(a == b for a, b in zip(v, sr)), english_left=sum(map(english_left, v)))
                                 for k, v in ssys.items()}
        (out / 'synth_test.jsonl').write_text(''.join(json.dumps(dict(x, **{k: v[i] for k, v in ssys.items()}), ensure_ascii=False) + '\n'
                                                      for i, x in enumerate(synth_test)), encoding='utf-8', newline='\n')
        cols = list(ssys)
        rows = ['# 합성 이상 상황 시험 문장 비교표 (11/19)', '', f'{len(st)}문장(학습에 안 씀, 따로 만듦).', '',
                '| # | 종류 | 영어 원문 | 정답 | ' + ' | '.join(cols) + ' |', '|---|---|---|---|' + '---|' * len(cols)]
        rows += [f"| {i} | {x['kind']} | {x['text']} | {x['ko']} | " + ' | '.join(ssys[c][i - 1] for c in cols) + ' |'
                 for i, x in enumerate(synth_test, 1)]
        (out / 'synth_review.md').write_text('\n'.join(rows) + '\n', encoding='utf-8', newline='\n')
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    (out / 'eval.jsonl').write_text(''.join(json.dumps(dict(id=u['id'], text=u['text'], status=u['status'], ref=u['ref'],
                                                            **{k: v[i] for k, v in systems.items()}), ensure_ascii=False) + '\n'
                                            for i, u in enumerate(ev)), encoding='utf-8', newline='\n')
    lines = ['# quickmt 추가 학습 평가표 (11/19)', '', f'평가 200문장(학습에 안 씀). 체크포인트 {best}(dev chrF로 고름).', '',
             '| # | 판정 | 영어 원문 | 정답 | 원래 quickmt | 학습한 quickmt | Hy-MT2+용어집 |', '|---|---|---|---|---|---|---|']
    cols = list(systems)
    lines[-2:] = ['| # | 판정 | 영어 원문 | 정답 | ' + ' | '.join(cols) + ' |', '|---|---|---|---|' + '---|' * len(cols)]
    lines += [f"| {i} | {','.join(u['status'])} | {u['text']} | {u['ref']} | " + ' | '.join(systems[c][i - 1] for c in cols) + ' |'
              for i, u in enumerate(ev, 1)]
    (out / 'review.md').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
