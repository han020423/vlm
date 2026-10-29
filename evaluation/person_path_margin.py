"""compare_person_path의 네 안에 대해 첫 토큰의 yes/no 로그확률 차이를 기록한다(Jetson, 진단용).

답(argmax)만으로는 모델이 장면을 구분하지 못하는지, 한쪽으로 쏠렸을 뿐인지 알 수 없다.
margin = logP(사람 있음 쪽 답) - logP(반대 답). NEG는 'no'가 사람 있음이다.
정답이 있으면 margin의 AUC(정답 yes/no 구분 능력, 0.5=무작위)를 계산한다.
실행: .venv-edgellm/bin/python evaluation/person_path_margin.py --frames <폴더> --out <폴더> [--labels ...] [--score-only]
"""
import argparse
import base64
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.compare_person_path import VARIANTS, GUIDE, GUIDES_BY_VARIANT, IMAGE_KEY
from src import vlm_amr_queries as V

COUNT_VARIANTS = ('MIXC',)
# B2N: 실시간 프로그램 방식. 탐지된 사람 중 가장 가까운 1명에게 B2(통로 안/옆/밖)를 묻고 in_path면 '사람 있음'.
# margin = logP(in_path) - log(P(beside)+P(away))
B2_VARIANT = 'B2N'
from src.fast_queries import word_token_id
from evaluation.measure_query_latency import ask


def auc(pos, neg):
    if not pos or not neg:
        return None
    wins = sum((p > n) + .5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--score-only', action='store_true')
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS), help='실행할 안(B2N 포함). 기존 margins.json의 다른 안 기록은 유지한다')
    args = parser.parse_args()
    if args.score_only:
        rows = json.loads((args.out / 'margins.json').read_text())
    else:
        from experimental.server import LLM, SamplingParams
        frames = json.loads((args.frames / 'frames.json').read_text())
        model = LLM(model=str((ROOT / 'models/qwen3vl2b_int4_awq_128').resolve()), cache_dir=str((ROOT / 'models/edgellm').resolve()),
                    engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                    max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
        yes_id, no_id = (word_token_id(str(model.bundle_dir), w) for w in ('yes', 'no'))
        digit_ids = [word_token_id(str(model.bundle_dir), d) for d in '0123']
        tok = json.loads((Path(model.bundle_dir) / 'tokenizer.json').read_text(encoding='utf-8'))['model']['vocab']
        # B2 답 단어의 첫 토큰(in / beside / away). in_path는 'in'으로 시작한다.
        b2_first = {w: tok.get(t) for w, t in (('in_path', 'in'), ('beside', 'beside'), ('away', 'away'))}
        old = args.out / 'margins.json'
        rows = [r for r in json.loads(old.read_text()) if r['variant'] not in args.variants] if old.exists() else []
        try:
            ask(model, SamplingParams, 'data:image/png;base64,' + base64.b64encode((args.frames / frames[0]['file']).read_bytes()).decode(),
                VARIANTS['P0'], GUIDE, False)  # 첫 호출 준비
            for f in frames:
                for name in args.variants:
                    extra = {}
                    if name == B2_VARIANT:
                        target = V.choose_person([dict(id=p['id'], class_id='person',
                                                       bbox=[(p['box1000'][0] + p['box1000'][2]) / 2, 0,
                                                             p['box1000'][2] - p['box1000'][0], p['box1000'][3] - p['box1000'][1]],
                                                       position=[0, 0, p['distance_m']] if p.get('distance_m') else None)
                                                  for p in f['people']])
                        if target is None:
                            continue
                        pos = V.position_phrase(target['bbox'][0], 1000, (target.get('position') or [None] * 3)[2])
                        text, guide, image = V.B2.replace('{POS}', pos), V.GUIDES['B2'], f['file']
                        extra = dict(position_phrase=pos, target_id=target['id'])
                    else:
                        text, guide = VARIANTS[name], GUIDES_BY_VARIANT.get(name, GUIDE)
                        key = IMAGE_KEY.get(name, 'file')
                        if key not in f:
                            continue  # 이 안의 이미지가 없는 프레임(깊이·카메라 정보 없음)
                        image = f[key]
                    started = time.perf_counter()
                    uri = 'data:image/png;base64,' + base64.b64encode((args.frames / image).read_bytes()).decode()
                    reply = model.chat([{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': uri}},
                                                                     {'type': 'text', 'text': text}]}],
                                       SamplingParams(max_tokens=8 if name == B2_VARIANT else 2, temperature=0, top_k=-1, seed=1,
                                                      reuse_context=False, guided_decoding=guide, num_logprobs=10))
                    first = {e.token_id: e.logprob for e in reply.logprobs[0]} if reply.logprobs else {}
                    if name == B2_VARIANT:
                        lp = {w: first.get(t) for w, t in b2_first.items()}
                        others = [v for w, v in lp.items() if w != 'in_path' and v is not None]
                        margin = None if lp['in_path'] is None or not others else lp['in_path'] - math.log(sum(math.exp(v) for v in others))
                        extra['raw_answer'] = reply.text
                        answer = 'yes' if reply.text == 'in_path' else 'no'
                        lp_yes = lp_no = None
                    elif name in COUNT_VARIANTS:
                        # 인원수 답: logP(1 이상) - logP(0)
                        lp_zero = first.get(digit_ids[0])
                        rest = [first[i] for i in digit_ids[1:] if i in first]
                        margin = None if lp_zero is None or not rest else math.log(sum(math.exp(v) for v in rest)) - lp_zero
                        extra['raw_answer'] = reply.text
                        answer = 'no' if reply.text.strip() == '0' else 'yes'
                        lp_yes = lp_no = None
                    else:
                        lp_yes, lp_no = first.get(yes_id), first.get(no_id)
                        margin = None if lp_yes is None or lp_no is None else lp_yes - lp_no
                        if margin is not None and name == 'NEG':
                            margin = -margin
                        answer = reply.text
                    rows.append(dict(file=f['file'], variant=name, answer=answer, lp_yes=lp_yes, lp_no=lp_no, margin=margin,
                                     ms=(time.perf_counter() - started) * 1000, **extra))
        finally:
            model.close()
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'margins.json').write_text(json.dumps(rows, indent=1))
    summary = {}
    labels = json.loads(args.labels.read_text(encoding='utf-8'))['labels'] if args.labels else {}
    for name in sorted({r['variant'] for r in rows}):
        rs = [r for r in rows if r['variant'] == name]
        s = dict(missing_margin=sum(r['margin'] is None for r in rs))
        if labels:
            pos = [r['margin'] for r in rs if labels.get(r['file']) == 'yes' and r['margin'] is not None]
            neg = [r['margin'] for r in rs if labels.get(r['file']) == 'no' and r['margin'] is not None]
            s.update(auc=auc(pos, neg), auc_new33=auc([r['margin'] for r in rs if labels.get(r['file']) == 'yes' and r['file'][0] == 'n' and r['margin'] is not None],
                                                       [r['margin'] for r in rs if labels.get(r['file']) == 'no' and r['file'][0] == 'n' and r['margin'] is not None]),
                     margin_mean_gt_yes=sum(pos) / len(pos) if pos else None, margin_mean_gt_no=sum(neg) / len(neg) if neg else None)
        summary[name] = s
    (args.out / 'margin_summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
