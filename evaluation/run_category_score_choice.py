"""2B 물체 분류: 글로 답하기(지금) vs 선택지 점수 읽기를 같은 잘린 사진으로 비교한다(Jetson .venv-edgellm, 실제 엔진).

방법(물체마다 4번 묻는다, 모두 temperature 0·reuse_context False로 실시간과 같음)
- gen_a: 지금 방식. NAME_PROMPT 그대로, 답 단어 제한(regex)으로 글을 생성.
- gen_b: 선택지 네 줄 순서만 거꾸로 한 질문으로 생성(순서에 따라 답이 바뀌는지 보기).
- score_a / score_b: 같은 두 질문에서 글 대신 첫 토큰의 상위 log 확률(num_logprobs)을 읽어 네 단어 확률로 묶는다(max_tokens 1).
  토큰이 단어의 앞부분이면 그 단어로 센다. 네 단어 합으로 다시 나눈다.
자료
- replay1104: 11/04 기록 재생 물체(정답 evaluation/crop_1104_labels.py, 나쁜 크롭 제외 290). 깊이 사실 문장은 그때 쓴 것.
- live1110: 11/10 실시간 물체(정답 results/b2_category_20261110/items_labeled.json, 122).
- recent: 11/12~11/16 실시간에서 실제로 물은 물체(정답 없음, evaluation/build_recent_category_crops.py).
실행: .venv-edgellm/bin/python evaluation/run_category_score_choice.py --out results/vlm_score_choice_20261116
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
from src import vlm_amr_queries as V
from evaluation import crop_1104_labels as L1104

_lines = V.NAME_PROMPT.splitlines()
_at = [i for i, l in enumerate(_lines) if l.split(':')[0] in V.NAME_WORDS]
assert len(_at) == 4 and _at == list(range(_at[0], _at[0] + 4))
REVERSED = '\n'.join(_lines[:_at[0]] + _lines[_at[0]:_at[-1] + 1][::-1] + _lines[_at[-1] + 1:])
assert sorted(REVERSED.splitlines()) == sorted(_lines) and REVERSED != V.NAME_PROMPT


def datasets(recent):
    folder = ROOT / 'results/vlm_crop_1104_20261105'
    facts = {(r['frame'], n['id']): n.get('facts') for r in json.loads((folder / 'replay_category.json').read_text())['rows']
             for n in r.get('named') or []}
    for i, item in enumerate(json.loads((folder / 'manifest.json').read_text())['items']):
        truth = L1104.truth(i)
        if truth:
            yield 'replay1104', f'r{i:03d}', folder / 'crops' / item['crop'], facts.get((item['frame'], item['id'])), sorted(truth), None
    folder = ROOT / 'results/b2_category_20261110'
    for x in json.loads((folder / 'items_labeled.json').read_text()):
        if x['gt']:
            yield 'live1110', f"n{x['no']:03d}", folder / 'crops' / x['crop'], x.get('facts'), [x['gt']], x['cat']
    for n, x in enumerate(json.loads((recent / 'items.json').read_text())):
        yield 'recent', f'c{n:03d}', recent / 'crops' / x['crop'], x.get('facts'), None, x['live']


def word_probs(steps):
    """첫 생성 단계의 상위 log 확률 → {단어: 확률}(네 단어 합 1). 맞는 토큰이 없으면 None."""
    if not steps:
        return None
    mass = dict.fromkeys(V.NAME_WORDS, 0.0)
    for e in steps[0]:
        piece = e.token.strip().lower()
        hits = [w for w in V.NAME_WORDS if piece and w.startswith(piece)]
        if len(hits) == 1:
            mass[hits[0]] += math.exp(e.logprob)
    total = sum(mass.values())
    return {w: v / total for w, v in mass.items()} if total > 0 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--recent', type=Path, default=ROOT / 'results/vlm_score_choice_20261116/recent')
    ap.add_argument('--logprobs', type=int, default=20)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from experimental.server import LLM, SamplingParams
    model = LLM(model=str(ROOT / 'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)

    def ask(uri, prompt, score):
        params = SamplingParams(max_tokens=1 if score else 8, temperature=0, top_k=-1, seed=1, reuse_context=False,
                                guided_decoding=V.NAME_GUIDE, num_logprobs=a.logprobs if score else 0)
        t = time.perf_counter()
        reply = model.chat([{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': uri}},
                                                          {'type': 'text', 'text': prompt}]}], params)
        ms = (time.perf_counter() - t) * 1000
        if score:
            return dict(probs=word_probs(reply.logprobs), first=reply.text, ms=ms,
                        top=[(e.token, round(e.logprob, 3)) for e in (reply.logprobs[0] if reply.logprobs else [])][:8])
        return dict(answer=reply.text, finish=reply.finish_reason, tokens=len(reply.token_ids), ms=ms)

    rows = []
    with (a.out / 'rows.jsonl').open('w', encoding='utf-8') as f:
        for n, (group, key, path, facts, truth, live) in enumerate(datasets(a.recent)):
            uri = 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()
            row = dict(group=group, key=key, crop=str(path.relative_to(ROOT)), truth=truth, live=live, facts=facts)
            for name, template in (('a', V.NAME_PROMPT), ('b', REVERSED)):
                prompt = template.replace('{FACTS}', facts + '\n' if facts else '')
                row['gen_' + name] = ask(uri, prompt, False)
                row['score_' + name] = ask(uri, prompt, True)
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            rows.append(row)
            if n % 50 == 0:
                print(n, key, row['gen_a']['answer'], row['score_a']['probs'], flush=True)
    print('done', len(rows), flush=True)


if __name__ == '__main__':
    main()
