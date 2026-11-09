"""같은 사진을 다시 넣을 때 나는 엔진 오류(Invalid encoder cache feature slice)가 어떤 순서에서 나는지 재현한다(Jetson .venv-edgellm).

사진은 11/04 프레임과 크롭이다. 순서마다 요청별 성공 여부와 시간을 적는다. 각 순서 사이에는 모델을 다시 띄워 캐시를 비운다.
실행: .venv-edgellm/bin/python evaluation/check_encoder_cache.py --dir results/vlm_crop_1104_20261105
"""
import argparse
import base64
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vlm_amr_queries as V

GUIDE = V.NAME_GUIDE
PROMPT = V.NAME_PROMPT.replace('{FACTS}', '')


def sequences(frames):
    f = frames[0]['frame'], frames[1]['frame'], frames[2]['frame']
    a, b = frames[0]['crops'], frames[1]['crops']
    return {'full_same_10': [f[0]] * 10,
            'crop_same_10': [a[0]] * 10,
            'crop_size_mix_twice': a[:3] + b[:3] + a[:3] + b[:3],
            'full_and_crop_twice': [f[0], a[0], f[1], b[0], f[0], a[0], f[1], b[0]],
            'replay_like': [f[0], *a, f[1], *b, f[2], f[0], *a, f[1], *b, f[2], f[0], *a]}


def fill_order(directory, by_frame):
    """전체 사진을 두 바퀴 돈다. 첫 바퀴에서 캐시가 차고 둘째 바퀴에서 오래된 사진을 다시 쓴다."""
    one = []
    for k, crops in by_frame.items():
        one += [directory / 'frames' / f'f{k:03d}.png'] + [directory / 'crops' / c for c in crops]
    return one + one


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dir', type=Path, required=True)
    a = ap.parse_args()
    items = json.loads((a.dir / 'manifest.json').read_text())['items']
    by_frame = {}
    for it in items:
        by_frame.setdefault(it['frame'], []).append(it['crop'])
    picks = [dict(frame=a.dir / 'frames' / f'f{k:03d}.png', crops=[a.dir / 'crops' / c for c in v]) for k, v in by_frame.items() if len(v) == 3][:3]
    from experimental.server import LLM, SamplingParams
    out = {}
    runs = sequences(picks)
    runs['fill_then_repeat'] = fill_order(a.dir, by_frame)
    for name, order in runs.items():
        model = LLM(model=str(ROOT / 'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT / 'models/edgellm'),
                    engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                    max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
        rows = []
        try:
            for path in order:
                uri = 'data:image/png;base64,' + base64.b64encode(Path(path).read_bytes()).decode()
                tick, ok, error = time.perf_counter(), True, None
                try:
                    V._ask(model, SamplingParams, [], 'NAME', uri, PROMPT, GUIDE)
                except RuntimeError as e:
                    ok, error = False, str(e)[-60:]
                rows.append(dict(image=Path(path).name, ok=ok, ms=round((time.perf_counter() - tick) * 1000), error=error))
        finally:
            model.close()
        out[name] = rows
        marks = ''.join('O' if r['ok'] else 'X' for r in rows)
        print(name, len(rows), 'fail', marks.count('X'), 'first', marks.find('X'), marks[-120:] if len(rows) > 30 else marks, [r['ms'] for r in rows][:12], flush=True)
    (a.dir / 'encoder_cache_check.json').write_text(json.dumps(out, indent=0))


if __name__ == '__main__':
    main()
