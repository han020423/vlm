"""정상/이상 판단 질문을 Jetson Edge-LLM 양자화 모델로 묻고 시간과 답을 적는다(.venv-edgellm).

자료와 프롬프트는 개발 PC 시험(run_status_vlm.py)과 같다. --groups로 고른다(기본 쓰러짐 10, 위험 14, 실제 기록 25, 조건 photo/hints).
--general: 5번 status 줄을 범용 기준(STEP_GENERAL)으로 바꾼다. --way: 위험만 보는 status와 6번 way(open/blocked)(STEP_WAY). --tag: 결과 파일 이름 뒤에 붙는다.
첫 실행은 엔진을 만들므로 오래 걸린다. 엔진 준비 시간은 따로 적는다.
실행: .venv-edgellm/bin/python evaluation/time_status_jetson.py --model models/qwen3vl4b_int4_awq_128_512 --name 4b --out results/qwen3vl4b_awq_20261109
"""
import argparse
import base64
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import run_fallen_vlm as F, run_hazard_vlm as H, run_real_event_vlm as E, run_situation_110 as S
from evaluation.run_real_event_vlm import parse
from evaluation.run_status_vlm import RAW, SRC, change


def jobs(groups=('fallen', 'hazard', 'real')):
    for job in _jobs():
        if job[0] in groups:
            yield job


def _jobs():
    fallen_yolo = json.loads((SRC['fallen'] / 'yolo.json').read_text(encoding='utf-8'))
    hazard_yolo = json.loads((SRC['hazard'] / 'yolo.json').read_text(encoding='utf-8'))
    for name in F.SCENES:
        yield 'fallen', name, 'photo', F.build(name, 'photo', fallen_yolo)
        yield 'fallen', name, 'hints', F.build(name, 'yolo', fallen_yolo)
    for name in H.SCENES:
        yield 'hazard', name, 'photo', H.build(name, 'photo', hazard_yolo)
        yield 'hazard', name, 'hints', H.build(name, 'facts', hazard_yolo)
    for e in json.loads((SRC['real'] / 'events.json').read_text(encoding='utf-8')):
        yield 'real', e['id'], 'photo', E.prompt(e, False)
        yield 'real', e['id'], 'hints', E.prompt_clean(e)
    found = S.detections()
    for it in S.items():
        yield '110', it['id'], 'photo', S.PROMPT
        yield '110', it['id'], 'hints', S.with_yolo(S.PROMPT, found[it['id']])


def status_text(text, status):
    if not status:
        return text
    from src.situation import STATUS_LINES
    from evaluation.run_status_vlm import STEP_GENERAL
    general = STEP_GENERAL.splitlines()[1]
    assert general in text
    return text.replace(general, STATUS_LINES[status])


def uri(img):
    out = io.BytesIO()
    img.save(out, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(out.getvalue()).decode()


def images(group, name, events, paths, corridor=None):
    from PIL import Image
    pics = _images(group, name, events, paths)
    if corridor:
        pics[-1] = uri(Image.open(corridor / group / f'{name}.png').convert('RGB'))
    return pics


def _images(group, name, events, paths):
    from PIL import Image
    if group == '110':
        img = Image.open(paths[name]).convert('RGB')
        return [uri(img.resize((512, round(img.height * 512 / img.width)), Image.BOX))]
    if group == 'real':
        return [uri(Image.open(SRC['real'] / 'images' / f'{n}.png').convert('RGB')) for n in events[name]['files']]
    base = uri(Image.open(RAW[group] / f'{name}.png').convert('RGB').resize((512, 384), Image.BOX))
    return [base, base, uri(Image.open(SRC[group] / 'images' / f'{name}.png').convert('RGB'))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--groups', default='fallen,hazard,real')
    ap.add_argument('--general', action='store_true')
    ap.add_argument('--way', action='store_true')
    ap.add_argument('--status', choices=('amr', 'amr_cable', 'amr_strict', 'amr_strict2', 'amr_strict3', 'amr_strict4'), help='--general과 함께: 5번 줄을 src.situation.STATUS_LINES[이 값]으로')
    ap.add_argument('--corridor', type=Path, help='corridor_prepare.py 결과 폴더. 마지막 사진을 통로 칠한 사진으로 바꾸고 way를 통로 기준으로 묻는다.')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    groups = a.groups.split(',')
    paths = {i['id']: i['path'] for i in S.items()} if '110' in groups else {}
    a.out.mkdir(parents=True, exist_ok=True)
    events = {e['id']: e for e in json.loads((SRC['real'] / 'events.json').read_text(encoding='utf-8'))}
    from experimental.server import LLM, SamplingParams
    tick = time.perf_counter()
    model = LLM(model=str((ROOT / a.model).resolve()), cache_dir=str((ROOT / 'models/edgellm').resolve()),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    ready_s = time.perf_counter() - tick
    print(a.name, 'ready', round(ready_s), 's', flush=True)
    rows = []
    try:
        for group, name, variant, text in jobs(groups):
            content = [{'type': 'image_url', 'image_url': {'url': u}} for u in images(group, name, events, paths, a.corridor)]
            content.append({'type': 'text', 'text': status_text(change(text, general=a.general, way=a.way, corridor=bool(a.corridor)), a.status)})
            tick = time.perf_counter()
            reply = model.chat([{'role': 'user', 'content': content}],
                               SamplingParams(max_tokens=170, temperature=0, top_k=-1, seed=1, reuse_context=False))
            ms = (time.perf_counter() - tick) * 1000
            obj, status = parse(reply.text)
            rows.append(dict(group=group, id=name, variant=variant, ms=ms, prompt_tokens=reply.prompt_tokens, output_tokens=len(reply.token_ids),
                             finish=reply.finish_reason, status=status, parsed=obj, raw=reply.text))
            print(a.name, group, name, variant, status, (obj or {}).get('status'), round(ms), len(reply.token_ids), flush=True)
    finally:
        model.close()
    (a.out / f'rows_jetson_{a.name}{a.tag}.json').write_text(json.dumps(dict(ready_s=ready_s, rows=rows), indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
