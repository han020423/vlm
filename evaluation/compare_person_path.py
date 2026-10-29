"""프레임 단위 '진행 통로 안에 사람이 있나' 개선안 비교(Jetson). 각 안은 P0에서 한 가지만 바꾼다.

- P0: 기준(compare_any_person.P0)
- NEG: 질문을 뒤집음("사람이 없나?"). 채점 때 yes/no를 바꿔 '사람 있음' 판정으로 맞춘다
- TXT: 진행 통로 범위를 말로 설명(폭 약 0.9m, 약 5m까지)
- IMG: 진행 통로를 이미지 바닥에 초록색으로 그림(evaluation/corridor_overlay.py) + 초록 영역을 묻는 문구
- MIX: IMG 이미지 + TXT의 통로 설명을 초록 영역 설명으로 합친 문구
각 프레임에서 안의 실행 순서를 돌려 순서에 따른 지연 차이를 줄인다.
실행: .venv-edgellm/bin/python evaluation/compare_person_path.py --frames <폴더> --out <폴더> [--labels ...] [--score-only]
"""
import argparse
import base64
import collections
import hashlib
import json
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.measure_query_latency import ask
from evaluation.compare_any_person import P0

NEG = """Look at the floor passage straight ahead of the camera.
Is the open floor of that passage free of people?
Return ONLY one word:
yes: no person stands on that open floor.
no: at least one person stands on it.
Judge position only. No explanation."""
TXT = """The robot's travel path is the floor strip straight ahead of the camera, about 0.9 m wide and up to about 5 m ahead.
In the image, this strip starts at the bottom of the image and narrows toward the image center.
Is any person standing inside this travel path?
Return ONLY one word:
yes: at least one person's feet are inside the travel path.
no: no person's feet are inside the travel path.
Judge position only. No explanation."""
IMG = """The green area on the floor is the robot's travel path.
Is any person standing inside the green area?
Return ONLY one word:
yes: at least one person's feet are inside the green area.
no: no person's feet are inside the green area.
Judge position only. No explanation."""
MIX = """The green area on the floor is the robot's travel path: the floor strip straight ahead of the camera, about 0.9 m wide and up to about 5 m ahead.
In the image, this strip starts at the bottom of the image and narrows toward the image center.
Is any person standing inside the green area?
Return ONLY one word:
yes: at least one person's feet are inside the green area.
no: no person's feet are inside the green area.
Judge position only. No explanation."""
VARIANTS = {'P0': P0, 'NEG': NEG, 'TXT': TXT, 'IMG': IMG, 'MIX': MIX}


def include_sitting(text):
    """'서 있는 사람/발' 기준을 앉은 사람도 포함하도록 바꾼 문구(*S 안). 다른 부분은 그대로."""
    out = (text.replace('Is any person standing on the open floor of that passage?',
                        'Is any person (standing, walking or sitting) on the open floor of that passage?')
               .replace('yes: at least one person stands on that open floor.', 'yes: at least one person is on that open floor.')
               .replace('no: no person stands on it.', 'no: no person is on it.')
               .replace('Is any person standing inside', 'Is any person (standing, walking or sitting) inside')
               .replace("yes: at least one person's feet are inside", 'yes: at least one person is inside')
               .replace("no: no person's feet are inside", 'no: no person is inside'))
    assert out != text and 'standing on' not in out and 'feet' not in out
    return out


for _name in ('P0', 'TXT', 'IMG', 'MIX'):
    VARIANTS[_name + 'S'] = include_sitting(VARIANTS[_name])

# MIX에서 한 가지씩만 바꾼 안
_MIX_LINES = MIX.split('\n')
# MIXX: 통로 끝 너머 먼 사람은 제외한다는 문장 한 줄 추가
VARIANTS['MIXX'] = '\n'.join(_MIX_LINES[:2] + ['People in the background beyond the far end of the green area are outside the path.'] + _MIX_LINES[2:])
# MIXM: 이미지에 탐지된 사람 빨간 박스를 더 그리고, 그 사실을 알리는 한 줄 추가(질문은 그대로)
VARIANTS['MIXM'] = '\n'.join(_MIX_LINES[:2] + ['Red boxes mark the detected people.'] + _MIX_LINES[2:])
# MIXC: yes/no 대신 인원수(0~3)로 답함. 1 이상이면 '사람 있음'
VARIANTS['MIXC'] = '\n'.join(_MIX_LINES[:2] + [
    'How many people are standing inside the green area?',
    'Return ONLY one number: 0, 1, 2 or 3.',
    '0: no person\'s feet are inside the green area.',
    'Judge position only. No explanation.'])
# DIMX: MIXX + 깊이로 통로 공간 밖을 어둡게 한 이미지(frames.json의 'dimmed'), 그 사실을 알리는 한 줄 추가
_MIXX_LINES = VARIANTS['MIXX'].split('\n')
VARIANTS['DIMX'] = '\n'.join(_MIXX_LINES[:3] + ['Areas outside the travel path are darkened.'] + _MIXX_LINES[3:])
# 2026-10-27 넓은 통로(W): 사용자 정답의 "통로 안"에 맞춰 초록 영역을 옆 ±2.0m, 앞 0.3~4.0m로 그린 이미지와 문구.
# 10-26 좁은 통로(±0.45m, 5m)는 가까이 옆에 선 사람을 통로 밖으로 판단하게 만들었다(MIXX 가까운 사람 놓침 39장).
_NARROW, _WIDE = 'about 0.9 m wide and up to about 5 m ahead', 'about 4 m wide and up to about 4 m ahead'
VARIANTS['MIXXW'] = VARIANTS['MIXX'].replace(_NARROW, _WIDE)
VARIANTS['DIMXW'] = VARIANTS['DIMX'].replace(_NARROW, _WIDE)
assert _WIDE in VARIANTS['MIXXW'] and _WIDE in VARIANTS['DIMXW']
# *S: 같은 안에서 "서 있는 사람/발"만 "서 있거나 걷거나 앉은 사람"으로 바꿈(사용자: 통로 끝 책상에 앉은 사람도 통로 안)
VARIANTS['MIXXWS'] = include_sitting(VARIANTS['MIXXW'])
VARIANTS['DIMXWS'] = include_sitting(VARIANTS['DIMXW'])
# 오답 분석(10-27): ① 카메라가 낮아(약 27cm) 2~3m 앞 사람의 발이 초록 영역 먼 끝선에 붙어 보여 밖으로 판단
# ② 0.3~0.7m 가까운 사람은 다리만 보여 사람으로 보지 않음. 각각 한 가지만 바꾼다.
_YES_IN = 'yes: at least one person is inside the green area.'
_YES_EDGE = 'yes: at least one person is inside the green area or stands at its far edge.'
_LEGS = 'A person very close to the camera may show only legs or feet.'
for _b in ('MIXXWS', 'DIMXWS'):
    assert _YES_IN in VARIANTS[_b]
    VARIANTS[_b + 'E'] = VARIANTS[_b].replace(_YES_IN, _YES_EDGE)
    _lines = VARIANTS[_b].split('\n')
    _q = next(i for i, l in enumerate(_lines) if l.startswith('Is any person'))
    VARIANTS[_b + 'L'] = '\n'.join(_lines[:_q] + [_LEGS] + _lines[_q:])
# MIXXWSL 오답(기준값 +0.8): 6~8m 뒤쪽 사람을 있음(8), 아주 가까운 다리를 없음(3). 각각 한 가지만 바꾼다.
_FAR_OLD = 'People in the background beyond the far end of the green area are outside the path.'
_FAR_NEW = ('People in the background beyond the far end of the green area are outside the path, '
            'even if they appear above the green area in the image.')
_LEGS_IN = 'A person very close to the camera may show only legs or feet; such a person is inside the green area.'
VARIANTS['MIXXWSLF'] = VARIANTS['MIXXWSL'].replace(_FAR_OLD, _FAR_NEW)
VARIANTS['MIXXWSLC'] = VARIANTS['MIXXWSL'].replace(_LEGS, _LEGS_IN)
assert VARIANTS['MIXXWSLF'] != VARIANTS['MIXXWSL'] and VARIANTS['MIXXWSLC'] != VARIANTS['MIXXWSL']
# 2026-10-27 사용자 선택 범위 B: 옆 ±0.75m(폭 1.5m) × 앞 0.3~4m. 문구의 폭과 그림(overlay_b/dimmed_b)만 바꾼다.
_B = 'about 1.5 m wide and up to about 4 m ahead'
VARIANTS['MIXXWSLB'] = VARIANTS['MIXXWSL'].replace(_WIDE, _B)
VARIANTS['DIMXWSLB'] = VARIANTS['DIMXWSL'].replace(_WIDE, _B)
assert _B in VARIANTS['MIXXWSLB'] and _B in VARIANTS['DIMXWSLB']
# 범위 B 정답(사용자 재확인, yes 52/141)에서는 앉음·다리 문장이 yes로 과하게 민다 → 서 있는 사람 문구(MIXXW)로 돌아가 B로 그림.
VARIANTS['MIXXB'] = VARIANTS['MIXXW'].replace(_WIDE, _B)
VARIANTS['DIMXB'] = VARIANTS['DIMXW'].replace(_WIDE, _B)
_lb = VARIANTS['MIXXB'].split('\n')
_qb = next(i for i, l in enumerate(_lb) if l.startswith('Is any person'))
VARIANTS['MIXXBL'] = '\n'.join(_lb[:_qb] + [_LEGS] + _lb[_qb:])
assert _B in VARIANTS['MIXXB'] and _B in VARIANTS['DIMXB'] and _LEGS in VARIANTS['MIXXBL']
# 10-27 수정: scene floor.plane은 장착 pitch/roll 보정 "수평 좌표"라 그동안 통로가 카메라 기울기만큼 어긋나게 그려졌다.
# 광학 좌표로 바꿔 다시 그린 이미지(overlay_bo/dimmed_bo, evaluation/floor_from_scene.py)로 같은 문구를 다시 잰다(*O).
VARIANTS['MIXXBO'] = VARIANTS['MIXXB']
VARIANTS['MIXXBLO'] = VARIANTS['MIXXBL']
VARIANTS['DIMXBO'] = VARIANTS['DIMXB']
GUIDES_BY_VARIANT = {'MIXC': ('regex', '(0|1|2|3)')}
DIMMED_VARIANTS = ('DIMX', 'DIMXW')  # 깊이·카메라 정보가 있는 프레임만 실행
OVERLAY_VARIANTS = ('IMG', 'MIX', 'IMGS', 'MIXS', 'MIXX', 'MIXC')  # 초록 통로를 그린 이미지를 쓰는 안
MARKED_VARIANTS = ('MIXM',)  # 초록 통로 + 사람 박스를 그린 이미지(frames.json의 'marked')를 쓰는 안
# 안마다 쓸 이미지(frames.json 키). 없으면 원본('file').
IMAGE_KEY = {**{v: 'overlay' for v in OVERLAY_VARIANTS}, 'MIXM': 'marked', 'DIMX': 'dimmed',
             'MIXXW': 'overlay_w', 'DIMXW': 'dimmed_w', 'MIXXWS': 'overlay_w', 'DIMXWS': 'dimmed_w',
             'MIXXWSE': 'overlay_w', 'MIXXWSL': 'overlay_w', 'DIMXWSE': 'dimmed_w', 'DIMXWSL': 'dimmed_w',
             'MIXXWSLF': 'overlay_w', 'MIXXWSLC': 'overlay_w', 'MIXXWSLB': 'overlay_b', 'DIMXWSLB': 'dimmed_b',
             'MIXXB': 'overlay_b', 'MIXXBL': 'overlay_b', 'DIMXB': 'dimmed_b',
             'MIXXBO': 'overlay_bo', 'MIXXBLO': 'overlay_bo', 'DIMXBO': 'dimmed_bo'}
GUIDE = ('regex', '(yes|no)')


def person_in_path(variant, answer):
    """각 안의 답을 '통로 안에 사람 있음(yes)/없음(no)'으로 맞춘다."""
    return {'yes': 'no', 'no': 'yes'}[answer] if variant == 'NEG' else answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--score-only', action='store_true')
    args = parser.parse_args()
    if args.score_only:
        rows = json.loads((args.out / 'rows.json').read_text())
    else:
        from experimental.server import LLM, SamplingParams
        frames = json.loads((args.frames / 'frames.json').read_text())
        uri = lambda name: 'data:image/png;base64,' + base64.b64encode((args.frames / name).read_bytes()).decode()
        model = LLM(model=str((ROOT / 'models/qwen3vl2b_int4_awq_128').resolve()), cache_dir=str((ROOT / 'models/edgellm').resolve()),
                    engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                    max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
        rows = []
        names = list(VARIANTS)
        try:
            ask(model, SamplingParams, uri(frames[0]['file']), P0, GUIDE, False)  # 첫 호출 준비
            for i, f in enumerate(frames):
                for name in names[i % 4:] + names[:i % 4]:
                    image = f['overlay'] if name in OVERLAY_VARIANTS else f['file']
                    r = ask(model, SamplingParams, uri(image), VARIANTS[name], GUIDE, False)
                    rows.append(dict(file=f['file'], people=len(f['people']), variant=name,
                                     person_in_path=person_in_path(name, r['answer']), **r))
        finally:
            model.close()
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'rows.json').write_text(json.dumps(rows, indent=1))
    summary = {}
    labels = json.loads(args.labels.read_text(encoding='utf-8'))['labels'] if args.labels else None
    for v, text in VARIANTS.items():
        rs = [r for r in rows if r['variant'] == v]
        s = dict(person_in_path=dict(collections.Counter(r['person_in_path'] for r in rs)),
                 ms_mean=st.mean(r['ms'] for r in rs), prompt_tokens_mean=st.mean(r['prompt_tokens'] for r in rs),
                 sha256=hashlib.sha256(text.encode()).hexdigest()[:12])
        if labels:
            rs = [r for r in rs if r['file'] in labels]
            ok = lambda r: r['person_in_path'] == labels[r['file']]
            s['score'] = dict(labeled=len(rs), correct=sum(map(ok, rs)),
                              old40=f"{sum(ok(r) for r in rs if r['file'][0] == 'o')}/{sum(r['file'][0] == 'o' for r in rs)}",
                              new33=f"{sum(ok(r) for r in rs if r['file'][0] == 'n')}/{sum(r['file'][0] == 'n' for r in rs)}",
                              confusion=dict(collections.Counter(f"{labels[r['file']]}->{r['person_in_path']}" for r in rs)))
        summary[v] = s
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
