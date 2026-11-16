"""노트북 amr 기록 전체(10/28~11/10, 14세션)를 지금 배포 파이프라인으로 다시 돌린다(2026-11-11, 깊이 물체 IPC 일원화 후).

amr 새 처리 결과(--amr-ipc/<세션>/{stamp}_labels.png·_detections.json, amr 세션이 기본 vision.yaml로 만듦)를 IPC 출력으로 보고,
IPC가 Jetson에 보내는 것처럼 영상·깊이를 512로 줄여(check_objects_core.transmit) Jetson 단계를 차례로 실행한다.

단계(같은 --out에 이어서 쓴다)
1) objects (Jetson 시스템 python3): ipc 모드 판단(src/objects/ipc_mode) + 등록 이름(core.recognize, 갤러리 = --gallery, 노트북 IPC 기본 registry_path 폴더 복사본).
   비교용으로 예전 배포 A2(core.segment depth, 사람 박스 깊이 지우기, amr 기록 벽 + 벽 여유)도 같은 입력으로 돌린다.
   → objects.jsonl (세션·stamp별 yolo / ipc / a2 물체(512, 실행 노드 /vlm_live/objects와 같은 형식), hints, 처리 시간)
2) vlm2b (.venv-edgellm): 지금 배포 2B(vlm_path: 4m 안 이름 없는 물체 최대 3개 분류, 경로 질문 없음)를 ipc 물체로 묻는다.
   → vlm2b_path_off.jsonl(11/12 경로 질문 끔 비교 때 이름 그대로. 경로 질문 켠 vlm2b.jsonl은 11/16 코드를 지워 다시 못 만든다)
3) situation (.venv-edgellm): 지금 배포 4B(amr 기준, 2B 분류 후보 힌트)를 1초 간격 사진 3장으로, 실행 노드처럼 3초마다 묻는다. → situation.jsonl
실행:
  python3 evaluation/run_full_pipeline_replay.py objects --records data/laptop_all_20261111/amr --amr-ipc data/laptop_all_20261111/amr_ipc --out results/full_replay_20261111
  PYTHONPATH=.cache/video/python .venv-edgellm/bin/python evaluation/run_full_pipeline_replay.py vlm2b --records ... --out ...
  PYTHONPATH=.cache/video/python .venv-edgellm/bin/python evaluation/run_full_pipeline_replay.py situation --records ... --out ...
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
sys.path.insert(0, str(ROOT / 'evaluation'))
SEND_W = 512
SESSIONS = set()


def frames(records, amr_ipc):
    """(세션, stamp, scene 경로) — amr 새 처리 결과가 있는 프레임만, 세션·시각 순."""
    for session in sorted(p for p in records.iterdir() if p.is_dir() and (not SESSIONS or p.name in SESSIONS)):
        for scene in sorted(session.glob('*_scene.json')):
            stamp = int(scene.name.split('_')[0])
            if (amr_ipc / session.name / f'{stamp}_labels.png').exists():
                yield session.name, stamp, scene


def to_send(o, s):
    x1, y1, x2, y2 = (v / s for v in o['box'])
    name = o.get('name')
    return dict(id=o['id'], class_id=f'registered:{name}' if name else 'obstacle', score=round(float(o['score']), 3) if name else 1.0,
                bbox=[round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                position=[round(float(v), 3) for v in o['position']] if o.get('position') else None)


def floor_msg(scene, plane):
    """jetson 노드가 받는 floor_plane과 같은 형식(광학 좌표, 원본 K)."""
    return dict(plane, camera_k=list(scene['camera_k']), image_width=scene.get('image_width', 640), image_height=scene.get('image_height', 480))


def objects_step(a):
    import cv2
    import numpy as np
    import yaml
    from src.objects import core, ipc_mode
    from scripts.ipc_vlm import registry_package
    from floor_from_scene import optical_plane
    from check_objects_core import transmit
    from check_walls_effect import scene_walls
    params = yaml.safe_load(open(ROOT / 'config/jetson_objects.yaml'))['jetson_objects']['ros__parameters']
    cfg = {k: type(v)(params[k]) if k in params else v for k, v in core.DEFAULTS.items()}
    cfg['ipc_split_min_frac'] = float(params.get('ipc_split_min_frac', .25))
    pad, base, per = float(params.get('wall_pad_m', 0)), float(params.get('wall_thick_base_m', 0)), float(params.get('wall_thick_per_m', 0))
    sam, dino = core.load_models(ROOT / 'models/jetson_sam_dino_20261102', 'trt')
    photos, gallery_objects = core.photos_from_package(json.loads(json.dumps(registry_package(a.gallery))))
    gallery = core.Gallery(photos, sam, dino, cfg['padding'])
    print('gallery', [o['name'] for o in gallery_objects], len(photos), flush=True)
    out = (a.out / 'objects.jsonl').open('w', encoding='utf-8')
    n = skipped = 0
    for session, stamp, scene_p in frames(a.records, a.amr_ipc):
        scene = json.loads(scene_p.read_text())
        if scene.get('floor') is None:
            skipped += 1
            continue
        base_p = str(scene_p).replace('_scene.json', '')
        bgr, depth = cv2.imread(base_p + '_rgb.png'), cv2.imread(base_p + '_depth.png', cv2.IMREAD_UNCHANGED)
        if bgr is None or depth is None or bgr.shape[:2] != (480, 640):
            skipped += 1
            continue
        small, d, k, _ = transmit(scene, bgr, depth)
        pb, pd, pk, s = core.to_processing(small, d, k)
        plane = optical_plane(scene)
        labels = cv2.imread(str(a.amr_ipc / session / f'{stamp}_labels.png'), cv2.IMREAD_UNCHANGED)
        dets = json.loads((a.amr_ipc / session / f'{stamp}_detections.json').read_text(encoding='utf-8'))['detections']
        cands, yolo, people = [], [], []
        for i, x in enumerate(dets):
            b = [float(v) for v in x['bbox_xyxy']]           # 원본 640 = 처리 좌표
            if x['class_id'] == 'obstacle' or x['class_id'].startswith('registered:'):
                cands.append(dict(id=x['id'], index=i, class_id=x['class_id'], box=b, position=x.get('position')))
            else:
                yolo.append(dict(id=x['id'], class_id=x['class_id'], score=round(float(x.get('score', 1.0)), 3),
                                 bbox=[round((b[0] + b[2]) / 2 / s, 1), round((b[1] + b[3]) / 2 / s, 1), round((b[2] - b[0]) / s, 1), round((b[3] - b[1]) / s, 1)],
                                 position=x.get('position')))
                if x['class_id'] == 'person':
                    people.append(b)
        t0 = time.perf_counter()
        objs, hints, seg = ipc_mode.judge(pb, pd, pk, plane, cands, labels, sam, cfg)
        reg = core.recognize(pb, objs, dino, gallery, cfg)
        t1 = time.perf_counter()
        d2 = pd.copy()
        for x1, y1, x2, y2 in people:
            d2[max(0, int(y1)):int(math.ceil(y2)), max(0, int(x1)):int(math.ceil(x2))] = 0
        walls = [(c, R, [sz[0] + 2 * pad, sz[1] + 2 * pad, max(sz[2], base + per * float(np.linalg.norm(c)))]) for c, R, sz in scene_walls(scene)]
        a2, _ = core.segment(pb, d2, pk, plane, [], people, walls, sam, cfg)
        core.recognize(pb, a2, dino, gallery, cfg)
        t2 = time.perf_counter()
        out.write(json.dumps(dict(session=session, stamp=stamp, yolo=yolo, ipc=[to_send(o, s) for o in objs], a2=[to_send(o, s) for o in a2],
                                  hints=hints, ipc_ms=round((t1 - t0) * 1e3, 1), a2_ms=round((t2 - t1) * 1e3, 1),
                                  judge_ms=round(seg['judge_ms'], 1), registry_ms=round(reg['registry_ms'], 1),
                                  floor_source=scene['floor'].get('source')), ensure_ascii=False) + '\n')
        n += 1
        if n % 100 == 0:
            print('objects', n, flush=True)
    out.close()
    print('frames', n, 'skipped', skipped, flush=True)


def load_rows(a):
    return [json.loads(l) for l in (a.out / 'objects.jsonl').open(encoding='utf-8')]


def send_image(a, row):
    """IPC가 보내는 512 PNG(바이트)와 BGR."""
    import cv2
    bgr = cv2.imread(str(a.records / row['session'] / f"{row['stamp']}_rgb.png"))
    small = cv2.resize(bgr, (512, 384), interpolation=cv2.INTER_AREA)
    return small, cv2.imencode('.png', small)[1].tobytes()


def vlm2b_step(a):
    from experimental.server import LLM, SamplingParams
    from src import vlm_amr_queries as V
    from floor_from_scene import optical_plane
    cfg = json.loads((ROOT / 'config/ipc_vlm.json').read_text())['jetson']
    model = LLM(model=str(ROOT / cfg['checkpoint']), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    name = 'vlm2b_path_off.jsonl'
    if a.category_once == 'on':
        name = name.replace('.jsonl', '_once.jsonl' if a.category_asks == 1 else f'_once_a{a.category_asks}g{a.category_agree or a.category_asks}.jsonl')
    if a.name_max_m is not None:
        V.NAME_MAX_M = a.name_max_m  # 2B 분류를 묻는 최대 거리(지금 4.0 m) 비교용
        name = name.replace('.jsonl', f'_max{a.name_max_m:g}m.jsonl')
    out = (a.out / name).open('w', encoding='utf-8')
    memory, session = None, None
    try:
        for i, row in enumerate(load_rows(a)):
            if a.category_once == 'on' and row['session'] != session:
                memory, session = V.CategoryMemory(a.category_asks, agree=a.category_agree), row['session']  # 세션마다 추적 번호가 새로 시작한다
            scene = json.loads((a.records / row['session'] / f"{row['stamp']}_scene.json").read_text())
            frame, png = send_image(a, row)
            uri = 'data:image/png;base64,' + base64.b64encode(png).decode()
            tick = time.perf_counter()
            entry, calls = V.infer_path(model, SamplingParams, uri, frame, row['yolo'] + row['ipc'], 'ok', floor_msg(scene, optical_plane(scene)),
                                        memory=memory, stamp_ns=row['stamp'])
            out.write(json.dumps(dict(session=row['session'], stamp=row['stamp'], path=entry['path'], named=entry['named'],
                                      calls=len(calls), ms=round((time.perf_counter() - tick) * 1e3, 1)), ensure_ascii=False) + '\n')
            if (i + 1) % 100 == 0:
                print('vlm2b', i + 1, flush=True)
    finally:
        out.close()


def situation_step(a):
    import cv2
    import numpy as np
    from experimental.server import LLM, SamplingParams
    from src import situation as S
    rows = load_rows(a)
    named = {(r['session'], r['stamp']): r['named'] for r in (json.loads(l) for l in (a.out / 'vlm2b.jsonl').open(encoding='utf-8'))}
    cfg = json.loads((ROOT / 'config/ipc_vlm.json').read_text())['jetson']
    model = LLM(model=str(ROOT / cfg.get('situation_checkpoint', 'models/qwen3vl4b_int4_awq_128_512')), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    out = (a.out / 'situation.jsonl').open('w', encoding='utf-8')
    asked = 0
    last_at = {}  # 세션별 마지막으로 물은 끝 장 시각. 실행 노드처럼 situation_interval_s(기본 3초)마다 한 번만 묻는다.
    interval_ns = float(cfg.get('situation_interval_s', 3.0)) * 1e9
    try:
        for i in range(2, len(rows)):
            three = rows[i - 2:i + 1]
            if len({r['session'] for r in three}) != 1 or not all(.8e9 <= y['stamp'] - x['stamp'] <= 1.6e9 for x, y in zip(three, three[1:])):
                continue
            if three[-1]['stamp'] - last_at.get(three[-1]['session'], -1e30) < interval_ns - .5e9:
                continue
            last_at[three[-1]['session']] = three[-1]['stamp']
            row = rows[i]
            scene = json.loads((a.records / row['session'] / f"{row['stamp']}_scene.json").read_text())
            results = [(r['stamp'], named.get((r['session'], r['stamp'])) or []) for r in three]
            objects = S.attach_categories(row['yolo'] + row['ipc'], results, row['stamp'])
            _, marked = S.pick(objects)
            prompt = S.build_prompt(round((three[-1]['stamp'] - three[0]['stamp']) / 2e9, 1), marked, scene['camera_k'], 640 / SEND_W,
                                    cfg.get('situation_status', 'amr'), bool(cfg.get('situation_category_hint')))
            raws = [send_image(a, r)[1] for r in three]
            if marked:
                last = cv2.imdecode(np.frombuffer(raws[-1], np.uint8), cv2.IMREAD_COLOR)
                raws[-1] = cv2.imencode('.png', S.draw_marks(last, marked))[1].tobytes()
            content = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(r).decode()}} for r in raws]
            content.append({'type': 'text', 'text': prompt})
            tick = time.perf_counter()
            reply = model.chat([{'role': 'user', 'content': content}],
                               SamplingParams(max_tokens=170, temperature=0, top_k=-1, seed=1, reuse_context=False))
            answer, state = S.parse(reply.text)
            out.write(json.dumps(dict(session=row['session'], stamps=[r['stamp'] for r in three], prompt=prompt,
                                      marked=[dict(id=o['id'], class_id=o['class_id'], category=o.get('category'), bbox=o['bbox'],
                                                   z=(o.get('position') or [None] * 3)[2]) for o in marked],
                                      answer=answer, status=(answer or {}).get('status') if state == 'ok' else None, parse=state,
                                      ms=round((time.perf_counter() - tick) * 1e3, 1)), ensure_ascii=False) + '\n')
            asked += 1
            if asked % 100 == 0:
                print('situation', asked, flush=True)
    finally:
        out.close()
        print('scenes', asked, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('step', choices=('objects', 'vlm2b', 'situation'))
    ap.add_argument('--records', type=Path, required=True)
    ap.add_argument('--amr-ipc', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--gallery', type=Path, help='등록 갤러리 루트(<루트>/objects/<이름>). 노트북 IPC 기본 registry_path 폴더 복사본')
    ap.add_argument('--sessions', help='쉼표로 고른 세션 이름(비우면 전부)')
    ap.add_argument('--category-once', choices=('on', 'off'), default='off',
                    help='vlm2b: 이름 없는 물체 분류를 추적 번호마다 한 번만 묻기(파일 이름 끝 _once, 11/13 비교)')
    ap.add_argument('--category-asks', type=int, default=1, help='category_once: 최대로 묻는 횟수(파일 이름 끝 _once_a<N>g<M>)')
    ap.add_argument('--category-agree', type=int, help='category_once: 같은 답이 이만큼이면 일찍 정함(기본 category_asks)')
    ap.add_argument('--name-max-m', type=float, help='vlm2b: 2B 분류를 묻는 최대 거리(m, 기본 src NAME_MAX_M 4.0). 파일 이름 끝 _max<값>m(11/16 비교)')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    SESSIONS.update(x for x in (a.sessions or '').split(',') if x)
    dict(objects=objects_step, vlm2b=vlm2b_step, situation=situation_step)[a.step](a)


if __name__ == '__main__':
    main()
