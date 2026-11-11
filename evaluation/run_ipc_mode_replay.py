"""깊이 물체 IPC 일원화(11/11) Jetson ipc 모드를 11/10 노트북 기록으로 돌려 예전(A2)과 같은 장면으로 비교한다.

입력
- data/laptop_live_20261110/ipc/record: IPC가 보낸 512 영상·깊이·meta(camera_k, floor), objects.jsonl(그때 Jetson A2 결과)
- --amr-ipc 폴더: amr 새 처리 결과(amr 세션이 같은 기록으로 만듦). 프레임마다 {stamp}_labels.png(160×120 uint16, 값 v = detections[v-1]),
  {stamp}_detections.json({stamp_ns, detections:[{id, class_id, score, bbox_xyxy(640 원본), position(가까운 점), box3d}]}, 배열 순서 그대로).
- 등록 사진: data/laptop_live_20261110/gallery(그때 IPC registry_path와 같은 폴더)

단계
1) objects (Jetson 시스템 python3): 프레임마다 ipc_mode.judge + core.recognize(ipc), 같은 입력으로 A2(core.segment depth) + recognize.
   결과 objects_ipc.jsonl: 프레임별 두 방식 물체(512 좌표, 실행 노드가 내는 것과 같은 형식), 나누기·합치기, 처리 시간.
2) situation (.venv-edgellm): 4B 상황 판단을 ipc 물체로 묻고, 같은 장면의 예전 답(--prev, A2 기록 물체)과 비교.
실행:
  python3 evaluation/run_ipc_mode_replay.py objects --amr-ipc data/laptop_live_20261110/amr_ipc --out results/ipc_mode_20261111
  PYTHONPATH=.cache/video/python .venv-edgellm/bin/python evaluation/run_ipc_mode_replay.py situation --out results/ipc_mode_20261111 \\
      --prev results/situation_category_desc_20261111/rows.json
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / 'data/laptop_live_20261110'
SEND_W = 512


def box_xyxy(b):
    """[x1,y1,x2,y2] 또는 {'center':[x,y],'size':[w,h]} / [cx,cy,w,h](키 bbox_format='center')."""
    if isinstance(b, dict):
        (cx, cy), (w, h) = b['center'], b['size']
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
    return [float(v) for v in b]


def to_send(o, s):
    """처리(640) 물체 → 실행 노드 /vlm_live/objects와 같은 dict(512 중심·크기 bbox)."""
    x1, y1, x2, y2 = (v / s for v in o['box'])
    name = o.get('name')
    return dict(id=o['id'], class_id=f'registered:{name}' if name else 'obstacle', score=float(o['score']) if name else 1.0,
                bbox=[(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], position=o.get('position'))


def objects_step(a):
    import cv2
    import numpy as np
    import yaml
    from src.objects import core, ipc_mode
    from scripts.ipc_vlm import registry_package
    params = yaml.safe_load(open(ROOT / 'config/jetson_objects.yaml'))['jetson_objects']['ros__parameters']
    cfg = {k: type(v)(params[k]) if k in params else v for k, v in core.DEFAULTS.items()}
    cfg['ipc_split_min_frac'] = a.split_min_frac
    sam, dino = core.load_models(ROOT / 'models/jetson_sam_dino_20261102', 'trt')
    # registry_package는 <root>/objects/<이름>/ 구조를 읽는다. 기록의 gallery 폴더가 objects에 해당한다.
    root = a.out / 'gallery_root'
    root.mkdir(exist_ok=True)
    if not (root / 'objects').exists():
        (root / 'objects').symlink_to((DATA / 'gallery').resolve())
    photos, _ = core.photos_from_package(json.loads(json.dumps(registry_package(root))))
    gallery = core.Gallery(photos, sam, dino, cfg['padding'])
    record = DATA / 'ipc/record'
    out = (a.out / (a.name or 'objects_ipc.jsonl')).open('w', encoding='utf-8')
    n = 0
    for lab in sorted(a.amr_ipc.glob('*_labels.png')):
        stamp = int(lab.name.split('_')[0])
        meta_p = record / f'{stamp}_meta.json'
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text(encoding='utf-8'))
        if not meta.get('floor') or not meta.get('camera_k'):
            continue
        bgr = cv2.imread(str(record / f'{stamp}_image.png'), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(record / f'{stamp}_depth.png'), cv2.IMREAD_UNCHANGED)
        labels = cv2.imread(str(lab), cv2.IMREAD_UNCHANGED)
        dets = json.loads((a.amr_ipc / f'{stamp}_detections.json').read_text(encoding='utf-8'))['detections']
        pb, pd, k, s = core.to_processing(bgr, depth, meta['camera_k'])
        cands, yolo, people = [], [], []
        for i, d in enumerate(dets):
            b = box_xyxy(d['bbox_xyxy'])
            if d['class_id'] == 'obstacle' or d['class_id'].startswith('registered:'):
                cands.append(dict(id=d['id'], index=i, class_id=d['class_id'], box=b, position=d.get('position')))
            else:
                yolo.append(dict(id=d['id'], class_id=d['class_id'], score=d.get('score', 1.0),
                                 bbox=[(b[0] + b[2]) / 2 / s, (b[1] + b[3]) / 2 / s, (b[2] - b[0]) / s, (b[3] - b[1]) / s],
                                 position=d.get('position')))
                if d['class_id'] == 'person':
                    people.append(b)
        t0 = time.perf_counter()
        objs, hints, seg = ipc_mode.judge(pb, pd, k, meta['floor'], cands, labels, sam, cfg)
        reg = core.recognize(pb, objs, dino, gallery, cfg)
        t1 = time.perf_counter()
        # 예전(A2): 같은 입력, 사람 박스 안 깊이 지우기(person_remove box). 벽은 이 기록에 없어 빼지 않는다(양쪽 같음).
        d2 = pd.copy()
        for x1, y1, x2, y2 in people:
            d2[max(0, int(y1)):int(np.ceil(y2)), max(0, int(x1)):int(np.ceil(x2))] = 0
        a2, _ = core.segment(pb, d2, k, meta['floor'], [], people, [], sam, cfg)
        core.recognize(pb, a2, dino, gallery, cfg)
        t2 = time.perf_counter()
        out.write(json.dumps(dict(stamp=stamp, yolo=yolo, ipc=[to_send(o, s) for o in objs], a2=[to_send(o, s) for o in a2],
                                  hints=hints, ipc_ms=(t1 - t0) * 1e3, a2_ms=(t2 - t1) * 1e3, sam_ms=seg['sam_ms'],
                                  judge_ms=seg['judge_ms'], registry_ms=reg['registry_ms']), ensure_ascii=False) + '\n')
        n += 1
    out.close()
    print('frames', n)


def situation_step(a):
    import base64
    import cv2
    import numpy as np
    from src import situation as S
    from experimental.server import LLM, SamplingParams
    rows = {}
    for line in (a.out / 'objects_ipc.jsonl').open(encoding='utf-8'):
        r = json.loads(line)
        rows[r['stamp']] = r
    prev = {r['stamps'][-1]: r for r in json.loads(a.prev.read_text(encoding='utf-8'))}
    scene = json.loads(next((DATA / 'amr').glob('*_scene.json')).read_text())
    k, scale = scene['camera_k'], scene['image_width'] / SEND_W
    model = LLM(model=str(ROOT / 'models/qwen3vl4b_int4_awq_128_512'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    out = []
    try:
        for stamp, p in sorted(prev.items()):
            if stamp not in rows:
                continue
            objects = rows[stamp]['yolo'] + rows[stamp]['ipc']
            _, marked = S.pick(objects)
            prompt = S.build_prompt(1.0, marked, k, scale, 'amr')
            raws = [(DATA / f'ipc/record/{t}_image.png').read_bytes() for t in p['stamps']]
            if marked:
                last = cv2.imdecode(np.frombuffer(raws[-1], np.uint8), cv2.IMREAD_COLOR)
                raws[-1] = cv2.imencode('.png', S.draw_marks(last, marked))[1].tobytes()
            content = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(r).decode()}} for r in raws]
            content.append({'type': 'text', 'text': prompt})
            reply = model.chat([{'role': 'user', 'content': content}],
                               SamplingParams(max_tokens=170, temperature=0, top_k=-1, seed=1, reuse_context=False))
            answer, state = S.parse(reply.text)
            out.append(dict(stamps=p['stamps'], before=p['before'],
                            ipc=dict(prompt=prompt, marked=[dict(id=o['id'], class_id=o['class_id'], bbox=o['bbox']) for o in marked],
                                     answer=answer, status=(answer or {}).get('status') if state == 'ok' else None)))
    finally:
        (a.out / 'situation_ipc.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
        print('scenes', len(out), 'abnormal before', sum(r['before']['status'] == 'abnormal' for r in out),
              'ipc', sum(r['ipc']['status'] == 'abnormal' for r in out))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('step', choices=('objects', 'situation'))
    ap.add_argument('--amr-ipc', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--prev', type=Path)
    ap.add_argument('--split-min-frac', type=float, default=.25, help='나누기: 후보 칸 중 이 비율 이상인 FastSAM 조각만 나눌 근거로 씀')
    ap.add_argument('--name', help='objects 결과 파일 이름(기본 objects_ipc.jsonl)')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    objects_step(a) if a.step == 'objects' else situation_step(a)


if __name__ == '__main__':
    main()
