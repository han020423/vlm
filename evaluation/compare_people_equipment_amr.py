"""110장에서 사람·장비 판단을 VLM(path512_v2) 대신 amr 탐지로 바꿔도 되는지 비교한다(WSL Ubuntu-24.04 python3).

amr 탐지: amr_vision.inference.PersonFusionDetector와 같은 조합(epoch22 INT8 + yolo11s COCO, 사람 WBF), conf 0.25, 640 입력.
사진은 카메라 프레임처럼 폭 640으로 줄여 넣는다(AREA). 깊이·등록 비교는 110장에 없으므로 쓰지 않는다.
사람: person이 하나라도 있으면 present. 장비: AMR/cart/forklift/palletjack가 하나라도 있으면 present.
VLM: results/pathonly_20261016/final/<set>/selected/pass1/predictions.json. 정답의 unknown은 뺀다.
실행: python3 evaluation/compare_people_equipment_amr.py --out results/people_equipment_compare_20261105
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
AMR = ROOT.parent / 'amr_detection/ros_ws/src/amr_vision'
sys.path.insert(0, str(AMR))
SETS = {'old50': ROOT / 'data/evaluation50_states_confirmed_20261014/annotations_user_review_20261016.json',
        'dev60': ROOT / 'data/video_binary_holdout_20261015/annotations_user_review_20261016.json'}
EQUIP = ('AMR', 'cart', 'forklift', 'palletjack')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    from ultralytics import YOLO
    from amr_vision.inference import PersonFusionDetector
    fine = YOLO(str(AMR / 'models/epoch22_int8_openvino_model'), task='detect')
    coco = YOLO(str(AMR / 'models/yolo11s_coco_int8_openvino_model'), task='detect')
    det = PersonFusionDetector(fine, coco)
    opts = dict(imgsz=640, iou=.7, max_det=300, verbose=False)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, ann_path in SETS.items():
        ann = json.loads(ann_path.read_text(encoding='utf-8'))
        vlm = {p['image_number']: p for p in json.loads((ROOT / f'results/pathonly_20261016/final/{name}/selected/pass1/predictions.json').read_text(encoding='utf-8'))['predictions']}
        for im in ann['images']:
            img = cv2.imread(str(ann_path.parent / im['file']))
            if img is None:
                raise FileNotFoundError(im['file'])
            r = 640 / img.shape[1]
            small = cv2.resize(img, (640, round(img.shape[0] * r)), interpolation=cv2.INTER_AREA)
            res = det.predict(small, conf=.25, **opts)[0]
            names = [res.names[int(c)] for c in res.boxes.cls.tolist()]
            conf = res.boxes.conf.tolist()
            rows.append(dict(set=name, number=im['number'], file=im['file'], truth=im['expected_states'],
                             vlm=vlm[im['number']]['states'], people_max=max([c for n, c in zip(names, conf) if n == 'person'], default=0),
                             equip_max=max([c for n, c in zip(names, conf) if n in EQUIP], default=0), names=names, conf=[round(c, 3) for c in conf],
                             boxes=[[round(v, 1) for v in b] for b in res.boxes.xyxy.tolist()]))
            print(name, im['number'], names, flush=True)
    (a.out / 'rows_110.json').write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding='utf-8')
    out = {}
    for f, key, label in (('people', 'people_max', '사람'), ('equipment', 'equip_max', '장비')):
        c = Counter()
        for r in rows:
            t = r['truth'][f]
            if t == 'unknown':
                c['제외'] += 1
                continue
            gt = t == 'present'
            v = r['vlm'][f] == 'present'
            d = r[key] >= .25
            c['n'] += 1; c['정답 있음'] += gt
            c['VLM 맞음'] += v == gt; c['amr 맞음'] += d == gt
            c['둘 다 맞음'] += v == gt and d == gt; c['VLM만 맞음'] += v == gt and d != gt
            c['amr만 맞음'] += v != gt and d == gt; c['둘 다 틀림'] += v != gt and d != gt
            c['VLM 놓침'] += gt and not v; c['amr 놓침'] += gt and not d
            c['VLM 오탐'] += v and not gt; c['amr 오탐'] += d and not gt
            c['합침(둘 중 하나) 맞음'] += (v or d) == gt
        out[f] = dict(c)
        print(label, dict(c))
    (a.out / 'score_110.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
