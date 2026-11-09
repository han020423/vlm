"""생성 사진 10장에 amr 탐지(compare_people_equipment_amr.py와 같은 조합, conf 0.25)를 돌린다(WSL Ubuntu-24.04 python3).

실행: python3 evaluation/fallen_yolo.py --dir output/warehouse_camera_test_20261106 --out results/fallen_gen_20261106/yolo.json
"""
import argparse
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
AMR = ROOT.parent / 'amr_detection/ros_ws/src/amr_vision'
sys.path.insert(0, str(AMR))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    from ultralytics import YOLO
    from amr_vision.inference import PersonFusionDetector
    fine = YOLO(str(AMR / 'models/epoch22_int8_openvino_model'), task='detect')
    coco = YOLO(str(AMR / 'models/yolo11s_coco_int8_openvino_model'), task='detect')
    det = PersonFusionDetector(fine, coco)
    out = {}
    for path in sorted(a.dir.glob('*.png')):
        img = cv2.imread(str(path))
        small = cv2.resize(img, (640, round(img.shape[0] * 640 / img.shape[1])), interpolation=cv2.INTER_AREA)
        res = det.predict(small, conf=.25, imgsz=640, iou=.7, max_det=300, verbose=False)[0]
        names = [res.names[int(c)] for c in res.boxes.cls.tolist()]
        out[path.stem] = [dict(name=n, conf=round(c, 3), box=[round(v, 1) for v in b]) for n, c, b in zip(names, res.boxes.conf.tolist(), res.boxes.xyxy.tolist())]
        print(path.stem, [(d['name'], d['conf']) for d in out[path.stem]], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
