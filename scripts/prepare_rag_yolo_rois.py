"""기존 카메라 YOLO 모델로 검색 ROI를 만들며 정답 종류·박스는 선택에 사용하지 않는다."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
os.environ['YOLO_CONFIG_DIR'] = str(PROJECT / '.cache/yolo_rag')
os.environ['YOLO_AUTOINSTALL'] = 'false'
Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True, exist_ok=True)

from PIL import Image
import torch
from ultralytics import YOLO
import ultralytics
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=PROJECT / 'data/evaluation50/manifest.json')
    parser.add_argument('--weight', type=Path, default=PROJECT.parent / 'amr_detection/runs/coco_synthetic_mixed_v1/yolo11s_coco_real_synthetic30/weights/epoch22.pt')
    parser.add_argument('--data', type=Path, default=PROJECT.parent / 'amr_detection/data/processed/final_five_coco_synthetic_mixed_v1/data.yaml')
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError('Use a new ROI artifact directory')
    model = YOLO(str(args.weight))
    names = yaml.safe_load(args.data.read_text(encoding='utf-8'))['names']
    expected = names if isinstance(names, dict) else dict(enumerate(names))
    if model.names != expected or set(model.names.values()) != {'AMR', 'cart', 'forklift', 'palletjack', 'person'}:
        raise ValueError('Detector taxonomy differs from the documented five-class camera model')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    entries = manifest['images']
    args.output_dir.mkdir(parents=True)
    (args.output_dir / 'crops').mkdir()
    # 모델 초기 준비는 별도로 수행한다. 정답 메모를 모델 입력에 전달하지 않는다.
    first_path = args.manifest.parent / entries[0]['file']
    for _ in range(3):
        model.predict(str(first_path), imgsz=640, conf=0.25, iou=0.7, device=0, verbose=False)
    rows = []
    for entry in entries:
        path = args.manifest.parent / entry['file']
        torch.cuda.synchronize()
        started = time.perf_counter()
        prediction = model.predict(str(path), imgsz=640, conf=0.25, iou=0.7, device=0, verbose=False)[0]
        torch.cuda.synchronize()
        detection_end = time.perf_counter()
        boxes = [{'bbox_xyxy': [float(v) for v in box.xyxy[0].cpu().tolist()],
                  'confidence': float(box.conf[0].cpu()), 'class_name': model.names[int(box.cls[0].cpu())]} for box in prediction.boxes]
        # 신뢰도 우선의 단일 ROI는 지연을 제한하기 위한 개발용 정책이다.
        # 종류로 참고 DB를 제한하지 않으며, 검출 없음은 전체 장면 검색으로 처리한다.
        selected = sorted(boxes, key=lambda b: (-b['confidence'], *b['bbox_xyxy']))[0] if boxes else None
        with Image.open(path) as image:
            image = image.convert('RGB')
            if selected:
                x1, y1, x2, y2 = selected['bbox_xyxy']
                padx, pady = (x2 - x1) * 0.08, (y2 - y1) * 0.08
                rect = [max(0, math.floor(x1 - padx)), max(0, math.floor(y1 - pady)),
                        min(image.width, math.ceil(x2 + padx)), min(image.height, math.ceil(y2 + pady))]
                crop = image.crop(rect)
                method = 'yolo_highest_confidence_roi_with_8pct_padding'
            else:
                rect = [0, 0, image.width, image.height]
                crop = image
                method = 'whole_scene_fallback_no_detections'
            number = entry.get('number', entry.get('id'))
            crop_file = f'crops/{number}.png'
            crop.save(args.output_dir / crop_file)
        rows.append({'number': number, 'source_file': entry['file'],
                     'image_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                     'crop_file': crop_file, 'crop_sha256': hashlib.sha256((args.output_dir / crop_file).read_bytes()).hexdigest(),
                     'crop_bbox_xyxy': rect, 'roi_method': method, 'selected_detection': selected,
                     'detections': boxes, 'detector_read_preprocess_infer_ms_pc': (detection_end - started) * 1000,
                     'roi_prepare_save_ms_pc': (time.perf_counter() - detection_end) * 1000})
    metadata = {'detector_weight': str(args.weight), 'detector_weight_sha256': hashlib.sha256(args.weight.read_bytes()).hexdigest(),
                'taxonomy': model.names, 'ultralytics': ultralytics.__version__, 'torch': torch.__version__,
                'gpu': torch.cuda.get_device_name(0), 'imgsz': 640, 'confidence': 0.25, 'nms_iou': 0.7,
                'selection_policy': 'highest detector confidence; 8% context padding; no detections -> full scene',
                'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                'detector_timing_scope': 'PC GPU only; offline ROI preprocessing, not Jetson live detection',
                'images': rows}
    (args.output_dir / 'rois.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'images': len(rows), 'detected': sum(r['selected_detection'] is not None for r in rows), 'output': str(args.output_dir)}))


if __name__ == '__main__':
    main()
