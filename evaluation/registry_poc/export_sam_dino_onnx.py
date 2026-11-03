"""Jetson TensorRT 시험용 FastSAM-s·DINOv2-S ONNX 내보내기 (PC WSL, 오프라인, 기존 환경 재사용·새 설치 없음).

FastSAM-s: 1x3x640x640 -> output0 (1,37,8400: 상자4+점수1+마스크계수32), output1 (1,32,160,160 마스크 원형).
DINOv2-S: Nx3x224x224 (N 가변) -> cls (N,384), patch (N,256,384). 둘 다 마지막 LayerNorm 뒤 값.
실행(WSL Ubuntu-24.04, 저장소 루트):
  DINOv2:  PYTHONPATH=.venv-awq-host/lib/python3.10/site-packages ~/amr-hailo/.venv/bin/python evaluation/registry_poc/export_sam_dino_onnx.py dino
  FastSAM: ~/amr-hailo/.venv/bin/python evaluation/registry_poc/export_sam_dino_onnx.py fastsam
"""
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'models/jetson_sam_dino_20261102'
FASTSAM = ROOT.parent / 'amr_detection/experiments/fastsam/models/FastSAM-s.pt'


class Dino(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        hidden = self.model(pixel_values=pixel_values).last_hidden_state
        return hidden[:, 0], hidden[:, 1:]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_dino(record):
    from transformers import Dinov2Model
    dino = Dino(Dinov2Model.from_pretrained(ROOT / 'models/dinov2_small').eval())
    x = torch.rand(2, 3, 224, 224)
    with torch.no_grad():
        cls, patch = dino(x)
        ref = dino.model(pixel_values=x).pooler_output
    if not torch.allclose(cls, ref, atol=1e-5):
        raise SystemExit('CLS가 pooler_output(기존 OpenVINO 변환 출력)과 다릅니다.')
    torch.onnx.export(dino, x, str(OUT / 'dinov2_s.onnx'), input_names=['image'], output_names=['cls', 'patch'],
                      dynamic_axes={'image': {0: 'n'}, 'cls': {0: 'n'}, 'patch': {0: 'n'}},
                      opset_version=17, dynamo=False, do_constant_folding=True)
    torch.save({'x': x, 'cls': cls, 'patch': patch}, OUT / 'dinov2_s_check.pt')
    record['dinov2_s'] = dict(source='models/dinov2_small', onnx_sha256=sha(OUT / 'dinov2_s.onnx'))


def export_fastsam(record):
    from ultralytics import FastSAM
    model = FastSAM(str(FASTSAM)).model.float().eval().fuse()
    # ultralytics onnx 내보내기와 같은 출력(후처리 전 원시 텐서 두 개)
    for m in model.modules():
        if m.__class__.__name__ in ('Detect', 'Segment'):
            m.export, m.format, m.dynamic = True, 'onnx', False
    y = torch.rand(1, 3, 640, 640)
    with torch.no_grad():
        out = model(y)
    print('fastsam outputs', [tuple(o.shape) for o in out])
    torch.onnx.export(model, y, str(OUT / 'fastsam_s.onnx'), input_names=['image'], output_names=['output0', 'output1'],
                      opset_version=17, dynamo=False, do_constant_folding=True)
    torch.save({'x': y, 'output0': out[0], 'output1': out[1]}, OUT / 'fastsam_s_check.pt')
    record['fastsam_s'] = dict(source='amr_detection/experiments/fastsam/models/FastSAM-s.pt', weights_sha256=sha(FASTSAM),
                               onnx_sha256=sha(OUT / 'fastsam_s.onnx'))


def main():
    part = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'export.json'
    record = json.loads(path.read_text()) if path.exists() else {}
    export_dino(record) if part == 'dino' else export_fastsam(record)
    record[f'torch_{part}'] = torch.__version__
    path.write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))


if __name__ == '__main__':
    main()
