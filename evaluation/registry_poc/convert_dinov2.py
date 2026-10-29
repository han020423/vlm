"""DINOv2-S/14(facebook/dinov2-small, 고정 revision)를 OpenVINO IR로 바꾸고 검증한다.

실행: transformers·openvino·torch가 있는 Python (오프라인). 예:
  C:\\Users\\RND-001\\prj\\amr_detection\\.venv\\Scripts\\python.exe evaluation/registry_poc/convert_dinov2.py
결과: models/embedding_poc/dinov2_small/
출력은 CLS 토큰(마지막 LayerNorm 뒤, transformers pooler_output)이다.
"""
import hashlib
import json
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import numpy as np
import openvino as ov
import torch
import transformers
from transformers import Dinov2Model

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'models/dinov2_small'
OUT = ROOT / 'models/embedding_poc/dinov2_small'
SIZE = 224


class ClsEncoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model(pixel_values=pixel_values).pooler_output


def main():
    lock = json.loads((SOURCE / 'model_lock.json').read_text())
    for name, info in lock['files'].items():
        if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != info['sha256']:
            raise SystemExit(f'가중치 해시가 model_lock.json과 다릅니다: {name}')
    torch.manual_seed(0)
    encoder = ClsEncoder(Dinov2Model.from_pretrained(str(SOURCE), local_files_only=True)).eval()
    example = torch.zeros(1, 3, SIZE, SIZE)
    with torch.no_grad():
        model = ov.convert_model(encoder, example_input=example)
    model.reshape([1, 3, SIZE, SIZE])
    OUT.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, str(OUT / 'image_encoder.xml'), compress_to_fp16=False)
    # 검증: 고정 난수 입력 16개(정규화 범위)에 대해 PyTorch와 IR 출력 비교
    rng = np.random.default_rng(123)
    probes = rng.normal(0, 1, size=(16, 1, 3, SIZE, SIZE)).astype(np.float32)
    compiled = ov.Core().compile_model(str(OUT / 'image_encoder.xml'), 'CPU', {'INFERENCE_PRECISION_HINT': 'f32'})
    cos, diff = [], []
    with torch.no_grad():
        for x in probes:
            a = encoder(torch.from_numpy(x)).numpy()[0]
            b = compiled(x)[compiled.output(0)][0]
            cos.append(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
            diff.append(float(np.abs(a - b).max()))
    # 원 모델 전처리: bicubic, ImageNet 평균·표준편차. 실시간 crop이 작아 짧은 변을 바로 224로 맞춘다.
    spec = dict(schema_version=1, name='DINOv2-S14',
                version=f"{lock['repository']}@{lock['revision'][:7]} fp32 cls",
                model_file='image_encoder.xml', input_size=SIZE, resize='shortest_side_center_crop',
                interpolation='cubic', color_order='RGB', scale=255.0,
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    (OUT / 'embedding.json').write_text(json.dumps(spec, indent=1) + '\n')
    report = dict(source=str(SOURCE.relative_to(ROOT)), revision=lock['revision'], output='pooler_output (CLS)',
                  openvino=ov.__version__, torch=torch.__version__, transformers=transformers.__version__,
                  probes=len(probes), output_dim=int(model.output(0).get_partial_shape()[1].get_length()),
                  cosine_min=min(cos), max_abs_diff=max(diff), passed=min(cos) > 0.9999, embedding_json=spec)
    (OUT / 'conversion.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('probes', 'output_dim', 'cosine_min', 'max_abs_diff', 'passed')}))


if __name__ == '__main__':
    main()
