"""MobileCLIP2-S0 이미지 인코더 ONNX(2026-10-13 내보낸 파일)를 OpenVINO IR로 바꾸고 검증한다.

실행: WSL python3 (openvino 필요). 결과: models/embedding_poc/mobileclip2_s0/
검증: 내보낼 때 저장한 입력·출력과 IR 출력의 코사인 유사도·최대 오차.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import openvino as ov

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'models/mobileclip2_s0_onnx_20261013_v3'
OUT = ROOT / 'models/embedding_poc/mobileclip2_s0'


def main():
    export = json.loads((SOURCE / 'export.json').read_text())
    onnx = SOURCE / 'image_encoder.onnx'
    if hashlib.sha256(onnx.read_bytes()).hexdigest() != export['onnx_sha256']:
        raise SystemExit('ONNX 해시가 export.json과 다릅니다.')
    OUT.mkdir(parents=True, exist_ok=True)
    model = ov.convert_model(str(onnx))
    ov.save_model(model, str(OUT / 'image_encoder.xml'), compress_to_fp16=False)
    compiled = ov.Core().compile_model(str(OUT / 'image_encoder.xml'), 'CPU', {'INFERENCE_PRECISION_HINT': 'f32'})
    inputs = np.load(SOURCE / 'validation_inputs.npy')
    expected = np.load(SOURCE / 'validation_embeddings.npy')
    got = np.concatenate([compiled(x[None])[compiled.output(0)] for x in inputs])
    got_n = got / np.linalg.norm(got, axis=1, keepdims=True)
    exp_n = expected / np.linalg.norm(expected, axis=1, keepdims=True)
    cosine = np.sum(got_n * exp_n, axis=1)
    identity = export['encoder_identity']
    # 원 모델 전처리: 짧은 변 256 bilinear → 가운데 256 자르기, 0~1 스케일, 정규화 없음.
    spec = dict(schema_version=1, name='MobileCLIP2-S0',
                version=f"{identity['repository']}@{identity['revision'][:7]} fp32 onnx:{export['onnx_sha256'][:12]}",
                model_file='image_encoder.xml', input_size=256, resize='shortest_side_center_crop',
                interpolation='linear', color_order='RGB', scale=255.0, mean=[0, 0, 0], std=[1, 1, 1])
    (OUT / 'embedding.json').write_text(json.dumps(spec, indent=1) + '\n')
    report = dict(source=str(SOURCE.relative_to(ROOT)), openvino=ov.__version__, rows=len(inputs),
                  output_dim=int(got.shape[1]), cosine_min=float(cosine.min()),
                  max_abs_diff=float(np.abs(got - expected).max()),
                  passed=bool(cosine.min() > 0.9999), embedding_json=spec)
    (OUT / 'conversion.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('rows', 'output_dim', 'cosine_min', 'max_abs_diff', 'passed')}))


if __name__ == '__main__':
    main()
