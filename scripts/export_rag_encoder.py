"""고정 MobileCLIP2 이미지 인코더를 ONNX로 내보내고 Jetson 비교용 기준 입력을 저장한다."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from PIL import Image
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.rag_encoder import MobileCLIPImageEncoder


class NormalizedVisual(torch.nn.Module):
    """검색 DB와 동일하게 L2 정규화한 벡터를 출력한다."""
    def __init__(self, visual):
        super().__init__()
        self.visual = visual

    def forward(self, image):
        return torch.nn.functional.normalize(self.visual(image).float(), dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError('Use a new encoder export directory')
    encoder = MobileCLIPImageEncoder(PROJECT / 'models/mobileclip2_s0')
    args.output_dir.mkdir(parents=True)
    model = NormalizedVisual(encoder.visual).eval()
    example = torch.zeros(1, 3, 256, 256, device='cuda')
    file = args.output_dir / 'image_encoder.onnx'
    # 재매개변수화된 추론 전용 가중치를 역전파 그래프로 추적하지 않게 한다.
    with torch.no_grad():
        torch.onnx.export(model, example, str(file), input_names=['image'], output_names=['embedding'],
                          opset_version=17, dynamo=False, do_constant_folding=True)
    onnx.checker.check_model(str(file))
    manifest_path = PROJECT / 'data/rag_reference_draft_20261013/manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    inputs, outputs, rows = [], [], []
    for entry in manifest['images']:
        path = manifest_path.parent / entry['crop_file']
        with Image.open(path) as image:
            tensor = encoder.preprocess(image.convert('RGB'))
        inputs.append(tensor.numpy())
        vector, _ = encoder.encode(path)
        outputs.append(vector)
        rows.append({'id': entry['id'], 'role': entry['role'], 'file': entry['crop_file']})
    np.save(args.output_dir / 'validation_inputs.npy', np.stack(inputs), allow_pickle=False)
    np.save(args.output_dir / 'validation_embeddings.npy', np.stack(outputs), allow_pickle=False)
    metadata = {'encoder_identity': encoder.identity, 'environment': encoder.environment,
                'onnx_sha256': hashlib.sha256(file.read_bytes()).hexdigest(), 'opset': 17,
                'shape': [1, 3, 256, 256], 'output_shape': [1, 512], 'validation_rows': rows,
                'preprocess': 'RGB, shortest side 256 bilinear PIL resize, center crop 256, CHW float32 / 255',
                'validation_inputs_sha256': hashlib.sha256((args.output_dir / 'validation_inputs.npy').read_bytes()).hexdigest(),
                'validation_embeddings_sha256': hashlib.sha256((args.output_dir / 'validation_embeddings.npy').read_bytes()).hexdigest()}
    (args.output_dir / 'export.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(args.output_dir), 'onnx_bytes': file.stat().st_size, 'validation_images': len(rows)}, indent=2))


if __name__ == '__main__':
    main()
