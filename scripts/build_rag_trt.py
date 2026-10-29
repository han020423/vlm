"""ONNX 이미지 인코더를 Jetson TensorRT로 빌드하고 PC 기준 벡터·전처리와 비교한다."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import tensorrt as trt

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.rag import ReferenceIndex
from src.rag_trt import TensorRTImageEncoder, preprocess_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx-dir', type=Path, default=PROJECT / 'models/mobileclip2_s0_onnx_20261013_v3')
    parser.add_argument('--index-dir', type=Path, default=PROJECT / 'data/rag_index_mobileclip2_s0_20261013')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError('Use a new TensorRT encoder output directory')
    export = json.loads((args.onnx_dir / 'export.json').read_text(encoding='utf-8'))
    data = (args.onnx_dir / 'image_encoder.onnx').read_bytes()
    if hashlib.sha256(data).hexdigest() != export['onnx_sha256']:
        raise ValueError('ONNX hash mismatch')
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser_onnx = trt.OnnxParser(network, logger)
    if not parser_onnx.parse(data):
        raise RuntimeError('\n'.join(str(parser_onnx.get_error(i)) for i in range(parser_onnx.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 * 1024 * 1024)
    config.set_flag(trt.BuilderFlag.FP16)
    config.clear_flag(trt.BuilderFlag.TF32)
    started = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError('TensorRT image encoder build failed')
    build_ms = (time.perf_counter() - started) * 1000
    args.output_dir.mkdir(parents=True)
    plan_file = args.output_dir / 'engine.plan'
    plan_file.write_bytes(bytes(plan))
    metadata = {'encoder_identity': export['encoder_identity'], 'onnx_sha256': export['onnx_sha256'],
                'engine_sha256': hashlib.sha256(plan_file.read_bytes()).hexdigest(),
                'tensorrt': trt.__version__, 'precision': 'FP16 permitted; external I/O FP32',
                'tf32': False, 'build_ms': build_ms, 'validated': False}
    (args.output_dir / 'engine.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    inputs = np.load(args.onnx_dir / 'validation_inputs.npy', allow_pickle=False)
    golden = np.load(args.onnx_dir / 'validation_embeddings.npy', allow_pickle=False)
    index = ReferenceIndex(args.index_dir, metadata['encoder_identity'])
    encoder = TensorRTImageEncoder(args.output_dir)
    vectors, rows = [], []
    try:
        for tensor, baseline, entry in zip(inputs, golden, export['validation_rows']):
            crop_path = PROJECT / 'data/rag_reference_draft_20261013' / entry['file']
            with Image.open(crop_path) as image:
                actual_input = preprocess_rgb(image)
            np.testing.assert_array_equal(actual_input[0], tensor)
            vector = encoder.encode_tensor(actual_input)
            cosine = float(np.dot(vector, baseline) / np.linalg.norm(baseline))
            error = float(np.max(np.abs(vector - baseline)))
            if cosine < 0.999 or error > 0.005:
                raise ValueError(f'TensorRT output differs from reference: {entry["id"]}')
            actual_matches = index.search(vector, 3)
            expected_matches = index.search(baseline, 3)
            rows.append({'id': entry['id'], 'cosine_to_fp32': cosine, 'max_absolute_error': error,
                         'preprocess_pixel_equal': True,
                         'top3_ids_equal': [m['reference_id'] for m in actual_matches] == [m['reference_id'] for m in expected_matches]})
            vectors.append(vector)
    finally:
        encoder.close()
    metadata.update(validated=True, validation_images=len(rows), min_cosine_to_fp32=min(r['cosine_to_fp32'] for r in rows),
                    max_absolute_error=max(r['max_absolute_error'] for r in rows),
                    top3_ids_equal_count=sum(r['top3_ids_equal'] for r in rows), validation=rows)
    (args.output_dir / 'engine.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    np.save(args.output_dir / 'validation_embeddings_trt.npy', np.stack(vectors), allow_pickle=False)
    print(json.dumps({k: metadata[k] for k in ['validated', 'validation_images', 'min_cosine_to_fp32', 'max_absolute_error', 'top3_ids_equal_count', 'build_ms']}, indent=2))


if __name__ == '__main__':
    main()
