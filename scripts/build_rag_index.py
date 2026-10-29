"""사용자 확인을 마친 참고 사진 25장으로 이미지·설명 스토리지와 벡터 DB를 만든다."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.rag_encoder import MobileCLIPImageEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=PROJECT / 'data/rag_reference_draft_20261013/manifest.json')
    parser.add_argument('--model-dir', type=Path, default=PROJECT / 'models/mobileclip2_s0')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError('Use a new index directory to preserve existing experiment artifacts')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    if not manifest['approved'] or manifest.get('pending_review_ids'):
        raise ValueError('The image set must be approved before indexing')
    refs = [e for e in manifest['images'] if e['role'] == 'reference']
    if Counter(e['class_name'] for e in refs) != {c: 5 for c in manifest['reference_object_classes']}:
        raise ValueError('Expected exactly 5 approved references for each of 5 classes')
    queries = [e for e in manifest['images'] if e['role'] != 'reference']
    for key in ('image_sha256', 'group_key'):
        if {e[key] for e in refs} & {e[key] for e in queries}:
            raise ValueError('Reference/test image or group overlap')
    encoder = MobileCLIPImageEncoder(args.model_dir, args.device)
    records, vectors, timings = [], [], []
    args.output_dir.mkdir(parents=True)
    (args.output_dir / 'images').mkdir()
    (args.output_dir / 'originals').mkdir()
    started = time.perf_counter()
    for entry in refs:
        image_path = args.manifest.parent / entry['crop_file']
        original_path = args.manifest.parent / entry['file']
        for path, key in [(image_path, 'crop_sha256'), (original_path, 'image_sha256')]:
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry[key]:
                raise ValueError(f'Approved photo hash mismatch: {entry["id"]}')
        vector, timing = encoder.encode(image_path)
        vectors.append(vector)
        crop_file = f'images/{image_path.name}'
        original_file = f'originals/{original_path.name}'
        shutil.copy2(image_path, args.output_dir / crop_file)
        shutil.copy2(original_path, args.output_dir / original_file)
        # 검색 DB에는 참고 자료만 저장하여 테스트 정답이 검색에 유입되지 않게 한다.
        records.append({'reference_id': entry['id'], 'object_id': entry['object_id'],
                        'class_name': entry['class_name'], 'description': entry['description'],
                        'image_file': crop_file, 'image_sha256': entry['crop_sha256'],
                        'original_file': original_file, 'original_sha256': entry['image_sha256'],
                        'source': entry['source'], 'source_split': entry['split'],
                        'group_key': entry['group_key'], 'row': len(records)})
        timings.append({'reference_id': entry['id'], **timing})
    matrix = np.stack(vectors).astype(np.float32)
    np.save(args.output_dir / 'embeddings.npy', matrix, allow_pickle=False)
    metadata = {'schema_version': 1, 'reference_set_version': manifest['set_version'],
                'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                'encoder_identity': encoder.identity, 'environment': encoder.environment,
                'reference_count': len(records), 'class_counts': dict(Counter(r['class_name'] for r in records)),
                'dimension': matrix.shape[1], 'dtype': str(matrix.dtype),
                'embedding_file': 'embeddings.npy',
                'embedding_sha256': hashlib.sha256((args.output_dir / 'embeddings.npy').read_bytes()).hexdigest(),
                'embedding_array_bytes': matrix.nbytes,
                'search': 'NumPy cosine similarity of L2-normalized image embeddings; stable descending order',
                'scope': 'object category references, not unique equipment identities',
                'model_load_ms': encoder.load_latency_ms,
                'build_encode_copy_save_ms': (time.perf_counter() - started) * 1000,
                'build_timings': timings, 'references': records}
    (args.output_dir / 'index.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'index': str(args.output_dir), 'shape': list(matrix.shape),
                      'array_bytes': matrix.nbytes, 'gpu': encoder.environment['gpu']}, indent=2))


if __name__ == '__main__':
    main()
