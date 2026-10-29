"""확정 query crop 10장의 종류 판정에 RAG가 미치는 영향을 기존 4필드와 별도로 진단한다."""
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.rag import ReferenceIndex
from src.rag_trt import TensorRTImageEncoder
from src.rag_vlm import build_rag_messages
from scripts.test_edgellm import MODEL_ID, REVISION

PROMPT = ('Identify the main object in the CURRENT SCENE image. Return only minified JSON with one key category. '
          'Allowed category values: AMR, cart, forklift, palletjack, person, unknown. '
          'AMR is a low mobile robot base; cart is a wheeled transport trolley; forklift has a lift mast and forks; '
          'palletjack is a low fork lifting/transport device with a control handle; person is a human. '
          'Judge visible structure in the current image; do not treat retrieved example labels as the answer. '
          'Use unknown if the main object cannot be identified. Do not infer motion, distance, safety or path.')
GUIDE = ('regex', r'\{"category":"(AMR|cart|forklift|palletjack|person|unknown)"\}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', type=int, choices=[0, 1, 3], required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError('Use a new diagnostic output directory')
    args.output_dir.mkdir(parents=True)
    os.environ.setdefault('HF_HOME', str(PROJECT / 'models/huggingface'))
    os.environ.setdefault('XDG_CACHE_HOME', str(PROJECT / '.cache'))
    os.environ.setdefault('CUDA_CACHE_PATH', str(PROJECT / '.cache/cuda'))
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    from experimental.server import LLM, SamplingParams
    from huggingface_hub import snapshot_download
    source = PROJECT / 'data/rag_reference_draft_20261013/manifest.json'
    entries = [e for e in json.loads(source.read_text(encoding='utf-8'))['images'] if e['role'] == 'query']
    metadata = {'scope': 'category_diagnostic_only; manual query crops; no 4-state output or AI Events',
                'references': args.references, 'model_id': MODEL_ID, 'revision': REVISION, 'precision': 'fp16',
                'prompt': PROMPT, 'guide': GUIDE, 'max_image_tokens': 3072, 'max_image_tokens_per_image': 768,
                'max_input_len': 4096, 'max_new_tokens': 128, 'predictions': [],
                'latency_scope': 'Jetson crop read + TensorRT retrieval + scene/reference input + VLM + category parsing; no live detection or 4-state/events',
                'manifest_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    encoder, index, model = None, None, None
    try:
        if args.references:
            encoder = TensorRTImageEncoder(PROJECT / 'models/mobileclip2_s0_trt_20261013')
            if not encoder.metadata['validated']:
                raise ValueError('Unvalidated image encoder')
            index = ReferenceIndex(PROJECT / 'data/rag_index_mobileclip2_s0_20261013', encoder.identity)
            for _ in range(3):
                encoder.encode(source.parent / entries[0]['crop_file'])
        checkpoint = snapshot_download(MODEL_ID, revision=REVISION, cache_dir=str(PROJECT / 'models/huggingface'), local_files_only=True, token=False)
        model = LLM(model=checkpoint, cache_dir=str(PROJECT / 'models/edgellm_rag_20261013'),
                    engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                    max_batch_size=1, max_image_tokens=3072, max_image_tokens_per_image=768)
        for entry in entries:
            path = source.parent / entry['crop_file']
            row = {'query_id': entry['id'], 'references': args.references, 'success': False, 'response': '',
                   'warmup': not metadata['predictions'], 'image_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            started = time.perf_counter()
            try:
                payload, matches = [], []
                retrieval_started = time.perf_counter()
                if args.references:
                    embedding, timer = encoder.encode(path)
                    matches = index.search(embedding, args.references)
                    payload = index.reference_payload(matches)
                row['retrieval_ms'] = (time.perf_counter() - retrieval_started) * 1000 if args.references else 0.0
                messages = build_rag_messages(path, PROMPT, payload)
                reply = model.chat(messages, SamplingParams(max_tokens=128, temperature=0, seed=0, top_k=-1,
                                                            reuse_context=False, guided_decoding=GUIDE))
                row.update(response=reply.text, generated_tokens=len(reply.token_ids), prompt_tokens=reply.prompt_tokens,
                           finish_reason=reply.finish_reason, reference_ids=[m['reference_id'] for m in matches])
                parsed = json.loads(reply.text)
                if set(parsed) != {'category'} or parsed['category'] not in {'AMR', 'cart', 'forklift', 'palletjack', 'person', 'unknown'} or reply.finish_reason != 'stop':
                    raise ValueError('Invalid category diagnostic response')
                row.update(category=parsed['category'], success=True)
            except (OSError, ValueError, RuntimeError) as error:
                row.update(error=str(error), category='failed')
            row['latency_ms'] = (time.perf_counter() - started) * 1000
            # 평가 정답은 검색·VLM 호출이 모두 끝난 뒤에만 채점에 사용한다.
            row['expected_category'] = entry['class_name']
            row['matched'] = row.get('category') == entry['class_name'] and row['success']
            metadata['predictions'].append(row)
            logging.info('%s refs=%s: %s / %.3fs', entry['id'], args.references, row.get('category'), row['latency_ms'] / 1000)
    finally:
        if model is not None:
            model.close()
        if encoder is not None:
            encoder.close()
        (args.output_dir / 'predictions.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return 0 if len(metadata['predictions']) == 10 and all(r['success'] for r in metadata['predictions']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
