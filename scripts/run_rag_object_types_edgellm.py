"""YOLO 없이 전체 사진에서 객체 종류와 네 상태를 한 번에 출력한다."""
import argparse
import csv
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
from src.rag_vlm import build_rag_messages
from src.rag_trt import TensorRTImageEncoder
from src.rag_whole_scene import encode_whole_scene
import numpy as np
from src.object_types import load_catalog, output_settings as object_type_settings, attach_result
from scripts.test_edgellm import attach_stage_timers, MODEL_ID, REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', type=int, choices=[0, 1, 3], default=1)
    parser.add_argument('--image-manifest', type=Path, default=PROJECT / 'data/evaluation50/manifest.json')
    parser.add_argument('--index-dir', type=Path, default=PROJECT / 'data/rag_index_mobileclip2_s0_20261013')
    parser.add_argument('--encoder-dir', type=Path, default=PROJECT / 'models/mobileclip2_s0_trt_20261013')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--numbers', type=int, nargs='+')
    parser.add_argument('--engine-image-tokens', type=int, default=3072)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError('Use a new comparison output directory')
    args.output_dir.mkdir(parents=True)
    os.environ.setdefault('HF_HOME', str(PROJECT / 'models/huggingface'))
    os.environ.setdefault('XDG_CACHE_HOME', str(PROJECT / '.cache'))
    os.environ.setdefault('CUDA_CACHE_PATH', str(PROJECT / '.cache/cuda'))
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    from huggingface_hub import snapshot_download
    from experimental.server import LLM, SamplingParams
    manifest = json.loads(args.image_manifest.read_text(encoding='utf-8'))
    entries = [r for r in manifest['images'] if not args.numbers or r['number'] in args.numbers]
    if not entries:
        raise ValueError('No selected images')
    catalog = load_catalog(args.index_dir)
    prompt, guide = object_type_settings(catalog)
    metadata = {'model_id': MODEL_ID, 'revision': REVISION, 'precision': 'fp16',
                'semantic_profile': 'object_types', 'object_catalog': catalog, 'annotation_used': False, 'scoring_performed': False, 'response_encoding': 'json', 'omit_visibility': False,
                'runtime': 'TensorRT Edge-LLM 0.11.0', 'rag_enabled': args.references > 0, 'reference_count': args.references,
                'max_image_tokens': args.engine_image_tokens, 'max_image_tokens_per_image': 768,
                'max_input_len': 4096, 'max_new_tokens': 128, 'temperature': 0, 'seed': 0,
                'path_assessment': 'visible_scene', 'prompt_variant': 'object_types_v1_with_original_state_definitions', 'output_format': 'minified_json',
                'prompt': prompt, 'guided_decoding': guide, 'predictions': [],
                'query_mode': 'whole_scene', 'roi_policy': 'no object selection, no YOLO',
                'query_preprocess': 'aspect ratio preserved, bilinear resize inside 256x256, gray RGB128 padding, no crop',
                'reference_preprocess': 'unchanged original index: Resize256/CenterCrop256',
                'detector_used': False, 'roi_manifest_used': False,
                'latency_scope': 'Jetson file read + TensorRT retrieval (RAG only) + scene/reference base64 + Edge-LLM + semantic/event conversion',
                'latency_exclusions': ['model/index/engine load', 'IPC/ACS', 'result file write'],
                'cache_scope': 'fresh process per condition/pass; each scene once; static reference media cache may be reused',
                'schema_scope': 'internal development: four states plus unique object types; category IDs mapped in code; no boxes/counts/instance IDs',
                'reference_selection': 'unchanged global top-k over all25; classification catalog is not limited to retrieved kinds',
                'catalog_index_sha256': hashlib.sha256((args.index_dir / 'index.json').read_bytes()).hexdigest(),
                'manifest_sha256': hashlib.sha256(args.image_manifest.read_bytes()).hexdigest()}
    encoder, index, model = None, None, None
    seen_refs = set()
    query_vectors = []
    vector_numbers = []
    try:
        if args.references:
            started = time.perf_counter()
            encoder = TensorRTImageEncoder(args.encoder_dir)
            if not encoder.metadata.get('validated'):
                raise ValueError('TensorRT query encoder has not passed output validation')
            index = ReferenceIndex(args.index_dir, encoder.identity)
            metadata['retrieval_load_ms'] = (time.perf_counter() - started) * 1000
            metadata['retrieval_encoder'] = encoder.metadata
            for _ in range(3):
                encode_whole_scene(encoder, args.image_manifest.parent / entries[0]['file'])
        started = time.perf_counter()
        checkpoint = snapshot_download(MODEL_ID, revision=REVISION, cache_dir=str(PROJECT / 'models/huggingface'), token=False, local_files_only=True)
        # 새 다중 이미지 엔진 캐시를 분리해 기존 단일 이미지 엔진을 퇴출하지 않는다.
        model = LLM(model=checkpoint, cache_dir=str(PROJECT / 'models/edgellm_rag_20261013'),
                    engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                    max_batch_size=1, max_image_tokens=args.engine_image_tokens, max_image_tokens_per_image=768)
        metadata['model_load_ms'] = (time.perf_counter() - started) * 1000
        metadata['bundle_dir'] = str(model.bundle_dir)
        stages = attach_stage_timers(model)
        for entry in entries:
            image = args.image_manifest.parent / entry['file']
            roi = {'roi_method': 'whole_scene_letterbox', 'selected_detection': None, 'image_sha256': entry['image_sha256']}
            result = {'image_number': entry['number'], 'image': str(image), 'response': '', 'success': False,
                      'response_encoding': 'json', 'reference_count': args.references, 'warmup': not metadata['predictions'],
                      'scene_encoder_cache_possible': False, 'roi_method': roi['roi_method'],
                      'selected_detection': roi['selected_detection'], 'retrieval_ms': 0.0,
                      'image_sha256': entry['image_sha256'], 'query_image': str(image)}
            start = time.perf_counter()
            try:
                if hashlib.sha256(image.read_bytes()).hexdigest() != roi['image_sha256']:
                    raise ValueError('Source image differs from the ROI preparation image')
                payload, matches = [], []
                if args.references:
                    retrieval_start = time.perf_counter()
                    vector, encoding_timing, query_canvas = encode_whole_scene(encoder, image)
                    query_vectors.append(vector)
                    vector_numbers.append(entry['number'])
                    matches = index.search(vector, args.references)
                    payload = index.reference_payload(matches)
                    result['retrieval_ms'] = (time.perf_counter() - retrieval_start) * 1000
                    result['retrieval_stages'] = encoding_timing
                result['references'] = [{k: m[k] for k in ('reference_id', 'object_id', 'class_name', 'cosine_similarity')} for m in matches]
                result['reference_encoder_cache_possible'] = [p['reference_id'] in seen_refs for p in payload]
                seen_refs.update(p['reference_id'] for p in payload)
                prepare_start = time.perf_counter()
                messages = build_rag_messages(image, prompt, payload)
                result['input_prepare_ms'] = (time.perf_counter() - prepare_start) * 1000
                result['input_image_count'] = 1 + len(payload)
                stages.clear()
                chat_start = time.perf_counter()
                reply = model.chat(messages, SamplingParams(max_tokens=128, temperature=0, top_k=-1, seed=0,
                                                            reuse_context=False, guided_decoding=guide))
                result.update(response=reply.text, success=True, generated_tokens=len(reply.token_ids),
                              prompt_tokens=reply.prompt_tokens, finish_reason=reply.finish_reason,
                              chat_ms=(time.perf_counter() - chat_start) * 1000, **stages)
                result['latency_ms'] = (time.perf_counter() - start) * 1000
                attach_result(result, catalog)
                if result['pipeline_success']:
                    result['structured_result']['context'].update(rag_used=bool(payload), rag_reference_ids=[p['reference_id'] for p in payload])
            except (OSError, ValueError, RuntimeError) as error:
                result.update(success=False, pipeline_success=False, error_type=type(error).__name__, error=str(error))
                logging.exception('RAG comparison request failed')
            result['pipeline_latency_ms'] = (time.perf_counter() - start) * 1000
            result['latency_ms'] = result['pipeline_latency_ms']
            if args.references and result.get('references'):
                # 검토용 전처리 사진 저장은 추론 지연 측정이 끝난 후 한다.
                preview = args.output_dir / 'query_inputs' / f"{entry['number']:02d}.png"
                preview.parent.mkdir(exist_ok=True)
                query_canvas.save(preview)
                result['query_preview'] = preview.relative_to(args.output_dir).as_posix()
            metadata['predictions'].append(result)
            logging.info('image %s refs %s: %.3f sec / %s', entry['number'], args.references, result['pipeline_latency_ms'] / 1000, result['response'])
    except Exception as error:
        metadata['setup_error'] = {'type': type(error).__name__, 'message': str(error)}
        logging.exception('RAG comparison setup failed')
    finally:
        if model is not None:
            model.close()
        if encoder is not None:
            encoder.close()
        if query_vectors:
            np.save(args.output_dir / 'query_embeddings.npy', np.stack(query_vectors), allow_pickle=False)
            metadata['query_embedding_numbers'] = vector_numbers
        (args.output_dir / 'predictions.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        fields = ['image_number', 'reference_count', 'warmup', 'success', 'pipeline_success', 'response',
                  'retrieval_ms', 'input_prepare_ms', 'chat_ms', 'postprocess_latency_ms', 'pipeline_latency_ms',
                  'prompt_tokens', 'generated_tokens', 'input_image_count', 'roi_method', 'error']
        with (args.output_dir / 'benchmark.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(metadata['predictions'])
    return 0 if len(metadata['predictions']) == len(entries) and all(r.get('pipeline_success') for r in metadata['predictions']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
