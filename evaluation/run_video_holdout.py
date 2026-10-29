"""사전 고정한 새 영상 프레임에서 기존·개선 설정을 비교한다."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fast_state import encode_frame
from src.fast_queries import infer_queries, prepare_queries, query_policy, query_settings

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path-mode', choices=('simple','path_ensemble_v1'), required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    dataset = ROOT/'data/video_holdout_20261015'
    freeze = json.loads((dataset/'freeze.json').read_text(encoding='utf-8'))
    annotations = json.loads((dataset/'annotations.json').read_text(encoding='utf-8'))
    assert annotations['frozen']
    assert annotations['reference_status'] == 'assistant_provisional_not_user_approved'
    assert sha(dataset/'annotations.json') == freeze['annotations_sha256']
    assert sha(dataset/'manifest.json') == freeze['manifest_sha256']
    for name, digest in freeze['frozen_source_sha256'].items():
        assert sha(ROOT/name) == digest, name
    for row in annotations['images']:
        assert sha(dataset/row['file']) == row['image_sha256'], row['file']
    args.output_dir.mkdir(parents=True, exist_ok=False)
    doc = dict(started_at=datetime.now(timezone.utc).isoformat(), mode=args.path_mode,
        reference_status=annotations['reference_status'], freeze=freeze,
        queries=query_settings(args.path_mode), policy=query_policy(args.path_mode),
        image_edge=512, reuse_context=False, temperature=0, seed=1,
        timing_scope={'pipeline_ms':'디코딩된 전체 4K 프레임의 축소·PNG/base64·사람/장비/경로 추론·상태 결합',
                      'file_to_output_ms':'원본 PNG 파일 읽기·디코딩 + pipeline_ms',
                      'excluded':'모델 준비, 입력 해시 검증, 채점, 결과 저장'}, predictions=[])
    import cv2
    import numpy as np
    from experimental.server import LLM, SamplingParams
    model = None
    try:
        tick = time.perf_counter()
        model = LLM(model=str(ROOT/'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT/'models/edgellm'),
            engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
            max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
        prepare_queries(model, args.path_mode)
        doc.update(load_seconds=time.perf_counter()-tick, bundle_dir=str(model.bundle_dir))
        with (args.output_dir/'responses.jsonl').open('w',encoding='utf-8') as stream:
            for index, entry in enumerate(annotations['images']):
                row = dict(image_number=entry['number'], seconds=entry['seconds'],
                    cohort=entry['cohort'], image_sha256=entry['image_sha256'],
                    success=False, first_request=index==0)
                begin = time.perf_counter()
                try:
                    raw = (dataset/entry['file']).read_bytes()
                    frame = cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
                    if frame is None:
                        raise ValueError('영상 프레임 디코딩 실패')
                    decoded = time.perf_counter()
                    uri, metadata = encode_frame(frame,512,'opencv_area')
                    prepared = time.perf_counter()
                    states, calls = infer_queries(model,SamplingParams,uri,args.path_mode)
                    ended = time.perf_counter()
                    row.update(states=states,raw_calls=calls,success=True,preprocessing=metadata,
                        decode_ms=(decoded-begin)*1000,preprocess_ms=(prepared-decoded)*1000,
                        inference_ms=(ended-prepared)*1000,pipeline_ms=(ended-decoded)*1000)
                except Exception as error:
                    ended = time.perf_counter()
                    row['error'] = f'{type(error).__name__}: {error}'
                row['file_to_output_ms'] = (ended-begin)*1000
                doc['predictions'].append(row)
                stream.write(json.dumps(row,ensure_ascii=False)+'\n')
                stream.flush()
                print(f"{args.path_mode} #{entry['number']:02d} {row.get('pipeline_ms',-1):.1f}ms {row.get('states',row.get('error'))}",flush=True)
        doc['completed_at'] = datetime.now(timezone.utc).isoformat()
        (args.output_dir/'predictions.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    finally:
        if model is not None:
            model.close()
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
