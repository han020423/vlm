"""고정한 정상·차단 질의를 기존 50장과 새 시퀀스에서 실행한다."""
import argparse
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import sys,time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.fast_queries import infer_queries,prepare_queries,query_policy,query_settings
from src.fast_state import encode_frame
from evaluation.run_fast_state_matrix import score

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=('old50','new60'),required=True)
    parser.add_argument('--path-mode',choices=('simple','path_binary_v1'),required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    freeze_path=ROOT/'data/video_binary_holdout_20261015/freeze.json'
    freeze=json.loads(freeze_path.read_text(encoding='utf-8'))
    annotation_path=ROOT/freeze['datasets'][args.dataset]['annotations']
    assert sha(annotation_path)==freeze['datasets'][args.dataset]['annotations_sha256']
    for name,digest in freeze['frozen_source_sha256'].items():assert sha(ROOT/name)==digest,name
    annotations=json.loads(annotation_path.read_text(encoding='utf-8'))
    for ref in annotations['images']:assert sha(annotation_path.parent/ref['file'])==ref['image_sha256']
    args.output_dir.mkdir(parents=True,exist_ok=False)
    doc=dict(started_at=datetime.now(timezone.utc).isoformat(),dataset=args.dataset,mode=args.path_mode,
        freeze_sha256=sha(freeze_path),annotations_sha256=sha(annotation_path),queries=query_settings(args.path_mode),
        policy=query_policy(args.path_mode),image_edge=512,temperature=0,seed=1,reuse_context=False,
        new_inference_performed=True,predictions=[],
        latency_scope={'pipeline_ms':'디코딩된 전체 프레임 축소·PNG/base64·사람/장비/경로 3회 질의·상태 해석',
            'file_to_output_ms':'파일 읽기·디코딩 + pipeline_ms','excluded':'모델 준비·입력 검증·채점·결과 저장'})
    import cv2,numpy as np
    from experimental.server import LLM,SamplingParams
    model=None
    try:
        started=time.perf_counter()
        model=LLM(model=str(ROOT/'models/qwen3vl2b_int4_awq_128'),cache_dir=str(ROOT/'models/edgellm'),
            engine_cache_max_size_gb=12,max_input_len=4096,max_kv_cache_capacity=4096,
            max_batch_size=1,max_image_tokens=768,max_image_tokens_per_image=768)
        prepare_queries(model,args.path_mode)
        doc.update(load_seconds=time.perf_counter()-started,bundle_dir=str(model.bundle_dir))
        with (args.output_dir/'responses.jsonl').open('w',encoding='utf-8') as stream:
            for index,ref in enumerate(annotations['images']):
                row=dict(image_number=ref['number'],image_sha256=ref['image_sha256'],success=False,first_request=index==0)
                begin=time.perf_counter();decoded=None
                try:
                    raw=(annotation_path.parent/ref['file']).read_bytes()
                    frame=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
                    if frame is None:raise ValueError('이미지 디코딩 실패')
                    decoded=time.perf_counter()
                    uri,metadata=encode_frame(frame,512,'opencv_area')
                    prepared=time.perf_counter()
                    states,calls=infer_queries(model,SamplingParams,uri,args.path_mode)
                    ended=time.perf_counter()
                    row.update(success=True,states=states,raw_calls=calls,preprocessing=metadata,
                        decode_ms=(decoded-begin)*1000,preprocess_ms=(prepared-decoded)*1000,
                        inference_ms=(ended-prepared)*1000,pipeline_ms=(ended-decoded)*1000)
                except Exception as error:
                    ended=time.perf_counter();row['error']=f'{type(error).__name__}: {error}'
                    row['pipeline_ms']=(ended-(decoded or begin))*1000
                row['file_to_output_ms']=(ended-begin)*1000
                doc['predictions'].append(row);stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush()
                print(f"{args.dataset} {args.path_mode} #{ref['number']:02d} {row['pipeline_ms']:.1f}ms {row.get('states',row.get('error'))}",flush=True)
        doc['score']=score(doc['predictions'],annotations)
        doc['completed_at']=datetime.now(timezone.utc).isoformat()
        (args.output_dir/'predictions.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    finally:
        if model is not None:model.close()
    return 0

if __name__=='__main__':raise SystemExit(main())
