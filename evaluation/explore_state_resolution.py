"""확정 개발110장만으로 더 큰 전체 프레임 입력의 장비·경로 이득을 비교한다."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.fast_queries import infer_queries,prepare_queries,query_settings,query_policy
from src.fast_state import encode_file


def main():
    out=ROOT/'results/state_resolution_20261016/explore';out.mkdir(parents=True,exist_ok=False)
    datasets={'old50':ROOT/'data/evaluation50_states_confirmed_20261014/annotations.json',
              'dev60':ROOT/'data/video_binary_holdout_20261015/annotations_user_review_20261016.json'}
    modes=('path_binary_v1','state_refined_v1');edges=(640,768)
    doc=dict(started_at=datetime.now(timezone.utc).isoformat(),predictions=[],
        settings={m:dict(queries=query_settings(m),policy=query_policy(m)) for m in modes},
        annotation_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in datasets.items()},
        scope='기존 확정110장 개발용. 두 모드의 동일 이미지 재사용 캐시 때문에 최종 속도 판정에 사용하지 않음.')
    from experimental.server import LLM,SamplingParams
    model=LLM(model=str(ROOT/'models/qwen3vl2b_int4_awq_128'),cache_dir=str(ROOT/'models/edgellm'),engine_cache_max_size_gb=12,
        max_input_len=4096,max_kv_cache_capacity=4096,max_batch_size=1,max_image_tokens=768,max_image_tokens_per_image=768)
    try:
        for mode in modes:prepare_queries(model,mode)
        with (out/'responses.jsonl').open('w',encoding='utf-8') as stream:
            for dataset,path in datasets.items():
                ann=json.loads(path.read_text(encoding='utf-8'));assert ann['approved_for_evaluation']
                for ref in ann['images']:
                    file=path.parent/ref['file'];assert hashlib.sha256(file.read_bytes()).hexdigest()==ref['image_sha256']
                    for edge in edges:
                        uri,meta=encode_file(file,edge,'opencv_area')
                        for mode in modes:
                            tick=time.perf_counter();states,calls=infer_queries(model,SamplingParams,uri,mode)
                            row=dict(dataset=dataset,image_number=ref['number'],image_sha256=ref['image_sha256'],
                                mode=mode,image_edge=edge,preprocessing=meta,states=states,raw_calls=calls,
                                inference_ms=(time.perf_counter()-tick)*1000)
                            doc['predictions'].append(row);stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush()
                            print('RESOLUTION',dataset,ref['number'],edge,mode,states,flush=True)
        doc['completed_at']=datetime.now(timezone.utc).isoformat()
        (out/'predictions.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    finally:model.close()
    print('RESOLUTION EXPLORE COMPLETE',flush=True)


if __name__=='__main__':main()
