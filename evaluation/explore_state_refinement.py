"""사용자 확정 개발110장에서 후보 표현을 비교한다. 탐색 시간은 최종 속도로 쓰지 않는다."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import sys,time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.refine_candidates import candidates
from src.fast_state import encode_file

OUT=ROOT/'results/state_refine_20261016/explore'

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    datasets={'old50':ROOT/'data/evaluation50_states_confirmed_20261014/annotations.json',
              'dev60':ROOT/'data/video_binary_holdout_20261015/annotations_user_review_20261016.json'}
    annotations={k:json.loads(p.read_text(encoding='utf-8')) for k,p in datasets.items()}
    assert annotations['old50']['approved_for_evaluation'] and annotations['dev60']['full_review_confirmed']
    for d,ann in annotations.items():
        for r in ann['images']:assert hashlib.sha256((datasets[d].parent/r['file']).read_bytes()).hexdigest()==r['image_sha256']
    doc=dict(started_at=datetime.now(timezone.utc).isoformat(),new_inference_performed=True,
             annotations_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in datasets.items()},
             candidates=candidates(),predictions=[],timing_is_exploration_only=True,
             note='같은 이미지에서 모든 후보가 인코더 캐시를 공유. 이 시간은 실제 3항목 지연이 아님. 사람 질문은 변경하지 않음.')
    from experimental.server import LLM,SamplingParams
    model=LLM(model=str(ROOT/'models/qwen3vl2b_int4_awq_128'),cache_dir=str(ROOT/'models/edgellm'),
              engine_cache_max_size_gb=12,max_input_len=4096,max_kv_cache_capacity=4096,
              max_batch_size=1,max_image_tokens=768,max_image_tokens_per_image=768)
    try:
        with (OUT/'responses.jsonl').open('w',encoding='utf-8') as stream:
            for dataset,ann in annotations.items():
                for ref in ann['images']:
                    uri,meta=encode_file(datasets[dataset].parent/ref['file'],512,'opencv_area')
                    row=dict(dataset=dataset,image_number=ref['number'],image_sha256=ref['image_sha256'],preprocessing=meta,calls=[])
                    for field,name,prompt,labels in candidates():
                        started=time.perf_counter()
                        reply=model.chat([{'role':'user','content':[{'type':'image_url','image_url':{'url':uri}},
                            {'type':'text','text':prompt}]}],SamplingParams(max_tokens=8,temperature=0,top_k=-1,seed=1,
                            reuse_context=False,guided_decoding=('regex','('+'|'.join(labels)+')')))
                        assert reply.finish_reason=='stop' and reply.text in labels
                        row['calls'].append(dict(field=field,candidate=name,response=reply.text,state=labels[reply.text],
                            finish_reason=reply.finish_reason,generated_tokens=len(reply.token_ids),prompt_tokens=reply.prompt_tokens,
                            inference_ms=(time.perf_counter()-started)*1000))
                    doc['predictions'].append(row);stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush()
                    print(f"EXPLORE {dataset} #{ref['number']} "+' '.join(c['candidate']+'='+c['state'] for c in row['calls']),flush=True)
        doc['completed_at']=datetime.now(timezone.utc).isoformat()
        (OUT/'predictions.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    finally:model.close()
    print('EXPLORE COMPLETE',flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
