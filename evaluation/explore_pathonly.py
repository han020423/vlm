"""최신 확정110장으로 경로 질문만 탐색한다. 탐색 시간은 최종 속도가 아니다."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.pathonly_candidates import candidates
from src.fast_state import encode_file
OUT=ROOT/'results/pathonly_20261016/explore'
FREEZE=ROOT/'data/pathonly_20261016/explore_freeze.json'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    freeze=json.loads(FREEZE.read_text(encoding='utf-8'))
    assert freeze['confirmed_only'] and freeze['image_edge']==512
    assert freeze['candidates']==json.loads(json.dumps(candidates()))
    for name,digest in freeze['source_sha256'].items():assert sha(ROOT/name)==digest,name
    refs={}
    for d,v in freeze['datasets'].items():
        p=ROOT/v['annotations'];assert sha(p)==v['sha256']
        ann=json.loads(p.read_text(encoding='utf-8'));assert ann['approved_for_evaluation']
        if d=='dev60':assert ann['full_review_confirmed']
        for r in ann['images']:assert sha(p.parent/r['file'])==r['image_sha256']
        refs[d]=(p,ann)
    OUT.mkdir(parents=True,exist_ok=False)
    doc=dict(started_at=datetime.now(timezone.utc).isoformat(),freeze_sha256=sha(FREEZE),candidates=candidates(),
             confirmed_only=True,image_edge=512,annotations_sha256={d:sha(p) for d,(p,a) in refs.items()},
             predictions=[],timing_is_exploration_only=True,
             note='같은 이미지에서 후보가 시각 캐시를 공유한다. 경로 단독 탐색으로 실제3항목 처리시간이 아니다.')
    from experimental.server import LLM,SamplingParams
    model=LLM(model=str(ROOT/'models/qwen3vl2b_int4_awq_128'),cache_dir=str(ROOT/'models/edgellm'),
              engine_cache_max_size_gb=12,max_input_len=4096,max_kv_cache_capacity=4096,
              max_batch_size=1,max_image_tokens=768,max_image_tokens_per_image=768)
    try:
        with (OUT/'responses.jsonl').open('w',encoding='utf-8') as stream:
            for d,(p,ann) in refs.items():
                for ref in ann['images']:
                    uri,meta=encode_file(p.parent/ref['file'],512,'opencv_area')
                    row=dict(dataset=d,image_number=ref['number'],image_sha256=ref['image_sha256'],preprocessing=meta,calls=[])
                    for name,prompt,labels in candidates():
                        begin=time.perf_counter()
                        reply=model.chat([{'role':'user','content':[{'type':'image_url','image_url':{'url':uri}},
                            {'type':'text','text':prompt}]}],SamplingParams(max_tokens=8,temperature=0,top_k=-1,seed=1,
                            reuse_context=False,guided_decoding=('regex','('+'|'.join(labels)+')')))
                        assert reply.finish_reason=='stop' and reply.text in labels
                        row['calls'].append(dict(candidate=name,response=reply.text,state=labels[reply.text],finish_reason=reply.finish_reason,
                            generated_tokens=len(reply.token_ids),prompt_tokens=reply.prompt_tokens,inference_ms=(time.perf_counter()-begin)*1000))
                    doc['predictions'].append(row);stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush()
                    print(f"PATHONLY {d} #{ref['number']:02d} "+' '.join(c['candidate']+'='+c['response'] for c in row['calls']),flush=True)
        doc['completed_at']=datetime.now(timezone.utc).isoformat()
        (OUT/'predictions.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    finally:model.close()
if __name__=='__main__':main()
