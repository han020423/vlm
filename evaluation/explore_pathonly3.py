"""경로만의 작은 출력 보정을110장에 동일 적용해 검출·오차단을 비교한다."""
from datetime import datetime,timezone
import hashlib,json,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.pathonly_candidates import BASE,CANDIDATES,LABELS
from evaluation.pathonly_candidates2 import candidates
from src.fast_queries import word_token_id
from src.fast_state import encode_file
OUT=ROOT/'results/pathonly_20261016/explore3';FREEZE=ROOT/'data/pathonly_20261016/explore3_freeze.json'
def settings():
    prompts={n:p for n,p,l in candidates()}
    return [('baseline_clear_010',BASE,LABELS,{'clear':.1})]+[
        (f'turn_clear_{int(b*100):03d}',prompts['turn_min'],LABELS,{'clear':b}) for b in (.1,.2,.3)]+[
        ('boundary_blocked_010',prompts['boundary_min'],LABELS,{'blocked':.1}),
        ('near_blocked_030',CANDIDATES['near_replace'],LABELS,{'blocked':.3}),
        ('near_blocked_060',CANDIDATES['near_replace'],LABELS,{'blocked':.6})]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    freeze=json.loads(FREEZE.read_text(encoding='utf-8'));assert freeze['settings']==json.loads(json.dumps(settings()))
    for name,digest in freeze['source_sha256'].items():assert sha(ROOT/name)==digest,name
    refs={}
    for d,v in freeze['datasets'].items():
        p=ROOT/v['annotations'];assert sha(p)==v['sha256'];a=json.loads(p.read_text(encoding='utf-8'));assert a['approved_for_evaluation']
        if d=='dev60':assert a['full_review_confirmed']
        for r in a['images']:assert sha(p.parent/r['file'])==r['image_sha256']
        refs[d]=(p,a)
    OUT.mkdir(parents=True,exist_ok=False)
    doc=dict(started_at=datetime.now(timezone.utc).isoformat(),freeze_sha256=sha(FREEZE),settings=settings(),
             candidates=[(n,p,l) for n,p,l,b in settings()],biases={n:b for n,p,l,b in settings()},
             confirmed_only=True,image_edge=512,predictions=[],timing_is_exploration_only=True)
    from experimental.server import LLM,SamplingParams
    model=LLM(model=str(ROOT/'models/qwen3vl2b_int4_awq_128'),cache_dir=str(ROOT/'models/edgellm'),
              engine_cache_max_size_gb=12,max_input_len=4096,max_kv_cache_capacity=4096,max_batch_size=1,
              max_image_tokens=768,max_image_tokens_per_image=768)
    try:
        ids={n:{word_token_id(str(model.bundle_dir),w):v for w,v in b.items()} for n,p,l,b in settings()}
        with (OUT/'responses.jsonl').open('w',encoding='utf-8') as stream:
            for d,(p,ann) in refs.items():
                for ref in ann['images']:
                    uri,meta=encode_file(p.parent/ref['file'],512,'opencv_area')
                    row=dict(dataset=d,image_number=ref['number'],image_sha256=ref['image_sha256'],preprocessing=meta,calls=[])
                    for name,prompt,labels,bias in settings():
                        begin=time.perf_counter()
                        reply=model.chat([{'role':'user','content':[{'type':'image_url','image_url':{'url':uri}},{'type':'text','text':prompt}]}],
                            SamplingParams(max_tokens=8,temperature=0,top_k=-1,seed=1,reuse_context=False,
                                guided_decoding=('regex','('+'|'.join(labels)+')'),logit_bias=ids[name]))
                        assert reply.finish_reason=='stop' and reply.text in labels
                        row['calls'].append(dict(candidate=name,response=reply.text,state=labels[reply.text],word_bias=bias,logit_bias=ids[name],
                            finish_reason=reply.finish_reason,generated_tokens=len(reply.token_ids),prompt_tokens=reply.prompt_tokens,inference_ms=(time.perf_counter()-begin)*1000))
                    doc['predictions'].append(row);stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush()
                    print(f"PATHONLY3 {d} #{ref['number']:02d} "+' '.join(c['candidate']+'='+c['response'] for c in row['calls']),flush=True)
        doc['completed_at']=datetime.now(timezone.utc).isoformat();(OUT/'predictions.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    finally:model.close()
if __name__=='__main__':main()
