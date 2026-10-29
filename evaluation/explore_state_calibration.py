"""개발110장에서 짧은 질문과 작은 단어 보정을 비교한다. 새40장에는 접근하지 않는다."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.fast_queries import QUERIES,PATH_BINARY,PATH_SIMPLE,word_token_id
from src.fast_state import encode_file

def settings():
    rows=[]
    for bias in (.5,1.,1.5,2.):rows.append(('equipment','original_no_'+str(bias),QUERIES[1][1],QUERIES[1][2],{'no':bias}))
    labels={'yes':'present','no':'not_observed'}
    rows.extend([
        ('equipment','short_transport','Is a forklift, pallet jack, hand truck or transport cart visible in this image? Fixed machines, workbenches, storage racks, pallets and boxes alone do not count. Answer only yes or no.',labels,{}),
        ('equipment','short_forkcart','Is identifiable material-handling equipment visible: a forklift, pallet jack, hand truck, load-carrying cart or AMR? Include recognizable partial equipment. Exclude fixed machinery, racks and work platforms. Reply only yes or no.',labels,{})])
    for bias in (.5,1.,1.5,2.):rows.append(('path','binary_clear_'+str(bias),PATH_BINARY[1],PATH_BINARY[2],{'clear':bias}))
    for bias in (0.,.5,1.,1.5):rows.append(('path','simple_no_'+str(bias),PATH_SIMPLE[1].replace('yes, no, unavailable, or unknown','yes or no').replace('Use unavailable if blur or darkness prevents assessment, and unknown if the passage is ambiguous.',''),{'yes':'clear','no':'blocked_suspected'},{'no':bias} if bias else {}))
    return rows

def main():
    out=ROOT/'results/state_refine_20261016/calibration';out.mkdir(parents=True,exist_ok=False)
    datasets={'old50':ROOT/'data/evaluation50_states_confirmed_20261014/annotations.json','dev60':ROOT/'data/video_binary_holdout_20261015/annotations_user_review_20261016.json'}
    doc=dict(started_at=datetime.now(timezone.utc).isoformat(),settings=settings(),predictions=[],timing_is_exploration_only=True,
        annotations_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in datasets.items()})
    from experimental.server import LLM,SamplingParams
    model=LLM(model=str(ROOT/'models/qwen3vl2b_int4_awq_128'),cache_dir=str(ROOT/'models/edgellm'),engine_cache_max_size_gb=12,
        max_input_len=4096,max_kv_cache_capacity=4096,max_batch_size=1,max_image_tokens=768,max_image_tokens_per_image=768)
    try:
        with (out/'responses.jsonl').open('w',encoding='utf-8') as stream:
            for dataset,path in datasets.items():
                ann=json.loads(path.read_text(encoding='utf-8'));assert ann.get('approved_for_evaluation')
                for ref in ann['images']:
                    file=path.parent/ref['file'];assert hashlib.sha256(file.read_bytes()).hexdigest()==ref['image_sha256']
                    uri,meta=encode_file(file,512,'opencv_area')
                    row=dict(dataset=dataset,image_number=ref['number'],image_sha256=ref['image_sha256'],preprocessing=meta,calls=[])
                    for field,name,prompt,labels,biases in settings():
                        biases_by_id={word_token_id(str(model.bundle_dir),w):v for w,v in biases.items()}
                        options={'logit_bias':biases_by_id} if biases_by_id else {}
                        tick=time.perf_counter()
                        reply=model.chat([{'role':'user','content':[{'type':'image_url','image_url':{'url':uri}},{'type':'text','text':prompt}]}],
                            SamplingParams(max_tokens=8,temperature=0,top_k=-1,seed=1,reuse_context=False,
                                guided_decoding=('regex','('+'|'.join(labels)+')'),**options))
                        assert reply.finish_reason=='stop' and reply.text in labels
                        row['calls'].append(dict(field=field,candidate=name,response=reply.text,state=labels[reply.text],finish_reason=reply.finish_reason,
                            generated_tokens=len(reply.token_ids),prompt_tokens=reply.prompt_tokens,word_bias=biases,logit_bias=biases_by_id,inference_ms=(time.perf_counter()-tick)*1000))
                    doc['predictions'].append(row);stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush()
                    print('CALIBRATE '+dataset+' #'+str(ref['number'])+' '+' '.join(c['candidate']+'='+c['state'] for c in row['calls']),flush=True)
        doc['completed_at']=datetime.now(timezone.utc).isoformat()
        (out/'predictions.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    finally:model.close()
    print('CALIBRATION COMPLETE',flush=True)
    return 0
if __name__=='__main__':raise SystemExit(main())
