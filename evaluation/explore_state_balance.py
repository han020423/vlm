"""개발110장에서 문장 방향·정의와 작은 보정 범위를 추가 비교한다."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.fast_queries import QUERIES,PATH_BINARY,word_token_id
from src.fast_state import encode_file


def settings():
    rows=[];equipment={'yes':'present','no':'not_observed'};blocked={'yes':'blocked_suspected','no':'clear'}
    for b in (.2,.3,.4):rows.append(('path','binary_clear_'+str(b),PATH_BINARY[1],PATH_BINARY[2],{'clear':b}))
    for b in (.25,.75):rows.append(('equipment','original_no_'+str(b),QUERIES[1][1],QUERIES[1][2],{'no':b}))
    prompts=[
        ('equipment','carrier',"""Is a mobile carrier for moving goods visible in this image, such as a forklift, pallet jack, wheeled load-carrying cart or AMR?
A recognizable partial carrier counts. Fixed machinery, worktables, storage racks, platforms, loose parts and pallets alone do not count.
Answer only yes or no. Use visible evidence only.""",equipment,{}),
        ('equipment','transport_refined',QUERIES[1][1].replace(' or transport vehicles','').replace('Fixed machines, racks, boxes and pallets alone','Fixed machines, work platforms, wheeled workstations, storage racks, boxes and pallets alone'),QUERIES[1][2],{}),
        ('equipment','stationary_only',"""Are the visible factory objects only machinery, worktables, storage racks, platforms, loose parts or pallets, with no identifiable forklift, pallet jack, goods transport cart or AMR?
Answer only yes or no. A recognizable partial transport vehicle or load-carrying cart means no. Use visible evidence only.""",{'yes':'not_observed','no':'present'},{}),
        ('path','direct_blocker',"""Is the onward floor passage visibly blocked in this warehouse image?
Answer only yes or no.
Yes: a person, cart, vehicle, load, rack, workbench or wall interrupts or ends the passage, with no connected open continuation visible beside it.
No: open floor visibly continues from the foreground ahead or around the object, including a side aisle or turn.
Inspect the visible floor connection. An object beside an open aisle does not block it. Empty foreground alone is not an onward continuation. Do not infer hidden routes or judge safety.""",blocked,{}),
        ('path','open_end',"""Does the visible floor passage end at an obstacle, without any connected open passage ahead or beside it?
Return only yes or no.
Answer yes for a person, transport equipment, load, rack, workbench or wall across the onward space with no visible way around.
Answer no if connected open floor continues forward or turns to either side. Objects along the boundary of an open floor area do not block that area.
An isolated patch of nearby floor is insufficient to establish an onward route. Use visible evidence only, not physical clearance or safety.""",blocked,{}),
        ('path','binary_compact',"""Classify the visible onward floor passage as clear or blocked.
clear: connected open floor continues from the foreground ahead or beside obstacles, including a visible turn or cross-aisle.
blocked: a person, vehicle, load, rack, workbench or wall cuts off the onward space, with no connected open passage visible beside it.
Objects beside an open passage do not block it. A small isolated foreground floor patch is not an open continuation. Use visible evidence only. Return one word.""",PATH_BINARY[2],{}),
    ]
    rows.extend(prompts)
    for name in ('direct_blocker','open_end'):
        field,_,prompt,labels,_=next(r for r in prompts if r[1]==name)
        rows.append((field,name+'_yes_0.5',prompt,labels,{'yes':.5}))
    return rows


def main():
    out=ROOT/'results/state_refine_20261016/balance';out.mkdir(parents=True,exist_ok=False)
    datasets={'old50':ROOT/'data/evaluation50_states_confirmed_20261014/annotations.json','dev60':ROOT/'data/video_binary_holdout_20261015/annotations_user_review_20261016.json'}
    doc=dict(started_at=datetime.now(timezone.utc).isoformat(),settings=settings(),predictions=[],timing_is_exploration_only=True,
        annotations_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in datasets.items()})
    from experimental.server import LLM,SamplingParams
    model=LLM(model=str(ROOT/'models/qwen3vl2b_int4_awq_128'),cache_dir=str(ROOT/'models/edgellm'),engine_cache_max_size_gb=12,
        max_input_len=4096,max_kv_cache_capacity=4096,max_batch_size=1,max_image_tokens=768,max_image_tokens_per_image=768)
    try:
        with (out/'responses.jsonl').open('w',encoding='utf-8') as stream:
            for dataset,path in datasets.items():
                ann=json.loads(path.read_text(encoding='utf-8'));assert ann['approved_for_evaluation']
                for ref in ann['images']:
                    file=path.parent/ref['file'];assert hashlib.sha256(file.read_bytes()).hexdigest()==ref['image_sha256']
                    uri,meta=encode_file(file,512,'opencv_area')
                    row=dict(dataset=dataset,image_number=ref['number'],image_sha256=ref['image_sha256'],preprocessing=meta,calls=[])
                    for field,name,prompt,labels,biases in settings():
                        ids={word_token_id(str(model.bundle_dir),w):v for w,v in biases.items()};options={'logit_bias':ids} if ids else {}
                        tick=time.perf_counter()
                        reply=model.chat([{'role':'user','content':[{'type':'image_url','image_url':{'url':uri}},{'type':'text','text':prompt}]}],
                            SamplingParams(max_tokens=8,temperature=0,top_k=-1,seed=1,reuse_context=False,
                                guided_decoding=('regex','('+'|'.join(labels)+')'),**options))
                        assert reply.finish_reason=='stop' and reply.text in labels
                        row['calls'].append(dict(field=field,candidate=name,response=reply.text,state=labels[reply.text],finish_reason=reply.finish_reason,
                            generated_tokens=len(reply.token_ids),prompt_tokens=reply.prompt_tokens,word_bias=biases,logit_bias=ids,inference_ms=(time.perf_counter()-tick)*1000))
                    doc['predictions'].append(row);stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush()
                    print('BALANCE '+dataset+' #'+str(ref['number'])+' '+' '.join(c['candidate']+'='+c['state'] for c in row['calls']),flush=True)
        doc['completed_at']=datetime.now(timezone.utc).isoformat()
        (out/'predictions.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    finally:model.close()
    print('BALANCE COMPLETE',flush=True)


if __name__=='__main__':main()
