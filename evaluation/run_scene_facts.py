"""동일512px 프레임의 최상 상태 판정과 추가 근거 코드 원문을 보존한다."""
import base64,hashlib,json,re,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.fast_state import encode_frame
from src.fast_queries import query_settings,query_policy,infer_queries,prepare_queries
FREEZE=ROOT/'data/scene_facts_20261016/freeze.json'
OUT=ROOT/('results/scene_facts_20261016_pilot' if '--pilot' in sys.argv else 'results/scene_facts_20261016')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    import cv2,numpy as np
    from experimental.server import LLM,SamplingParams
    freeze=json.loads(FREEZE.read_text(encoding='utf-8'))
    for f,h in freeze['source_sha256'].items():assert sha(ROOT/f)==h,f
    assert json.loads(json.dumps(query_settings(freeze['state_mode'])))==freeze['state_queries']
    assert query_policy(freeze['state_mode'])==freeze['state_policy']
    datasets={}
    for d,v in freeze['datasets'].items():
        path=ROOT/v['annotations'];assert sha(path)==v['sha256']
        ann=json.loads(path.read_text(encoding='utf-8'));assert ann['approved_for_evaluation']
        if d=='dev60':assert ann['full_review_confirmed']
        for ref in ann['images']:assert sha(path.parent/ref['file'])==ref['image_sha256']
        datasets[d]=(path,ann)
    OUT.mkdir(exist_ok=False)
    doc=dict(completed=False,freeze_sha256=sha(FREEZE),predictions=[],started_at=datetime.now(timezone.utc).isoformat(),
        latency_scope='ファイル読込・デコード後の512px前処理+3状態+条件付き位置/種類+通路根拠。初回含む。モデル準備・保存除外。')
    doc['latency_scope']='파일 읽기·디코딩 후512px 전처리+3상태+조건부 위치/종류+통로 근거. 첫 요청 포함. 모델 준비·저장 제외.'
    model=None
    try:
        model=LLM(model=str(ROOT/freeze['model']),cache_dir=str(ROOT/'models/edgellm'),engine_cache_max_size_gb=12,
            max_input_len=4096,max_kv_cache_capacity=4096,max_batch_size=1,max_image_tokens=768,max_image_tokens_per_image=768)
        prepare_queries(model,freeze['state_mode']);doc['bundle_dir']=str(model.bundle_dir)
        with (OUT/'responses.jsonl').open('w',encoding='utf-8') as stream:
            for d,(path,ann) in datasets.items():
                for ref in (ann['images'][:6] if '--pilot' in sys.argv else ann['images']):
                    start=time.perf_counter();raw=(path.parent/ref['file']).read_bytes()
                    frame=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
                    assert frame is not None
                    decoded=time.perf_counter();uri,meta=encode_frame(frame,512,'opencv_area');prepared=time.perf_counter()
                    states,state_calls=infer_queries(model,SamplingParams,uri,freeze['state_mode'])
                    state_end=time.perf_counter();fields=[]
                    if states['people']=='present':fields.append('people_position')
                    if states['equipment']=='present':fields+=['equipment_kind','equipment_position']
                    fields.append('passage_evidence');calls=[];facts={}
                    for field in fields:
                        q=freeze['queries'][field];tick=time.perf_counter()
                        reply=model.chat([{'role':'user','content':[{'type':'image_url','image_url':{'url':uri}},
                            {'type':'text','text':q['prompt']}]}],SamplingParams(**freeze['sampling'],
                            guided_decoding=('regex','('+'|'.join(q['labels'])+')')))
                        assert reply.finish_reason=='stop' and reply.text in q['labels'],(field,reply.text,reply.finish_reason)
                        calls.append(dict(field=field,response=reply.text,finish_reason=reply.finish_reason,
                            generated_tokens=len(reply.token_ids),inference_ms=(time.perf_counter()-tick)*1000,
                            image_uri_sha256=hashlib.sha256(uri.encode()).hexdigest()))
                        facts[field]=reply.text
                    ended=time.perf_counter()
                    conflict=[]
                    if states['people']=='present' and facts.get('people_position')=='none':conflict.append('people')
                    if states['equipment']=='present' and ('none' in (facts.get('equipment_kind'),facts.get('equipment_position'))):conflict.append('equipment')
                    evidence=facts['passage_evidence']
                    if (states['path']=='clear' and evidence.startswith('blocked_')) or (states['path']=='blocked_suspected' and evidence.startswith('open_')):conflict.append('path')
                    row=dict(dataset=d,image_number=ref['number'],image_sha256=ref['image_sha256'],success=True,
                        states=states,facts=facts,conflicts=conflict,raw_calls=state_calls+calls,preprocessing=meta,
                        pipeline_ms=(ended-decoded)*1000,base_state_ms=(state_end-prepared)*1000,
                        added_facts_ms=(ended-state_end)*1000,preprocess_ms=(prepared-decoded)*1000,
                        file_to_output_ms=(ended-start)*1000,call_count=len(state_calls)+len(calls),
                        generated_tokens=sum(c['generated_tokens'] for c in state_calls+calls))
                    doc['predictions'].append(row);stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush()
                    save(OUT/'results.json',doc)
                    print('FACTS '+json.dumps(row,ensure_ascii=False),flush=True)
                    media=OUT/'inputs'/d/f'{ref["number"]:02d}.png';media.parent.mkdir(parents=True,exist_ok=True)
                    media.write_bytes(base64.b64decode(uri.split(',',1)[1]))
        doc.update(completed=True,completed_at=datetime.now(timezone.utc).isoformat());save(OUT/'results.json',doc)
    finally:
        if model is not None:model.close()
if __name__=='__main__':main()
