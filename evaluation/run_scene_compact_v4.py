"""확정110장의 자유 장면 설명 원문과 실제 처리시간을 보존한다."""
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.fast_state import encode_frame
OUT=ROOT/('results/scene_compact_v4_20261016_pilot' if '--pilot' in sys.argv else 'results/scene_compact_v4_20261016')
FREEZE=ROOT/'data/scene_compact_v4_20261016/freeze.json'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    import cv2
    import numpy as np
    from experimental.server import LLM, SamplingParams
    freeze=json.loads(FREEZE.read_text(encoding='utf-8'))
    assert freeze['confirmed_only'] and freeze['image_edge']==512
    for name,digest in freeze['source_sha256'].items():
        assert sha(ROOT/name)==digest,name
    datasets={}
    for dataset,definition in freeze['datasets'].items():
        path=ROOT/definition['annotations']
        assert sha(path)==definition['sha256']
        ann=json.loads(path.read_text(encoding='utf-8'))
        assert ann['approved_for_evaluation']
        if dataset=='dev60':
            assert ann['full_review_confirmed']
        assert len(ann['images'])==definition['count']
        for ref in (ann['images'][:6] if '--pilot' in sys.argv else ann['images']):
            assert sha(path.parent/ref['file'])==ref['image_sha256']
        datasets[dataset]=(path,ann)
    OUT.mkdir(parents=True,exist_ok=False)
    doc=dict(started_at=datetime.now(timezone.utc).isoformat(),freeze_sha256=sha(FREEZE),
        completed=False,model=freeze['model'],predictions=[],
        latency_scope={'pipeline_ms':'디코딩 후512px축소·PNG/base64·짧은설명2회. 첫 요청 포함. 모델 준비·저장 제외.',
                       'file_to_output_ms':'파일 읽기·디코딩+pipeline_ms. 기존 속도형3항목 호출 미포함. Scene/Passage 별도 질의2회.'})
    save(OUT/'results.json',doc)
    model=None
    try:
        start=time.perf_counter()
        model=LLM(model=str(ROOT/freeze['model']),cache_dir=str(ROOT/'models/edgellm'),
            engine_cache_max_size_gb=12,max_input_len=4096,max_kv_cache_capacity=4096,
            max_batch_size=1,max_image_tokens=768,max_image_tokens_per_image=768)
        doc.update(load_seconds=time.perf_counter()-start,bundle_dir=str(model.bundle_dir))
        with (OUT/'responses.jsonl').open('w',encoding='utf-8') as stream:
            for dataset,(path,ann) in datasets.items():
                for ref in (ann['images'][:6] if '--pilot' in sys.argv else ann['images']):
                    row=dict(dataset=dataset,image_number=ref['number'],image_sha256=ref['image_sha256'],
                             first_request=not doc['predictions'],success=False)
                    try:
                        start=time.perf_counter()
                        raw=(path.parent/ref['file']).read_bytes()
                        frame=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
                        if frame is None:
                            raise ValueError('이미지 디코딩 실패')
                        decoded=time.perf_counter()
                        uri,meta=encode_frame(frame,512,'opencv_area')
                        prepared=time.perf_counter()
                        calls=[]
                        for field,query in freeze['queries']:
                            tick=time.perf_counter()
                            reply=model.chat([{'role':'user','content':[
                                {'type':'image_url','image_url':{'url':uri}},
                                {'type':'text','text':query}]}],SamplingParams(**freeze['sampling']))
                            calls.append(dict(field=field,response=reply.text,finish_reason=reply.finish_reason,
                                generated_tokens=len(reply.token_ids),prompt_tokens=reply.prompt_tokens,
                                inference_ms=(time.perf_counter()-tick)*1000))
                        ended=time.perf_counter()
                        assert max(meta['sent_size'])<=512
                        row.update(success=True,response='\n'.join(c['field']+': '+c['response'] for c in calls),
                            finish_reason='stop' if all(c['finish_reason']=='stop' for c in calls) else 'length',
                            raw_calls=calls,generated_tokens=sum(c['generated_tokens'] for c in calls),
                            prompt_tokens=sum(c['prompt_tokens'] for c in calls),
                            preprocessing=meta,image_uri_sha256=hashlib.sha256(uri.encode()).hexdigest(),
                            decode_ms=(decoded-start)*1000,preprocess_ms=(prepared-decoded)*1000,
                            inference_ms=(ended-prepared)*1000,pipeline_ms=(ended-decoded)*1000,
                            file_to_output_ms=(ended-start)*1000)
                        # 갤러리에는 원본뿐 아니라 모델에 실제 전달된 PNG도 그대로 남긴다.
                        media=OUT/'inputs'/dataset/f'{ref["number"]:02d}.png'
                        media.parent.mkdir(parents=True,exist_ok=True)
                        media.write_bytes(base64.b64decode(uri.split(',',1)[1]))
                    except Exception as error:
                        row['error']=f'{type(error).__name__}: {error}'
                        traceback.print_exc()
                    doc['predictions'].append(row)
                    stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush()
                    save(OUT/'results.json',doc)
                    print(f'SCENE {dataset} #{ref["number"]:02d} '+json.dumps(row,ensure_ascii=False),flush=True)
        doc.update(completed=True,completed_at=datetime.now(timezone.utc).isoformat())
        save(OUT/'results.json',doc)
    finally:
        if model is not None:
            model.close()

if __name__=='__main__':
    main()
