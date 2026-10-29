"""문법 강제의 단어 손상을 피하고 짧은 두 질의로 실제 관찰을 생성한다."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'data/scene_compact_v3_20261016'
QUERIES=[
    ['Scene','Where are the visible people and transport equipment in this image? Name only the main person or vehicle and its image location. Ignore fixed machines, shelves and storage frames. Answer in English with one brief phrase of at most 12 words, or None visible. Do not infer motion.'],
    ['Passage','Describe the visible floor passage in this image in one brief English phrase of at most 12 words. State its open continuation, or the object blocking or ending it. Inspect the connected floor, not just empty foreground. Objects beside the passage are not blockers. Do not infer hidden routes or safety. If not assessable, say Unclear.']
]

def main():
    TARGET.mkdir(exist_ok=False)
    source=(ROOT/'evaluation/run_scene_compact_v2.py').read_text(encoding='utf-8')
    source=source.replace('scene_compact_v2_20261016','scene_compact_v3_20261016')
    start=source.index('                        reply=model.chat(')
    end=source.index('                        ended=time.perf_counter()',start)
    source=source[:start]+'''                        calls=[]
                        for field,query in freeze['queries']:
                            tick=time.perf_counter()
                            reply=model.chat([{'role':'user','content':[
                                {'type':'image_url','image_url':{'url':uri}},
                                {'type':'text','text':query}]}],SamplingParams(**freeze['sampling']))
                            calls.append(dict(field=field,response=reply.text,finish_reason=reply.finish_reason,
                                generated_tokens=len(reply.token_ids),prompt_tokens=reply.prompt_tokens,
                                inference_ms=(time.perf_counter()-tick)*1000))
''' +source[end:]
    source=source.replace("response=reply.text,finish_reason=reply.finish_reason,\n                            generated_tokens=len(reply.token_ids),prompt_tokens=reply.prompt_tokens,", "response='\\n'.join(c['field']+': '+c['response'] for c in calls),\n                            finish_reason='stop' if all(c['finish_reason']=='stop' for c in calls) else 'length',\n                            raw_calls=calls,generated_tokens=sum(c['generated_tokens'] for c in calls),\n                            prompt_tokens=sum(c['prompt_tokens'] for c in calls),")
    source=source.replace('자유설명1회','짧은설명2회').replace('기존 속도형3항목 호출 미포함.','기존 속도형3항목 호출 미포함. Scene/Passage 별도 질의2회.')
    runner=ROOT/'evaluation/run_scene_compact_v3.py';runner.write_text(source,encoding='utf-8')
    freeze=json.loads((ROOT/'data/scene_compact_v2_20261016/freeze.json').read_text(encoding='utf-8'))
    freeze.update(created_at=datetime.now(timezone.utc).isoformat(),queries=QUERIES,prompt='\n\n'.join(f'[{f}]\n{q}' for f,q in QUERIES),
        sampling=dict(max_tokens=64,temperature=0,top_k=-1,seed=1,reuse_context=False,stop=['\n','\r','.']),
        source_sha256={str(runner.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(runner.read_bytes()).hexdigest(),
                       'src/fast_state.py':hashlib.sha256((ROOT/'src/fast_state.py').read_bytes()).hexdigest()},
        rejected_predecessor='data/scene_compact_v2_20261016/freeze.json',max_words_per_field=None,requested_words_per_field=12,
        note='짧은 독립 질의2회. 같은 입력/시각캐시 재사용. 첫 줄바꿈/마침표에서 생성 종료. 길이 문법 강제/생성후요약 없음. 항목명은 프로그램이 표시하고 raw_calls에 원문 보존.')
    (TARGET/'freeze.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (TARGET/'prompt.txt').write_text(freeze['prompt']+'\n',encoding='utf-8')
if __name__=='__main__':main()
