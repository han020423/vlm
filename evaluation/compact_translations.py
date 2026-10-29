"""간략 응답의 수동 한국어 번역을 원문 해시에 연결한다."""
import argparse
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/scene_compact_v3_20261016'
DRAFT=ROOT/'.cache/compact_v3_translation'

def rows():
    if (OUT/'results.json').exists():
        return json.loads((OUT/'results.json').read_text(encoding='utf-8'))['predictions']
    result=[]
    log=ROOT/'.cache/scene_compact_v3_20261016.log'
    if not log.exists():return result
    for line in log.read_text(encoding='utf-8').splitlines():
        if line.startswith('SCENE '):
            try:result.append(json.loads(line[line.index('{'):]))
            except json.JSONDecodeError:pass
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=1);p.add_argument('--end',type=int,default=30)
    p.add_argument('--dataset',default='old50');p.add_argument('--build',action='store_true');args=p.parse_args()
    results=rows();print('Rows:',len(results))
    if not args.build:
        for r in results:
            if r['dataset']==args.dataset and args.start<=r['image_number']<=args.end:
                print(f'\n{r["dataset"]}:{r["image_number"]} {r.get("finish_reason")} {r.get("pipeline_ms",0):.0f}ms\n{r.get("response",r.get("error"))}')
        return
    assert len(results)==110
    draft={}
    for path in sorted(DRAFT.glob('*.json')):
        batch=json.loads(path.read_text(encoding='utf-8'));assert not set(draft)&set(batch);draft.update(batch)
    items={}
    for r in results:
        key=f'{r["dataset"]}:{r["image_number"]}'
        assert r['success'] and key in draft,key
        items[key]=dict(source_sha256=hashlib.sha256(r['response'].encode()).hexdigest(),text=draft[key])
    result=dict(translator='assistant',is_model_output=False,note='원문 의미를 한국어로 번역. 오판이나 어색한 표현을 정답에 맞춰 고치지 않음.',items=items)
    (OUT/'translations_ko.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Translated',len(items))
if __name__=='__main__':main()
