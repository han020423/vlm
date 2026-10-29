"""사용자 확정 개발 집합에서만 후보별 오탐·누락을 집계한다."""
import hashlib,json,re
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.refine_candidates import EQUIPMENT,PATH

def main():
    source=ROOT/'results/state_refine_20261016/explore/predictions.json'
    annotations={k:json.loads(p.read_text(encoding='utf-8')) for k,p in {
        'old50':ROOT/'data/evaluation50_states_confirmed_20261014/annotations.json',
        'dev60':ROOT/'data/video_binary_holdout_20261015/annotations_user_review_20261016.json'}.items()}
    if source.exists():
        doc=json.loads(source.read_text(encoding='utf-8'))
    else:
        # SSH가 끊겨도 실제 실행의 저장 콘솔로 후보 집계는 진행할 수 있다. 원문 JSON을 대체했다고 표시하지 않는다.
        logpath=ROOT/'.cache/refine_explore_20261016.log'
        log=logpath.read_text(encoding='utf-8',errors='replace')
        assert 'EXPLORE COMPLETE' in log
        rows=[]
        for match in re.finditer(r'^EXPLORE (old50|dev60) #(\d+) (.*)$',log,re.M):
            dataset,number,values=match.group(1),int(match.group(2)),dict(p.split('=',1) for p in match.group(3).split())
            ref=next(r for r in annotations[dataset]['images'] if r['number']==number)
            calls=[dict(field=field,candidate=name,state=values[name]) for field,cs in [('equipment',EQUIPMENT),('path',PATH)] for name in cs]
            rows.append(dict(dataset=dataset,image_number=number,image_sha256=ref['image_sha256'],calls=calls))
        assert len(rows)==110 and len({(r['dataset'],r['image_number']) for r in rows})==110
        doc=dict(predictions=rows,source='captured_actual_run_console_not_raw_response_json',
            log_sha256=hashlib.sha256(logpath.read_bytes()).hexdigest())
        source.parent.mkdir(parents=True,exist_ok=True)
        (source.parent/'console_candidate_states.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    results={}
    for field,candidates in [('equipment',EQUIPMENT),('path',PATH)]:
        results[field]={}
        for name in candidates:
            result={}
            for dataset,ann in annotations.items():
                rows=[r for r in doc['predictions'] if r['dataset']==dataset]
                assert len(rows)==len(ann['images'])
                tp=fp=tn=fn=correct=unknown=0;wrong=[]
                positive='present' if field=='equipment' else 'blocked_suspected'
                negative='not_observed' if field=='equipment' else 'clear'
                for ref,row in zip(ann['images'],rows):
                    assert ref['number']==row['image_number'] and ref['image_sha256']==row['image_sha256']
                    predicted=next(c['state'] for c in row['calls'] if c['field']==field and c['candidate']==name)
                    actual=ref['expected_states'][field]
                    correct+=actual==predicted;tp+=actual==predicted==positive;fp+=actual==negative and predicted==positive
                    tn+=actual==predicted==negative;fn+=actual==positive and predicted!=positive;unknown+=predicted=='unknown'
                    if actual!=predicted:wrong.append(ref['number'])
                p=sum(r['expected_states'][field]==positive for r in ann['images'])
                n=sum(r['expected_states'][field]==negative for r in ann['images'])
                result[dataset]=dict(correct=correct,count=len(rows),accuracy=correct/len(rows),tp=tp,fp=fp,tn=tn,fn=fn,
                    positive_total=p,negative_total=n,recall=tp/p if p else None,fpr=fp/n if n else None,unknown=unknown,wrong=wrong)
            results[field][name]=result
    (source.parent/'candidate_scores.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for field,candidates in results.items():
        for name,data in candidates.items():
            print(field,name,' '.join(f"{k}: {v['correct']}/{v['count']} TP {v['tp']}/{v['positive_total']} FP {v['fp']}/{v['negative_total']} unknown={v['unknown']}" for k,v in data.items()))
    return 0
if __name__=='__main__':raise SystemExit(main())
