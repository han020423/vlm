"""사용자 확정 개발110장의 고정 표현·보정 후보를 채점한다."""
import argparse,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('calibration','balance'),default='calibration')
    args=parser.parse_args()
    directory=ROOT/'results/state_refine_20261016'/args.stage
    doc=json.loads((directory/'predictions.json').read_text(encoding='utf-8'))
    annotations={k:json.loads((ROOT/p).read_text(encoding='utf-8')) for k,p in {
        'old50':'data/evaluation50_states_confirmed_20261014/annotations.json',
        'dev60':'data/video_binary_holdout_20261015/annotations_user_review_20261016.json'}.items()}
    results={}
    for field,name,*_ in doc['settings']:
        result={}
        for dataset,ann in annotations.items():
            rows=[r for r in doc['predictions'] if r['dataset']==dataset]
            assert len(rows)==len(ann['images'])
            positive='present' if field=='equipment' else 'blocked_suspected'
            negative='not_observed' if field=='equipment' else 'clear'
            correct=tp=fp=unknown=0;wrong=[];states={}
            for ref,row in zip(ann['images'],rows):
                assert ref['number']==row['image_number'] and ref['image_sha256']==row['image_sha256']
                prediction=next(c['state'] for c in row['calls'] if c['candidate']==name)
                expected=ref['expected_states'][field];states[ref['number']]=prediction
                correct+=prediction==expected;tp+=prediction==expected==positive
                fp+=expected==negative and prediction==positive;unknown+=prediction=='unknown'
                if prediction!=expected:wrong.append(ref['number'])
            result[dataset]=dict(correct=correct,count=len(rows),tp=tp,
                positive_total=sum(r['expected_states'][field]==positive for r in ann['images']),fp=fp,
                negative_total=sum(r['expected_states'][field]==negative for r in ann['images']),unknown=unknown,wrong=wrong,states=states)
        results[name]=dict(field=field,datasets=result)
        print(name,' '.join(f"{d}: {s['correct']}/{s['count']} TP {s['tp']}/{s['positive_total']} FP {s['fp']}/{s['negative_total']} unknown={s['unknown']}" for d,s in result.items()))
    (directory/'candidate_scores.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
