"""해상도 후보의 정확도와 양성 검출·음성 오탐을 개발 집합에서만 채점한다."""
import json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    folder=ROOT/'results/state_resolution_20261016/explore'
    doc=json.loads((folder/'predictions.json').read_text(encoding='utf-8'))
    anns={k:json.loads((ROOT/p).read_text(encoding='utf-8')) for k,p in {
        'old50':'data/evaluation50_states_confirmed_20261014/annotations.json',
        'dev60':'data/video_binary_holdout_20261015/annotations_user_review_20261016.json'}.items()}
    results={}
    for mode in ('path_binary_v1','state_refined_v1'):
        for edge in (640,768):
            key=mode+'_e'+str(edge);results[key]={}
            for dataset,ann in anns.items():
                rows=[r for r in doc['predictions'] if r['dataset']==dataset and r['mode']==mode and r['image_edge']==edge]
                assert len(rows)==len(ann['images'])
                result={}
                for field in ('people','equipment','path'):
                    positive='blocked_suspected' if field=='path' else 'present'
                    negative='clear' if field=='path' else 'not_observed'
                    tp=fp=correct=0;wrong=[]
                    for row,ref in zip(rows,ann['images']):
                        assert row['image_number']==ref['number'] and row['image_sha256']==ref['image_sha256']
                        got=row['states'][field];expected=ref['expected_states'][field]
                        correct+=got==expected;tp+=got==expected==positive;fp+=got==positive and expected==negative
                        if got!=expected:wrong.append(ref['number'])
                    result[field]=dict(correct=correct,count=len(rows),accuracy=correct/len(rows),tp=tp,fp=fp,
                        positive_total=sum(r['expected_states'][field]==positive for r in ann['images']),
                        negative_total=sum(r['expected_states'][field]==negative for r in ann['images']),wrong=wrong)
                result['inference_mean_ms_exploration_only']=statistics.mean(r['inference_ms'] for r in rows)
                results[key][dataset]=result
                print(key,dataset,' '.join(f"{f} {result[f]['correct']}/{len(rows)} TP {result[f]['tp']}/{result[f]['positive_total']} FP {result[f]['fp']}/{result[f]['negative_total']}" for f in ('people','equipment','path')))
    (folder/'candidate_scores.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
