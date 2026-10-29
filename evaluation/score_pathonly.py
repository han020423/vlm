"""경로 후보별 오차단·누락을 최신 사용자 정답으로 계산한다."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ROUND='explore3' if '--round3' in sys.argv else 'explore2' if '--round2' in sys.argv else 'explore'
OUT=ROOT/'results/pathonly_20261016'/ROUND

def main():
    freeze=json.loads((ROOT/'data/pathonly_20261016'/f'{ROUND}_freeze.json').read_text(encoding='utf-8'))
    doc=json.loads((OUT/'predictions.json').read_text(encoding='utf-8'))
    summary={}
    for name,prompt,labels in doc['candidates']:
        groups={}
        for d,v in freeze['datasets'].items():
            refs={r['number']:r for r in json.loads((ROOT/v['annotations']).read_text(encoding='utf-8'))['images']}
            rows=[r for r in doc['predictions'] if r['dataset']==d]
            assert len(rows)==len(refs)
            fp=[];miss=[];correct=0
            for row in rows:
                ref=refs[row['image_number']];assert row['image_sha256']==ref['image_sha256']
                actual=next(c['state'] for c in row['calls'] if c['candidate']==name);truth=ref['expected_states']['path']
                correct+=actual==truth
                if truth=='clear' and actual=='blocked_suspected':fp.append(row['image_number'])
                if truth=='blocked_suspected' and actual!='blocked_suspected':miss.append(row['image_number'])
            groups[d]=dict(correct=correct,count=len(refs),false_blocked=fp,missed_blocked=miss)
        summary[name]=groups
    baseline=summary.get('baseline') or json.loads((ROOT/'results/pathonly_20261016/explore/scores.json').read_text(encoding='utf-8'))['candidates']['baseline']
    eligible=[name for name,g in summary.items() if name!='baseline' and all(len(v['false_blocked'])<=len(baseline[d]['false_blocked']) and len(v['missed_blocked'])<=len(baseline[d]['missed_blocked']) for d,v in g.items())]
    eligible.sort(key=lambda name:sum(v['correct'] for v in summary[name].values()),reverse=True)
    result=dict(candidates=summary,non_regression_eligible=eligible,timing_is_exploration_only=True)
    (OUT/'scores.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for name,g in summary.items():print(name,' | '.join(f"{d}: {v['correct']}/{v['count']}, FP {len(v['false_blocked'])}, MISS {len(v['missed_blocked'])}" for d,v in g.items()))
    print('ELIGIBLE',eligible)
if __name__=='__main__':main()
