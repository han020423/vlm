"""경로 질문 선택 후 기존·개선3항목 파이프라인을 새 프로세스2회씩 측정한다."""
import argparse,json,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import evaluation.run_prompt512 as runner
runner.FREEZE=ROOT/'data/pathonly_20261016/selection.json'
runner.OUT=ROOT/'results/pathonly_20261016/final'

def main():
    freeze=json.loads(runner.FREEZE.read_text(encoding='utf-8'));runner.PROFILES=freeze['profiles']
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=('old50','dev60'))
    parser.add_argument('--profile',choices=tuple(runner.PROFILES))
    parser.add_argument('--repeat',type=int,default=1)
    args=parser.parse_args()
    if args.dataset:
        assert args.profile;runner.run(args.dataset,args.profile,args.repeat);return
    suite=dict(completed=False,started_at=datetime.now(timezone.utc).isoformat(),runs=[],freeze=freeze)
    runner.save(runner.OUT/'suite.json',suite)
    for repeat in (1,2):
        profiles=list(runner.PROFILES) if repeat==1 else list(reversed(runner.PROFILES))
        datasets=('old50','dev60') if repeat==1 else ('dev60','old50')
        for d in datasets:
            for p in profiles:
                subprocess.run([sys.executable,__file__,'--dataset',d,'--profile',p,'--repeat',str(repeat)],check=True,cwd=ROOT)
                suite['runs'].append(dict(dataset=d,profile=p,repeat=repeat));runner.save(runner.OUT/'suite.json',suite)
    suite.update(completed=True,completed_at=datetime.now(timezone.utc).isoformat());runner.save(runner.OUT/'suite.json',suite)
if __name__=='__main__':main()
