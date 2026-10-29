"""선택한 큰 입력 후보만 확정50장·60장에서 새 프로세스로 최종 실측한다."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/state_resolution_20261016/confirmed'


def main():
    freeze=json.loads((ROOT/'data/state_confirmed_20261016/selection_freeze.json').read_text(encoding='utf-8'))
    assert freeze['confirmed_only'] and set(freeze['datasets'])=={'old50','dev60'}
    OUT.mkdir(parents=True,exist_ok=False)
    doc=dict(started_at=datetime.now(timezone.utc).isoformat(),runs=[],completed=False)
    def save():(OUT/'suite.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    save()
    for dataset in ('old50','dev60'):
        output=OUT/dataset/'selected'
        subprocess.run([sys.executable,'evaluation/run_resolution_state.py','--dataset',dataset,'--condition','selected',
                        '--output-dir',str(output)],cwd=ROOT,check=True)
        doc['runs'].append(str(output.relative_to(ROOT)));save()
    doc.update(completed=True,completed_at=datetime.now(timezone.utc).isoformat());save()
    print('CONFIRMED SELECTION COMPLETE',flush=True)


if __name__=='__main__':main()
