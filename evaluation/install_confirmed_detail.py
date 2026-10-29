"""확정 사진 비교용 항목별 입력 지원을 기존 소스의 해시 백업과 함께 설치한다."""
import hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    freeze=json.loads((ROOT/'data/state_confirmed_20261016/selection_freeze.json').read_text(encoding='utf-8'))
    record=[]
    for name in ('src/fast_queries.py','src/fast_state.py','src/refined_state.py','scripts/run_video_vlm.py','evaluation/test_state_refinement.py'):
        target=ROOT/name;source=ROOT/'.cache/refine_detail_deploy_20261016'/Path(name).name
        assert sha(source)==freeze['source_sha256'][name]
        before=sha(target);backup=ROOT/'.cache/refine_detail_deploy_20261016/backups'/f'{Path(name).name}.{before}'
        backup.parent.mkdir(parents=True,exist_ok=True)
        if backup.exists():assert sha(backup)==before
        else:shutil.copy2(target,backup)
        shutil.copy2(source,target)
        record.append(dict(file=name,previous_sha256=before,current_sha256=sha(target),backup=str(backup)))
    for name,digest in freeze['source_sha256'].items():assert sha(ROOT/name)==digest,name
    out=ROOT/'results/state_confirmed_20261016';out.mkdir(parents=True,exist_ok=True)
    (out/'deployment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('DETAIL MODE INSTALLED; default launcher unchanged',flush=True)


if __name__=='__main__':main()
