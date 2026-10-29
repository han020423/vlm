"""최종 비교 소스를 백업·검산 후 설치하고 최신 정답 목록을 동기화한다."""
import json,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];STAGE=ROOT/'.cache/pathonly_final_deploy_20261016'
freeze=json.loads((STAGE/'data/pathonly_20261016/selection.json').read_text(encoding='utf-8'));record={}
files=dict(freeze['source_sha256'])
for name in ('data/pathonly_20261016/selection.json','data/state_confirmed_20261016/plan.json'):files[name]=hashlib.sha256((STAGE/name).read_bytes()).hexdigest()
for name,digest in files.items():
    src=STAGE/name;dst=ROOT/name;assert hashlib.sha256(src.read_bytes()).hexdigest()==digest
    old=hashlib.sha256(dst.read_bytes()).hexdigest() if dst.exists() else None
    if old:
        backup=ROOT/'.cache/pathonly_install_backup'/old/name;backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(dst,backup)
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);record[name]=dict(before=old,after=digest)
out=ROOT/'results/pathonly_20261016';out.mkdir(exist_ok=True)
(out/'deployment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('최신 확정 정답·최종 경로 비교 코드 설치 완료')
