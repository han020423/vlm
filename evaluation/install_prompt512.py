"""검증된 실험 코드를 백업 후 설치한다. 실제 데모 기본값은 별도 결정한다."""
import hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
STAGE=ROOT/'.cache/prompt512_deploy_20261016'
freeze=json.loads((STAGE/'data/prompt512_20261016/freeze.json').read_text(encoding='utf-8'))
record={}
for name,digest in freeze['source_sha256'].items():
    src=STAGE/name;dst=ROOT/name
    assert hashlib.sha256(src.read_bytes()).hexdigest()==digest
    if dst.exists():
        old=hashlib.sha256(dst.read_bytes()).hexdigest()
        backup=ROOT/'.cache/prompt512_backup_20261016'/old/name
        backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(dst,backup)
        record[name]={'before':old,'after':digest,'backup':str(backup)}
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
dst=ROOT/'data/prompt512_20261016/freeze.json';dst.parent.mkdir(parents=True,exist_ok=True)
shutil.copy2(STAGE/'data/prompt512_20261016/freeze.json',dst)
out=ROOT/'results/prompt512_20261016';out.mkdir(parents=True,exist_ok=True)
(out/'deployment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print('실험 설치 완료. 네 조건 모두512px, 출력 보정 없음.')
