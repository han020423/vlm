"""채택한512px 경로 설정을 기존 파일 백업 후 설치한다."""
import json,hashlib,shutil
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];STAGE=ROOT/'.cache/pathonly_release_20261016'
release=json.loads((STAGE/'release.json').read_text(encoding='utf-8'));suite=json.loads((ROOT/'results/pathonly_20261016/final/suite.json').read_text(encoding='utf-8'))
assert suite['completed'] and len(suite['runs'])==8 and release['mode']=='path512_v2' and release['image_edge']==512
record=dict(published_at=datetime.now(timezone.utc).isoformat(),**release,files={})
for name,digest in release['source_sha256'].items():
    src=STAGE/name;dst=ROOT/name;assert hashlib.sha256(src.read_bytes()).hexdigest()==digest
    old=hashlib.sha256(dst.read_bytes()).hexdigest() if dst.exists() else None
    if old:
        backup=ROOT/'.cache/pathonly_publication_backup'/old/name;backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(dst,backup)
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    if dst.suffix=='.sh':dst.chmod(0o755)
    record['files'][name]=dict(before=old,after=digest)
(ROOT/'results/pathonly_20261016/publication.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('경로 최종 기본값 설치 완료')
