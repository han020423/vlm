"""512px 최종 기본값을 백업·해시 기록과 함께 설치한다."""
from datetime import datetime,timezone
import hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
STAGE=ROOT/'.cache/prompt512_release_20261016'
release=json.loads((STAGE/'release.json').read_text(encoding='utf-8'))
suite=json.loads((ROOT/'results/prompt512_20261016/suite.json').read_text(encoding='utf-8'))
assert suite['completed'] and len(suite['runs'])==16
assert release['image_edge']==512 and release['mode'] in ('path_binary_v1','prompt512_equipment_v1','prompt512_path_v1','prompt512_both_v1')
record={'published_at':datetime.now(timezone.utc).isoformat(),**release,'files':{}}
for name,digest in release['source_sha256'].items():
    src=STAGE/name;dst=ROOT/name
    assert hashlib.sha256(src.read_bytes()).hexdigest()==digest
    old=hashlib.sha256(dst.read_bytes()).hexdigest() if dst.exists() else None
    if old:
        backup=ROOT/'.cache/prompt512_publication_backup_20261016'/old/name
        backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(dst,backup)
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    if dst.suffix=='.sh':dst.chmod(0o755)
    record['files'][name]=dict(before=old,after=digest)
(ROOT/'results/prompt512_20261016/publication.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(record,ensure_ascii=False))
