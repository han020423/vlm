"""경로 보정값 후보와 확정 정답을 실행 전에 기록한다."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.explore_pathonly3 import settings
freeze=json.loads((ROOT/'data/pathonly_20261016/explore2_freeze.json').read_text(encoding='utf-8'))
freeze.update(created_at=datetime.now(timezone.utc).isoformat(),settings=settings(),candidates=[(n,p,l) for n,p,l,b in settings()],round=3)
name='evaluation/explore_pathonly3.py';freeze['source_sha256'][name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
(ROOT/'data/pathonly_20261016/explore3_freeze.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
