"""추가 후보의 내용과 최신 확정 정답을 실행 전에 동결한다."""
from datetime import datetime,timezone
import json,hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.pathonly_candidates2 import candidates
p=ROOT/'data/pathonly_20261016/explore_freeze.json';freeze=json.loads(p.read_text(encoding='utf-8'))
freeze.update(created_at=datetime.now(timezone.utc).isoformat(),candidates=candidates(),round=2)
for name in ('evaluation/pathonly_candidates2.py','evaluation/explore_pathonly2.py'):
    freeze['source_sha256'][name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
(p.parent/'explore2_freeze.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
