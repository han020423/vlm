"""미확정 자료를 제외하고 최신 사용자 정답과 고정 경로 후보를 동결한다."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.pathonly_candidates import candidates
plan=json.loads((ROOT/'data/state_confirmed_20261016/plan.json').read_text(encoding='utf-8'))
assert not plan['new_provisional_annotations_allowed'] and set(plan['active_datasets'])=={'old50','dev60'}
sources=['evaluation/pathonly_candidates.py','evaluation/explore_pathonly.py','src/fast_queries.py','src/prompt512.py','src/fast_state.py']
freeze=dict(created_at=datetime.now(timezone.utc).isoformat(),confirmed_only=True,image_edge=512,
            datasets=plan['active_datasets'],candidates=candidates(),
            source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in sources},
            selection_rule='각 집합에서 기존 대비 오차단과차단누락을 모두 늘리지 않는 경로 질문을 우선한다.110장 개발용 선택이며 독립 검증 아님.')
p=ROOT/'data/pathonly_20261016/explore_freeze.json';p.parent.mkdir(parents=True,exist_ok=True)
p.write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('최신 확정50+60장 및 경로8후보 동결 완료')
