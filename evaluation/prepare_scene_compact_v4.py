"""첫 토큰 조기 종료가 발생한 줄바꿈 정지 조건을 제외한 시험 조건이다."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
target=ROOT/'data/scene_compact_v4_20261016';target.mkdir(exist_ok=False)
source=(ROOT/'evaluation/run_scene_compact_v3.py').read_text(encoding='utf-8').replace('scene_compact_v3_20261016','scene_compact_v4_20261016')
runner=ROOT/'evaluation/run_scene_compact_v4.py';runner.write_text(source,encoding='utf-8')
freeze=json.loads((ROOT/'data/scene_compact_v3_20261016/freeze.json').read_text(encoding='utf-8'))
freeze['created_at']=datetime.now(timezone.utc).isoformat()
freeze['sampling']['stop']=['.']
freeze['source_sha256']={'evaluation/run_scene_compact_v4.py':hashlib.sha256(runner.read_bytes()).hexdigest(),
                       'src/fast_state.py':hashlib.sha256((ROOT/'src/fast_state.py').read_bytes()).hexdigest()}
freeze['note']='짧은 독립 질의2회. 같은 입력/시각캐시 재사용. 첫 마침표에서 생성 종료. 단어 수 문법 강제/생성후요약 없음. 항목명은 프로그램 표시, raw_calls에 원문 보존.'
freeze['rejected_predecessor']='data/scene_compact_v3_20261016/freeze.json'
(target/'freeze.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(target/'prompt.txt').write_text(freeze['prompt']+'\n',encoding='utf-8')
