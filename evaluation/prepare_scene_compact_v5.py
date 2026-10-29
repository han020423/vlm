"""현재 실행기의 stop 문자열 조기 종료를 제외한 두 질의 조건을 동결한다."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
target=ROOT/'data/scene_compact_v5_20261016';target.mkdir(exist_ok=False)
source=(ROOT/'evaluation/run_scene_compact_v4.py').read_text(encoding='utf-8').replace('scene_compact_v4_20261016','scene_compact_v5_20261016')
runner=ROOT/'evaluation/run_scene_compact_v5.py';runner.write_text(source,encoding='utf-8')
freeze=json.loads((ROOT/'data/scene_compact_v4_20261016/freeze.json').read_text(encoding='utf-8'))
freeze['created_at']=datetime.now(timezone.utc).isoformat()
freeze['sampling'].pop('stop')
freeze['source_sha256']={'evaluation/run_scene_compact_v5.py':hashlib.sha256(runner.read_bytes()).hexdigest(),
                       'src/fast_state.py':hashlib.sha256((ROOT/'src/fast_state.py').read_bytes()).hexdigest()}
freeze['note']='짧은 독립 질의2회. 같은 입력/시각캐시 재사용. 강제문법/stop문자열/생성후요약 없음. 각 질의64토큰 상한, 도달 시 명시. 항목명은 프로그램 표시, raw_calls에 원문 보존.'
freeze['rejected_predecessor']='data/scene_compact_v4_20261016/freeze.json'
(target/'freeze.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(target/'prompt.txt').write_text(freeze['prompt']+'\n',encoding='utf-8')
