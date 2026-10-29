"""없음 예시 편향 없이 장면별 핵심 관찰을 짧은 두 줄로 요청한다."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
target=ROOT/'data/scene_compact_v6_20261016';target.mkdir(exist_ok=False)
source=(ROOT/'evaluation/run_scene_compact_v2.py').read_text(encoding='utf-8').replace('scene_compact_v2_20261016','scene_compact_v6_20261016')
runner=ROOT/'evaluation/run_scene_compact_v6.py';runner.write_text(source,encoding='utf-8')
freeze=json.loads((ROOT/'data/scene_compact_v2_20261016/freeze.json').read_text(encoding='utf-8'))
freeze['created_at']=datetime.now(timezone.utc).isoformat()
freeze['prompt']='''Describe only what matters for the visible floor passage in this image.
Give two brief English lines, no more than 30 words in total:
Scene: <main visible people or transport equipment and their positions>
Passage: <open floor connection or visible blocker and its location>
Use only visible evidence. Do not infer motion, hidden routes, or safety.
Ignore lighting, ceiling, signs and unrelated background. Do not repeat details.'''
freeze['sampling']=dict(max_tokens=128,temperature=0,top_k=-1,seed=1,reuse_context=False)
freeze['source_sha256']={'evaluation/run_scene_compact_v6.py':hashlib.sha256(runner.read_bytes()).hexdigest(),
                       'src/fast_state.py':hashlib.sha256((ROOT/'src/fast_state.py').read_bytes()).hexdigest()}
freeze['note']='핵심 관찰 두 줄·전체30단어 이내 요청. 강제문법/stop문자열/보정/생성후요약 없음.128토큰 상한 도달 시 명시. 출력 전체가 모델 실제 원문.'
freeze['rejected_predecessor']='data/scene_compact_v5_20261016/freeze.json'
freeze['max_words_per_field']=None
(target/'freeze.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(target/'prompt.txt').write_text(freeze['prompt']+'\n',encoding='utf-8')
