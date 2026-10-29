"""제안한 프롬프트를 그대로 동결하고 기존 영문 시험과 실행 조건을 맞춘다."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
target = ROOT / 'data/scene_amr_20261016'
target.mkdir(exist_ok=False)
freeze = json.loads((ROOT / 'data/scene_analysis_en_20261016/freeze.json').read_text(encoding='utf-8'))
freeze['created_at'] = datetime.now(timezone.utc).isoformat()
freeze['prompt'] = '''Summarize only the visible floor passage and the objects affecting it.

Report:
- Objects: people, transport equipment, or other objects in or beside the passage.
  State their relation to the passage first; add image-relative position if useful.
- Passage: where a connected open floor passage continues, or what visibly
  interrupts or ends it.

Rules:
- Do not name the place or describe unrelated background.
- Objects beside an open passage are not blockers.
- Empty foreground alone does not establish an onward passage.
- Mention a side opening only when its floor connection is visible.
- Wheels alone do not establish transport equipment.
  Use a general object name when its type is unclear.
- Do not infer hidden objects, motion, intent, distance, robot clearance, or safety.
- If the passage continuation is not visible, say so briefly.
- Do not repeat information or recommend an action.

Answer in English using exactly two lines.
Use one short phrase per line, no more than 35 words total.
Objects: <objects and their relation to the passage>
Passage: <visible continuation or interruption>'''
freeze['paired_with'] = 'data/scene_analysis_en_20261016/freeze.json'
freeze['source_sha256'] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    for name in ('evaluation/run_scene_analysis.py', 'evaluation/run_scene_amr.py', 'src/fast_state.py')}
freeze['note'] = '기존 긴 영문 시험과 같은 384토큰 상한. 35단어는 프롬프트 지시이며 강제 자르기/정규식/점수 보정 없음. 확정110장만 사용. 정답 입력 및 신규 임시정답 없음.'
(target / 'freeze.json').write_text(json.dumps(freeze, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(target / 'prompt.txt').write_text(freeze['prompt'] + '\n', encoding='utf-8')
request = dict(id='amr_preflight_20261016', action='exec',
    command="hostname && nvpmodel -q && pgrep -af 'run_scene|run_video_vlm' || true",
    log='.cache/scene_amr_preflight.log')
(ROOT / '.cache/video_ssh_request.json').write_text(json.dumps(request), encoding='utf-8')
print('AMR prompt frozen; SSH preflight ready')
