"""지시문 복사 실패를 남기고, 예시 문구 없는 직접 질문을 별도 동결한다."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'data/scene_compact_v2_20261016'
PROMPT="""Look at this image. Which people or transport equipment are visible, and where are they? Where does the floor passage continue, or what visibly blocks or ends it?

Give your observations in English, not instructions. Write exactly two lines labeled Scene: and Passage:. Use at most 12 words after each label.
Use short factual phrases. In Scene, name only the main visible person or transport equipment and location. If neither is identifiable, say none visible.
In Passage, describe the connected opening or the blocking object and its location. If not assessable, say unclear.
Ignore ceiling, lighting, signs, floor color, and unrelated inventory.
Workbenches and storage frames are not transport carts merely because of wheels.
Objects beside an open passage do not block it. Empty foreground ending at goods or a wall is insufficient for an open continuation.
Use visible evidence only. Do not infer movement, hidden objects, hidden routes, clearance, or safety. Do not copy the question or repeat phrases."""

def main():
    TARGET.mkdir(exist_ok=False)
    source=(ROOT/'evaluation/run_scene_analysis.py').read_text(encoding='utf-8')
    source=source.replace("OUT=ROOT/'results/scene_analysis_20261016'", "OUT=ROOT/('results/scene_compact_v2_20261016_pilot' if '--pilot' in sys.argv else 'results/scene_compact_v2_20261016')")
    source=source.replace("FREEZE=ROOT/'data/scene_analysis_20261016/freeze.json'", "FREEZE=ROOT/'data/scene_compact_v2_20261016/freeze.json'")
    source=source.replace("for ref in ann['images']:", "for ref in (ann['images'][:6] if '--pilot' in sys.argv else ann['images']):")
    runner=ROOT/'evaluation/run_scene_compact_v2.py';runner.write_text(source,encoding='utf-8')
    freeze=json.loads((ROOT/'data/scene_compact_20261016/freeze.json').read_text(encoding='utf-8'))
    freeze.update(created_at=datetime.now(timezone.utc).isoformat(),prompt=PROMPT,
        source_sha256={str(runner.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(runner.read_bytes()).hexdigest(),
                       'src/fast_state.py':hashlib.sha256((ROOT/'src/fast_state.py').read_bytes()).hexdigest()},
        rejected_predecessor='data/scene_compact_20261016/freeze.json',pilot='각 세트 처음6장씩 형식·복사 실패 점검 후 전체 실행')
    (TARGET/'freeze.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (TARGET/'prompt.txt').write_text(PROMPT+'\n',encoding='utf-8')
if __name__=='__main__':main()
