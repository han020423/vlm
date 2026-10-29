"""위치·통로 근거만 생성하도록 짧은 프롬프트와 출력 형식을 동결한다."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'data/scene_compact_20261016'
PROMPT="""Inspect this image for information relevant to the visible floor passage.
Answer in English with exactly two short lines. Use at most 12 words after each label.

Scene: visible people or identifiable transport equipment, with their locations; otherwise none visible.
Passage: the visible open continuation OR the object interrupting it, with location.

Use brief factual phrases, not a general image description.
Mention only the main relevant person or equipment, not an inventory.
Wheels alone do not identify transport equipment; workbenches and storage frames are not carts.
For Passage, inspect the connected floor beyond the foreground. Objects beside an open passage do not block it. A floor patch ending at stored goods or a wall is not an open continuation. If not assessable, say unclear.
Omit floor color, lighting, ceiling, signs, and background details unless they directly explain an obstruction.
Do not infer hidden objects, hidden routes, movement, intent, physical clearance, or safety.
Do not repeat information. No introduction or extra lines."""
# 줄당 최대12단어를 디코딩 단계에서 제한한다. 완성된 출력을 잘라내지 않는다.
WORD="[A-Za-z0-9][A-Za-z0-9,;:'()/.-]*"
REGEX='Scene: '+WORD+'( '+WORD+'){0,11}\\nPassage: '+WORD+'( '+WORD+'){0,11}'

def main():
    TARGET.mkdir(exist_ok=False)
    old=json.loads((ROOT/'data/scene_analysis_en_20261016/freeze.json').read_text(encoding='utf-8'))
    files=['evaluation/run_scene_analysis.py','evaluation/run_scene_compact.py','src/fast_state.py']
    freeze=dict(created_at=datetime.now(timezone.utc).isoformat(),confirmed_only=True,datasets=old['datasets'],
        image_edge=512,preprocessing='opencv_area',prompt=PROMPT,output_language='English',prompt_language='English',
        model=old['model'],sampling=dict(max_tokens=128,temperature=0,top_k=-1,seed=1,reuse_context=False,
                                       guided_decoding=['regex',REGEX]),
        logit_bias={},prior_states_provided_to_model=False,speed_threshold=None,repetitions=1,
        source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},
        baseline='results/scene_analysis_en_20261016/results.json',max_words_per_field=12,
        note='사람 확정110장만 사용. 프롬프트+출력 길이/형식 제약의 결합 변경. 정답·기존 판정을 입력에 전달하지 않음. 생성 후 요약/자르기 없음.')
    (TARGET/'freeze.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (TARGET/'prompt.txt').write_text(PROMPT+'\n',encoding='utf-8')
    print(REGEX)
if __name__=='__main__':
    main()
