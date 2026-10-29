"""현재 최상 속도형을 보존하고 확정110장의 장면 설명 시험 조건을 동결한다."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fast_queries import query_settings, query_policy

PROMPT = """Describe the visible warehouse scene using only evidence in this image.

Focus on:
- Where visible people and transport equipment are located.
- How objects are positioned relative to the visible floor passage.
- What interrupts the passage, or where an open passage continues.

Rules:
- Describe only clearly visible objects. Do not infer hidden people or objects.
- Wheels alone do not prove that an object is transport equipment.
- If the object type is unclear, use a general term such as "object" or "frame".
- Do not infer motion, intent, distance, physical clearance, or safety.
- Do not invent a passage behind an object.
- If the passage cannot be assessed from the image, state that briefly.

Write your answer in Korean. Return exactly two lines, with one or two sentences per line:
장면: <main visible objects and their positions>
통로: <visible passage layout and the objects affecting it>
Do not include a preamble or repeat these instructions."""

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def main():
    target = ROOT/'data/scene_analysis_20261016'
    target.mkdir(exist_ok=False)
    baseline = target/'saved_best_path512_v2'
    baseline.mkdir()
    selection = json.loads((ROOT/'data/pathonly_20261016/selection.json').read_text(encoding='utf-8'))
    files = ['src/fast_queries.py', 'src/path_selected.py', 'src/prompt512.py',
             'src/fast_state.py', 'src/path_queries.py', 'src/refined_state.py',
             'scripts/run_video_fast.sh', 'scripts/run_video_vlm.sh', 'scripts/run_video_vlm.py',
             'data/pathonly_20261016/selection.json', 'results/pathonly_20261016/summary.json']
    hashes = {}
    for name in files:
        dest = baseline/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, dest)
        hashes[name] = sha(dest)
    saved = dict(mode='path512_v2', image_edge=512, queries=query_settings('path512_v2'),
                 policy=query_policy('path512_v2'), source_sha256=hashes,
                 model='models/qwen3vl2b_int4_awq_128', sampling=dict(max_tokens=8,temperature=0,top_k=-1,seed=1,reuse_context=False),
                 results='results/pathonly_20261016/summary.json')
    save(baseline/'config.json', saved)
    (baseline/'prompts.txt').write_text('\n\n'.join(f'[{f}]\n{p}' for f,p,_ in saved['queries'])+
        '\n\n[output policy]\n'+json.dumps(saved['policy'],ensure_ascii=False,indent=2)+'\n', encoding='utf-8')
    (target/'prompt.txt').write_text(PROMPT+'\n', encoding='utf-8')
    source = ['evaluation/run_scene_analysis.py', 'src/fast_state.py']
    freeze = dict(created_at=datetime.now(timezone.utc).isoformat(), confirmed_only=True,
        datasets=selection['datasets'], image_edge=512, preprocessing='opencv_area', prompt=PROMPT,
        output_language='Korean', prompt_language='English', model=saved['model'],
        sampling=dict(max_tokens=384,temperature=0,top_k=-1,seed=1,reuse_context=False),
        logit_bias={}, guided_decoding=None, prior_states_provided_to_model=False,
        speed_threshold=None, repetitions=1, source_sha256={f:sha(ROOT/f) for f in source},
        note='자유 설명의 정답은 생성하지 않음. 확정3항목 정답은 표시만 하고 모델 입력으로 전달하지 않음.')
    save(target/'freeze.json',freeze)
    print(json.dumps({'saved_best':str(baseline),'freeze':str(target/'freeze.json')},ensure_ascii=False))

if __name__ == '__main__':
    main()
