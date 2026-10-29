"""영문 대조 실험은 출력 언어와 필드 이름만 변경하고 별도로 동결한다."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'data/scene_analysis_20261016/freeze.json'
target=ROOT/'data/scene_analysis_en_20261016'
target.mkdir(exist_ok=False)
freeze=json.loads(source.read_text(encoding='utf-8'))
freeze['prompt']=freeze['prompt'].replace('Write your answer in Korean.','Write your answer in English.').replace('장면:','Scene:').replace('통로:','Passage:')
freeze['output_language']='English'
freeze['paired_with']='data/scene_analysis_20261016/freeze.json'
freeze['source_sha256']['evaluation/run_scene_analysis_en.py']=hashlib.sha256((ROOT/'evaluation/run_scene_analysis_en.py').read_bytes()).hexdigest()
(target/'freeze.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(target/'prompt.txt').write_text(freeze['prompt']+'\n',encoding='utf-8')
print('English control frozen')
