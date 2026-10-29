"""이전에 Codex가 번역한 문장이 원문과 정확히 일치할 때만 재사용한다."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'.cache/scene_amr_translation'
old=json.loads((ROOT/'results/scene_analysis_en_20261016/translation_units_ko.json').read_text(encoding='utf-8'))
lookup={row['source']:row['translation'] for row in old}
units=json.loads((CACHE/'units.json').read_text(encoding='utf-8'))
existing={}
for path in CACHE.glob('ko_*.json'):
    if path.name!='ko_reused.json':
        existing.update(json.loads(path.read_text(encoding='utf-8')))
matched={str(i):lookup[s] for i,s in enumerate(units,1) if s in lookup and str(i) not in existing}
(CACHE/'ko_reused.json').write_text(json.dumps(matched,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('Reused exact matches:', ', '.join(matched))
