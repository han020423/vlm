"""실제 관찰 대신 지시문을 복사하는 실패를 전체 실행 전에 탐지한다."""
import json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
log=ROOT/'.cache/scene_compact_v2_pilot_20261016.log'
rows=[]
for line in log.read_text(encoding='utf-8').splitlines():
    if line.startswith('SCENE '):
        try:rows.append(json.loads(line[line.index('{'):]))
        except json.JSONDecodeError:pass
for r in rows:
    print(r['dataset'],r['image_number'],r.get('finish_reason'),r.get('response',r.get('error')))
if len(rows)!=12:
    print('PENDING',len(rows));raise SystemExit(2)
freeze=json.loads((ROOT/'data/scene_compact_v2_20261016/freeze.json').read_text(encoding='utf-8'))
assert all(r['success'] and r['finish_reason']=='stop' and re.fullmatch(freeze['sampling']['guided_decoding'][1],r['response']) for r in rows)
assert len(set(r['response'] for r in rows))>=4,'장면별 관찰이 아닌 동일 응답 반복'
for r in rows:
    assert 'visible people or identifiable transport equipment' not in r['response']
    assert 'the visible open continuation OR' not in r['response']
print('PILOT_PASS')
