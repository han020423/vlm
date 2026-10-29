"""간략화 시행착오를 숨기지 않고 결과 보존 위치와 제외 사유를 기록한다."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
trials=[('scene_compact_20261016','지시문 예시를 장면 설명 대신 그대로 복사함.'),
 ('scene_compact_v2_20261016_pilot','단어 수 문법 강제로 단어 연결·반복·상한 종료 발생.'),
 ('scene_compact_v3_20261016_pilot','stop 문자열 사용 시 첫 토큰에서 조기 종료됨.'),
 ('scene_compact_v4_20261016_pilot','마침표 stop만 사용해도 첫 토큰에서 조기 종료됨.'),
 ('scene_compact_v5_20261016_pilot','Scene 응답이 모두 None visible로 치우쳐 장면별 관찰이 부족함.'),
 ('scene_compact_v6_20261016_pilot','자유문장 간략화 지시만으로 배경 묘사·반복·상한 종료를 해소하지 못함.')]
data={'selected_for_review':'scene_facts_20261016','production_default_unchanged':'path512_v2',
      'note':'새 장면 근거의 정답을 만들지 않음. 위치·종류·근거 정확도 미확정. 새 기본 실행 모드로 배포하지 않음.',
      'rejected_trials':[]}
for folder,reason in trials:
    path=ROOT/'results'/folder/'results.json';doc=json.loads(path.read_text(encoding='utf-8'))
    rows=doc['predictions']
    data['rejected_trials'].append({'results':str(path.relative_to(ROOT)).replace('\\','/'),'reason':reason,
        'count':len(rows),'unique_responses':len({r.get('response') for r in rows}),
        'length_stops':sum(r.get('finish_reason')=='length' for r in rows)})
(ROOT/'results/scene_facts_20261016/selection_audit.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
