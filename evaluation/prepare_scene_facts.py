"""최상3상태를 유지하고 위치·종류·통로 근거만 짧은 선택형으로 추가한다."""
from datetime import datetime,timezone
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.fast_queries import query_settings,query_policy
TARGET=ROOT/'data/scene_facts_20261016'
QUERIES={
 'people_position':{
  'prompt':'Where are identifiable people in this image? Return ONLY left, center, right, multiple, none, or unclear. Use left/center/right for the main visible person; multiple for people spread across different horizontal regions. A recognizable partial person counts. Use none if no person is identifiable, unclear if the location cannot be determined. Do not infer hidden people or movement.',
  'labels':['left','center','right','multiple','none','unclear']},
 'equipment_kind':{
  'prompt':'Which type best describes the main visible transport equipment? Return ONLY forklift, pallet_truck, cart, vehicle, none, or unclear. forklift means a forklift truck; pallet_truck means a manual or electric pallet jack; cart means a wheeled carrier for transporting goods; vehicle means another identifiable transport vehicle. Fixed machines, workbenches, storage racks and frames holding parts are not transport equipment. Wheels alone do not prove transport equipment. Use none if no equipment is identifiable, unclear if its type is ambiguous.',
  'labels':['forklift','pallet_truck','cart','vehicle','none','unclear']},
 'equipment_position':{
  'prompt':'Where is the main identifiable transport equipment in this image? Return ONLY left, center, right, multiple, none, or unclear. Use horizontal image position. multiple means distinct transport equipment spread across different regions. Workbenches, storage racks and fixed machines do not count. Use none if no transport equipment is identifiable and unclear if its location cannot be determined. Do not infer movement.',
  'labels':['left','center','right','multiple','none','unclear']},
 'passage_evidence':{
  'prompt':'Identify the main visible floor-passage evidence. Return ONLY one code: open_forward, open_left, open_right, blocked_person, blocked_equipment, blocked_goods, blocked_rack, blocked_wall, or unclear. Use an open code only for a connected floor passage continuing from the foreground, including a visible side turn. Use a blocked code for the object interrupting or ending the passage when no connected side passage is visible. blocked_rack includes racks and workbenches. blocked_wall includes walls and closed doors. Empty foreground alone is not an open continuation. Objects beside a connected open passage are not blockers. If the continuation or blocking cause is not identifiable, return unclear. Do not infer hidden routes, motion, physical clearance, or safety.',
  'labels':['open_forward','open_left','open_right','blocked_person','blocked_equipment','blocked_goods','blocked_rack','blocked_wall','unclear']}
}
def main():
    TARGET.mkdir(exist_ok=False)
    prior=json.loads((ROOT/'data/scene_analysis_en_20261016/freeze.json').read_text(encoding='utf-8'))
    names=['evaluation/run_scene_facts.py','src/fast_queries.py','src/fast_state.py','src/path_selected.py','src/prompt512.py','src/path_queries.py','src/refined_state.py']
    freeze=dict(created_at=datetime.now(timezone.utc).isoformat(),confirmed_only=True,datasets=prior['datasets'],
        image_edge=512,model=prior['model'],state_mode='path512_v2',state_queries=query_settings('path512_v2'),
        state_policy=query_policy('path512_v2'),queries=QUERIES,
        sampling=dict(max_tokens=12,temperature=0,top_k=-1,seed=1,reuse_context=False),
        source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names},
        note='확정110장. 기존3상태 질의 유지. 사람/장비 있음일 때만 위치/종류 질의. 통로 근거는 상태를 입력하지 않고 독립 질문. 불일치는 표시만 하고 상태를 바꾸지 않음. 자연어 설명은 생성하지 않으며 선택 코드와 번역을 표시.')
    (TARGET/'freeze.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (TARGET/'prompts.txt').write_text('\n\n'.join('['+k+']\n'+v['prompt'] for k,v in QUERIES.items())+'\n',encoding='utf-8')
if __name__=='__main__':main()
