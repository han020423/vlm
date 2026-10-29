"""채점에서 비열화 조건을 만족한 경로 질문만 실제3항목 비교에 연결한다."""
import argparse,hashlib,json,shutil
from datetime import datetime,timezone
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--round',required=True);parser.add_argument('--candidate',required=True);args=parser.parse_args()
    source=ROOT/'results/pathonly_20261016'/args.round
    scores=json.loads((source/'scores.json').read_text(encoding='utf-8'))
    assert args.candidate in scores['non_regression_eligible']
    doc=json.loads((source/'predictions.json').read_text(encoding='utf-8'))
    name,prompt,labels=next(c for c in doc['candidates'] if c[0]==args.candidate)
    bias=doc.get('biases',{}).get(name,{})
    # 응답 단어의 변경도 모델 원문과 고정 대응표에 남긴다.
    module='"""확정110장 비교에서 선택한512px 경로 질문과 원문 매핑이다."""\n'
    module+='PATH_ONLY_MODE = "path512_v2"\nPATH_ONLY_PROMPT = '+repr(prompt)+'\nPATH_ONLY_LABELS = '+repr(labels)+'\nPATH_ONLY_BIASES = '+repr(bias)+'\n'
    (ROOT/'src/path_selected.py').write_text(module,encoding='utf-8')
    f=ROOT/'src/fast_queries.py';original=f.read_text(encoding='utf-8')
    backup=ROOT/'.cache/pathonly_source_backup'/sha(f)/'fast_queries.py';backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,backup)
    assert 'from src.path_selected import' not in original
    modified=original.replace('from src.refined_state import REFINED_MODE, DETAIL_MODE, WORD_BIASES',
        'from src.refined_state import REFINED_MODE, DETAIL_MODE, WORD_BIASES\nfrom src.path_selected import PATH_ONLY_MODE, PATH_ONLY_PROMPT, PATH_ONLY_LABELS, PATH_ONLY_BIASES')
    modified=modified.replace('+ PROMPT512_MODES\n','+ PROMPT512_MODES + (PATH_ONLY_MODE,)\n')
    anchor='    if path_mode in PROMPT512_MODES:\n'
    modified=modified.replace(anchor,'    if path_mode == PATH_ONLY_MODE:\n        return prompt512_settings("prompt512_equipment_v1", QUERIES, PATH_BINARY)[:2] + (("path", PATH_ONLY_PROMPT, PATH_ONLY_LABELS),)\n'+anchor,1)
    policy_anchor='    if path_mode in (REFINED_MODE, DETAIL_MODE):\n'
    modified=modified.replace(policy_anchor,'    if path_mode == PATH_ONLY_MODE:\n        return {"version": PATH_ONLY_MODE, "fusion": "direct_mapping", "word_biases": {"path": dict(PATH_ONLY_BIASES)} if PATH_ONLY_BIASES else {}}\n'+policy_anchor,1)
    assert modified!=original;f.write_text(modified,encoding='utf-8')
    from src.fast_queries import query_settings,query_policy,query_image_edges
    profiles=dict(baseline='prompt512_equipment_v1',selected='path512_v2')
    assert query_settings(profiles['baseline'])[:2]==query_settings(profiles['selected'])[:2]
    assert not query_policy(profiles['baseline'])['word_biases']
    assert query_policy(profiles['selected'])['word_biases']==({'path':bias} if bias else {})
    for mode in profiles.values():assert set(query_image_edges(mode,512).values())=={512}
    common=ROOT/'evaluation/run_prompt512.py';code=common.read_text(encoding='utf-8')
    old_assert="    assert not query_policy(mode)['word_biases']"
    new_assert="    assert query_policy(mode)['word_biases'] == freeze.get('word_biases', {}).get(profile, {})"
    assert old_assert in code;common.write_text(code.replace(old_assert,new_assert),encoding='utf-8')
    sources=['src/fast_queries.py','src/path_selected.py','src/prompt512.py','src/fast_state.py','src/path_queries.py','src/refined_state.py','evaluation/run_pathonly_final.py','evaluation/run_prompt512.py']
    plan=json.loads((ROOT/'data/state_confirmed_20261016/plan.json').read_text(encoding='utf-8'))
    freeze=dict(created_at=datetime.now(timezone.utc).isoformat(),confirmed_only=True,image_edge=512,output_biases={'path':bias} if bias else {},
        word_biases={p:query_policy(m)['word_biases'] for p,m in profiles.items()},
        datasets=plan['active_datasets'],profiles=profiles,queries={p:query_settings(m) for p,m in profiles.items()},
        selected_candidate=args.candidate,exploration_round=args.round,exploration_sha256=sha(source/'predictions.json'),
        source_sha256={name:sha(ROOT/name) for name in sources})
    dest=ROOT/'data/pathonly_20261016/selection.json';dest.write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    stage=ROOT/'.cache/pathonly_final_deploy_20261016'
    for name in sources+['data/pathonly_20261016/selection.json','data/state_confirmed_20261016/plan.json']:
        dst=stage/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
    print('최종 경로 질문',args.candidate,'동결 완료')
if __name__=='__main__':main()
