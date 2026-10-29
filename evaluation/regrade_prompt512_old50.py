"""사용자가 재확정한50장 중4개 항목을 버전으로 보존하고 저장 응답을 재채점한다."""
import copy,json,hashlib
from datetime import datetime,timezone
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import evaluation.report_prompt512 as report
from evaluation.run_fast_state_matrix import score
SOURCE=ROOT/'results/prompt512_20261016'
OUT=SOURCE/'user_review50_20261016'
OLD=ROOT/'data/evaluation50_states_confirmed_20261014/annotations.json'
NEW=OLD.with_name('annotations_user_review_20261016.json')
MESSAGE='50장의 29번은 장비없음, 31번 경로차단, 33번 장비없음, 34번 장비없음이야'
UPDATES={29:{'equipment':'not_observed'},31:{'path':'blocked_suspected'},33:{'equipment':'not_observed'},34:{'equipment':'not_observed'}}

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    original=read(OLD);ann=copy.deepcopy(original);changes=[]
    ann.update(schema_version='evaluation50-user-review-20261016-0.1',
               reviewed_at=datetime.now(timezone.utc).isoformat(),user_message=MESSAGE,
               original_annotations_sha256=sha(OLD),supersedes=OLD.relative_to(ROOT).as_posix(),
               review_policy='기존50장 승인 기준에 사용자 지정4항목만 덮어쓴 최신 확정본. 나머지 항목은 기존 확정값 유지.')
    ann['path_definition']['scope']='기존 사용자 확정 기준을 유지하되2026-10-16 사용자 재검토에 따라31번은 blocked_suspected로 수정. 과거 판정은 이전 정답 파일에서 확인한다.'
    for ref,old in zip(ann['images'],original['images']):
        for field,value in UPDATES.get(ref['number'],{}).items():
            before=ref['expected_states'][field]
            assert before!=value
            ref.setdefault('review_history',[]).append(dict(field=field,previous=before,revised=value,user_message=MESSAGE))
            ref['expected_states'][field]=value
            ref.setdefault('reasons',{})[field]='2026-10-16 사용자 명시 판정: '+report.LABELS[value]+'.'
            ref.setdefault('user_state_corrections',{})[field]=value
            if field=='equipment':ref['expected_event_assessments']['person_equipment_coexistence']='not_observed'
            if field=='path':ref['expected_event_assessments']['path_blocked_suspected']='present'
            changes.append(dict(number=ref['number'],field=field,previous=before,revised=value))
        for field,value in ref['expected_states'].items():
            assert value==UPDATES.get(ref['number'],{}).get(field,old['expected_states'][field])
        assert ref['file']==old['file'] and ref['image_sha256']==old['image_sha256']
    assert len(changes)==4
    write(NEW,ann)
    before=read(SOURCE/'summary.json');s=copy.deepcopy(before)
    s.update(created_at=ann['reviewed_at'],new_inference_performed=False,model_prompt_changed=False,
             rescored_after_user_review=True,changes=changes,
             scoring_annotations={'old50':dict(path=NEW.relative_to(ROOT).as_posix(),sha256=sha(NEW)),
                                  'dev60':before['freeze']['datasets']['dev60']},
             inference_summary=SOURCE.relative_to(ROOT).as_posix()+'/summary.json',
             inference_summary_sha256=sha(SOURCE/'summary.json'))
    firsts={};annotations={}
    for d in ('old50','dev60'):
        path=NEW if d=='old50' else ROOT/before['freeze']['datasets'][d]['annotations']
        a=read(path);annotations[d]=(a,path);firsts[d]={}
        for p in report.PROFILES:
            runpath=SOURCE/d/p/'pass1/predictions.json';run=read(runpath)
            assert run['annotations_sha256']==before['freeze']['datasets'][d]['sha256']
            rows=run['predictions'];firsts[d][p]=rows
            assert [r['image_sha256'] for r in rows]==[r['image_sha256'] for r in a['images']]
            for ref in a['images']:assert sha(path.parent/ref['file'])==ref['image_sha256']
            g=s['datasets'][d][p];g['score']=score(rows,a)
            g['errors']={f:report.errors(a['images'],rows,f) for f in report.FIELDS}
            g['saved_response_file']=runpath.relative_to(ROOT).as_posix();g['saved_response_sha256']=sha(runpath)
            assert g['timings']==before['datasets'][d][p]['timings']
        for p in report.PROFILES:
            s['datasets'][d][p]['changes']={f:dict(
                fixed=[ref['number'] for ref,x,y in zip(a['images'],firsts[d]['baseline'],firsts[d][p]) if x['states'][f]!=ref['expected_states'][f]==y['states'][f]],
                regressed=[ref['number'] for ref,x,y in zip(a['images'],firsts[d]['baseline'],firsts[d][p]) if x['states'][f]==ref['expected_states'][f]!=y['states'][f]]) for f in report.FIELDS}
    assert all(s['datasets']['dev60'][p]['score']==before['datasets']['dev60'][p]['score'] for p in report.PROFILES)
    s['non_regression_eligible']={f:all(g[p]['score']['accuracy'][f]>=g['baseline']['score']['accuracy'][f]
        and all(len(g[p]['errors'][f][e])<=len(g['baseline']['errors'][f][e]) for e in ('false_positive','miss'))
        for g in s['datasets'].values()) for f,p in [('equipment','equipment'),('path','path')]}
    assert s['non_regression_eligible']=={'equipment':True,'path':False}
    write(OUT/'summary.json',s)
    report.OUT=OUT
    notice='<section class="note"><b>2026-10-16 사용자 정답 수정 후 재채점</b><p>50장의29·33·34번 장비 없음,31번 경로 차단을 반영했습니다. 나머지 확정 정답은 유지했습니다. 모델을 다시 실행하거나 질문을 바꾸지 않았으며, 처리 시간은 이전 실측값입니다. 정답 수정으로 바뀐 정확도는 모델 개선 효과가 아닙니다.</p></section>'
    page=report.head('사용자 정답 수정 반영 · 512px 비교')+notice
    for d,g in s['datasets'].items():
        report.gallery(d,*annotations[d],firsts[d],g)
        gallery=OUT/d/'report.html';text=gallery.read_text(encoding='utf-8')
        text=text.replace('</h1>','</h1>'+notice,1);gallery.write_text(text,encoding='utf-8')
        page+='<section><h2>'+report.DATA[d]+'</h2>'+report.tables(g)+f'<p><a href="{d}/report.html">전체 이미지·판정</a></p></section>'
    page+='<p><a href="summary.json">재채점 기록</a> · <a href="../report.html">수정 전 비교 기록</a></p></html>'
    (OUT/'report.html').write_text(page,encoding='utf-8')
    planpath=ROOT/'data/state_confirmed_20261016/plan.json';plan=read(planpath)
    history=planpath.parent/'history'/('plan_'+sha(planpath)+'.json')
    if not history.exists():write(history,plan)
    plan['active_datasets']['old50']=dict(annotations=NEW.relative_to(ROOT).as_posix(),sha256=sha(NEW),count=50)
    plan['latest_user_correction']=dict(user_message=MESSAGE,changes=changes,report=OUT.relative_to(ROOT).as_posix()+'/report.html')
    write(planpath,plan)
    # 기존 화면은 과거 측정 기록을 보존하되 최신 기준으로 이동하는 링크를 명시한다.
    for relative,target in [('report.html','user_review50_20261016/report.html'),('old50/report.html','../user_review50_20261016/old50/report.html'),('dev60/report.html','../user_review50_20261016/dev60/report.html')]:
        p=SOURCE/relative;text=p.read_text(encoding='utf-8')
        if 'id="latest-user-review"' not in text:
            banner=f'<section id="latest-user-review" class="note">이 화면은 정답 수정 전 기록입니다. <a href="{target}">50장 중4항목을 수정한 최신 재채점 결과 보기</a></section>'
            p.write_text(text.replace('</h1>','</h1>'+banner,1),encoding='utf-8')
    readme=ROOT/'README.md';text=readme.read_text(encoding='utf-8')
    marker='2026-10-16 정답 추가 수정:'
    if marker not in text:
        line='\n'+marker+' 50장의29·33·34번 장비 없음,31번 경로 차단을 반영했다. 저장 응답 재채점 결과 현재512px 설정의50장 정확도는 사람88%·장비84%·경로78%다. 모델 재추론·프롬프트 변경에 따른 개선이 아니며60장과시간은 그대로다. [최신 이미지·판정](results/prompt512_20261016/user_review50_20261016/report.html).\n'
        first,rest=text.split('\n',1);readme.write_text(first+'\n'+line+'\n'+rest,encoding='utf-8')
    print(json.dumps({p:{'correct':g['score']['correct'],'errors':g['errors']} for p,g in s['datasets']['old50'].items()},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
