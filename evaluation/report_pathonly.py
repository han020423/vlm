"""확정110장의 경로 개선, 사람·장비 보존, 실제3항목 지연을 검산·공개한다."""
import hashlib,html,json,os
from datetime import datetime,timezone
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.run_fast_state_matrix import score
from evaluation.report_binary_state import stats
from evaluation.report_prompt512 import head,errors,LABELS,FIELDS
from src.fast_queries import query_settings,query_policy,states_from_calls
OUT=ROOT/'results/pathonly_20261016'
NAMES={'baseline':'현재512px','selected':'경로 개선512px'}
DATA={'old50':'최신 확정 사진50장','dev60':'직접 검토한 영상60장'}
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def esc(v):return html.escape(str(v))

def table(g):
    result='<div class="scroll"><table><tr><th>설정</th><th>사람</th><th>장비</th><th>경로</th><th>오차단</th><th>차단 누락</th><th>평균</th><th>P95</th><th>파일 읽기 포함 평균</th></tr>'
    for p,v in g.items():
        s=v['score'];e=v['errors']['path'];t=v['timings']
        result+='<tr><td>'+NAMES[p]+'</td>'+''.join(f'<td>{s["correct"][f]}/{s["requests"]} ({100*s["accuracy"][f]:.1f}%)</td>' for f in FIELDS)
        result+=f'<td>{len(e["false_positive"])}건</td><td>{len(e["miss"])}건</td><td>{t["pipeline_ms"]["mean"]/1000:.3f}초</td><td>{t["pipeline_ms"]["p95"]/1000:.3f}초</td><td>{t["file_to_output_ms"]["mean"]/1000:.3f}초</td></tr>'
    return result+'</table></div>'

def main():
    freeze=read(ROOT/'data/pathonly_20261016/selection.json');suite=read(OUT/'final/suite.json')
    assert suite['completed'] and len(suite['runs'])==8
    for name,digest in freeze['source_sha256'].items():assert sha(ROOT/name)==digest,name
    summary=dict(created_at=datetime.now(timezone.utc).isoformat(),confirmed_only=True,independent_holdout=False,freeze=freeze,datasets={})
    firsts={};refs={}
    for d,definition in freeze['datasets'].items():
        path=ROOT/definition['annotations'];assert sha(path)==definition['sha256'];ann=read(path)
        assert ann['approved_for_evaluation'];firsts[d]={};refs[d]=(ann,path);g={}
        for p,mode in freeze['profiles'].items():
            runs=[read(OUT/'final'/d/p/f'pass{n}'/'predictions.json') for n in (1,2)]
            for run in runs:
                assert run['queries']==freeze['queries'][p] and run['policy']==query_policy(mode)
                assert run['annotations_sha256']==sha(path) and run['freeze_sha256']==sha(ROOT/'data/pathonly_20261016/selection.json')
                assert len(run['predictions'])==len(ann['images'])
                for ref,row in zip(ann['images'],run['predictions']):
                    assert row['image_number']==ref['number'] and row['image_sha256']==ref['image_sha256'] and row['success']
                    assert sha(path.parent/ref['file'])==ref['image_sha256']
                    assert row['states']==states_from_calls(row['raw_calls'],mode)
                    assert max(row['preprocessing']['sent_size'])<=512 and len(row['raw_calls'])==3
                    assert len({c['image_uri_sha256'] for c in row['raw_calls']})==1
                    for c in row['raw_calls']:
                        bias=query_policy(mode)['word_biases'].get(c['field'],{})
                        assert c['word_bias']==bias and sorted(c['logit_bias'].values())==sorted(bias.values())
            first=runs[0]['predictions'];firsts[d][p]=first;scored=score(first,ann);assert scored==runs[0]['score']
            rows=[r for run in runs for r in run['predictions']]
            g[p]=dict(score=scored,errors={f:errors(ann['images'],first,f) for f in FIELDS},
                timings={k:stats([r[k] for r in rows]) for k in ('pipeline_ms','file_to_output_ms','preprocess_ms','inference_ms')},
                repeat_disagreement={f:[ref['number'] for i,ref in enumerate(ann['images']) if runs[0]['predictions'][i]['states'][f]!=runs[1]['predictions'][i]['states'][f]] for f in FIELDS})
        base=firsts[d]['baseline'];new=firsts[d]['selected']
        assert all(a['preprocessing']==b['preprocessing'] for a,b in zip(base,new))
        assert all(a['states'][f]==b['states'][f] for a,b in zip(base,new) for f in ('people','equipment'))
        g['selected']['changes']={f:dict(fixed=[r['number'] for r,a,b in zip(ann['images'],base,new) if a['states'][f]!=r['expected_states'][f]==b['states'][f]],
            regressed=[r['number'] for r,a,b in zip(ann['images'],base,new) if a['states'][f]==r['expected_states'][f]!=b['states'][f]]) for f in FIELDS}
        summary['datasets'][d]=g
    summary['adopt']=all(g['selected']['timings']['pipeline_ms']['mean']<=700 and g['selected']['score']['each_field_70_pass']
        and all(len(g['selected']['errors']['path'][e])<=len(g['baseline']['errors']['path'][e]) for e in ('false_positive','miss'))
        and not any(g['selected']['repeat_disagreement'].values()) for g in summary['datasets'].values())
    summary['adopt'] &= sum(g['selected']['score']['correct']['path'] for g in summary['datasets'].values())>sum(g['baseline']['score']['correct']['path'] for g in summary['datasets'].values())
    write(OUT/'summary.json',summary)
    note='<section class="note">사용자 확정110장만 사용. 50장의29·33·34번 장비 없음·31번 경로 차단 수정 포함. 입력512px·사람/장비 질문·AWQ 모델 유지. 경로 질문과 경로 출력 보정만 비교. 선택 후보 보정: '+esc(json.dumps(freeze['output_biases']))+'. 모든 사진에 같은 값을 적용하며 개별 사진 예외 처리는 없습니다. 각 조건 새 프로세스2회, 정확도는 첫 회 고유 이미지, 속도는2회 전체 요청(첫 요청 포함). 모델 준비·검산·저장 제외. 파일 읽기·디코딩은 별도 표시.110장 개발용 비교로 독립 새 영상 검증은 아닙니다.</section>'
    page=head('경로만 개선 · 512px 확정110장')+note
    page+='<section><b>'+('정확도·오차단·누락·평균0.7초 조건을 충족해 경로 후보를 채택합니다.' if summary['adopt'] else '채택 조건 미충족: 기존 경로 설정을 유지합니다.')+'</b><p><a href="summary.json">전체 검산 기록</a> · <a href="explore/scores.json">문구 비교1</a> · <a href="explore2/scores.json">문구 비교2</a> · <a href="explore3/scores.json">작은 보정 비교</a></p></section>'
    for d,g in summary['datasets'].items():
        changed=g['selected']['changes']['path']
        page+='<section><h2>'+DATA[d]+'</h2>'+table(g)+'<p>수정된 경로 오답: '+esc(changed['fixed'])+' · 새로 생긴 경로 오답: '+esc(changed['regressed'])+f'</p><p><a href="{d}/report.html">전체 사진·실제 판정 보기</a></p></section>'
        ann,path=refs[d];folder=OUT/d;folder.mkdir(exist_ok=True)
        gallery=head(DATA[d]+' · 경로 전후 비교')+'<p><a href="../report.html">전체 결과</a></p>'+note+'<section>'+table(g)+'</section>'
        gallery+='''<label>장면 필터 <select onchange="document.querySelectorAll('article').forEach(e=>e.hidden=this.value!=='all'&&!e.dataset.tags.split(' ').includes(this.value))"><option value="all">전체 사진</option><option value="fixed">수정된 오답</option><option value="regressed">새로 생긴 오답</option><option value="wrong">남은 경로 오답</option></select></label><div class="grid">'''
        for i,ref in enumerate(ann['images']):
            a=firsts[d]['baseline'][i];b=firsts[d]['selected'][i];truth=ref['expected_states'];tags=[]
            if a['states']['path']!=truth['path']==b['states']['path']:tags.append('fixed')
            if a['states']['path']==truth['path']!=b['states']['path']:tags.append('regressed')
            if b['states']['path']!=truth['path']:tags.append('wrong')
            image=os.path.relpath(path.parent/ref.get('preview',ref['file']),folder).replace('\\','/')
            full=os.path.relpath(path.parent/ref['file'],folder).replace('\\','/')
            gallery+=f'<article id="image-{ref["number"]}" data-tags="{" ".join(tags)}"><h2>#{ref["number"]:02d}</h2><a href="{esc(full)}"><img loading="lazy" src="{esc(image)}"></a><table><tr><th>항목</th><th>확정 정답</th><th>기존</th><th>개선</th></tr>'
            for f,label in FIELDS.items():
                gallery+='<tr><td>'+label+'</td><td>'+LABELS[truth[f]]+'</td>'
                for row in (a,b):gallery+='<td class="'+('good' if row['states'][f]==truth[f] else 'bad')+'">'+LABELS[row['states'][f]]+'</td>'
                gallery+='</tr>'
            gallery+=f'<tr><td>전처리+추론</td><td>초</td><td>{a["pipeline_ms"]/1000:.3f}</td><td>{b["pipeline_ms"]/1000:.3f}</td></tr></table>'
            gallery+='<details><summary>실제 VLM 원문</summary><pre>'+esc(json.dumps({'기존':a['raw_calls'],'개선':b['raw_calls']},ensure_ascii=False,indent=2))+'</pre></details><details><summary>사용자 정답·기존 설명 (VLM 출력 아님)</summary><pre>'+esc(json.dumps({'expected_states':truth,'reasons':ref.get('reasons')},ensure_ascii=False,indent=2))+'</pre></details></article>'
        (folder/'report.html').write_text(gallery+'</div></html>',encoding='utf-8')
    page+='<section><h2>적용한 경로 질문</h2><pre>'+esc(freeze['queries']['selected'][2][1])+'</pre></section></html>'
    (OUT/'report.html').write_text(page,encoding='utf-8')
    print(json.dumps({d:{p:dict(correct=v['score']['correct'],path_errors=v['errors']['path'],mean_ms=v['timings']['pipeline_ms']['mean']) for p,v in g.items()} for d,g in summary['datasets'].items()},ensure_ascii=False,indent=2));print('ADOPT',summary['adopt'])
if __name__=='__main__':main()
