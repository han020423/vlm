"""512px 고정 비교의 실제 응답·오탐·누락·속도와110장 검토 화면을 만든다."""
from datetime import datetime,timezone
import hashlib,html,json,os,statistics
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.run_prompt512 import PROFILES,OUT,FREEZE
from evaluation.run_fast_state_matrix import score
from evaluation.report_binary_state import stats
from src.fast_queries import states_from_calls,query_settings,query_policy

NAMES={'baseline':'기존512','equipment':'장비 질문 수정','path':'경로 질문 수정','both':'두 질문 수정'}
DATA={'old50':'확정 사진50장','dev60':'직접 검토한 영상60장'}
FIELDS={'people':'사람','equipment':'장비','path':'경로'}
LABELS={'present':'있음','not_observed':'없음','unknown':'판단 불가','clear':'정상','blocked_suspected':'차단'}

def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def esc(v):return html.escape(str(v))
def dump(path,v):path.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def errors(refs,rows,field):
    positive='blocked_suspected' if field=='path' else 'present'
    negative='clear' if field=='path' else 'not_observed'
    result={k:[] for k in ('false_positive','miss','unknown','wrong')}
    for ref,row in zip(refs,rows):
        truth=ref['expected_states'][field];actual=row['states'][field];n=ref['number']
        if truth!=actual:result['wrong'].append(n)
        if truth==negative and actual==positive:result['false_positive'].append(n)
        if truth==positive and actual!=positive:result['miss'].append(n)
        if actual=='unknown':result['unknown'].append(n)
    return result


def head(title):
    return '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{font:16px/1.65 system-ui,sans-serif;background:#f3f5f8;color:#17253a;max-width:1500px;margin:auto;padding:28px}h1{font-size:30px}h2{font-size:21px}section,article{background:white;border:1px solid #d7dee7;border-radius:12px;padding:20px;margin:18px 0}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border-bottom:1px solid #e3e7ee;text-align:left}th{background:#eef3f8}a{color:#1856aa}img{width:100%;max-height:460px;object-fit:contain;background:#121922;border-radius:6px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}select{padding:8px;font-size:16px}summary{cursor:pointer}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(620px,100%),1fr));gap:18px}.grid article{margin:0}.good{color:#176a46}.bad{color:#b62233;font-weight:600}.note{background:#fff3d7;padding:14px;border-radius:8px}.scroll{overflow-x:auto}button{padding:7px}small{color:#52647b}</style><title>'''+esc(title)+'</title><h1>'+esc(title)+'</h1>'


def tables(group):
    s='<div class="scroll"><table><tr><th>설정</th><th>사람</th><th>장비</th><th>경로</th><th>평균 전처리+추론</th><th>P95</th><th>파일 읽기·디코딩 포함 평균</th></tr>'
    for p,v in group.items():
        score_=v['score'];t=v['timings']
        s+='<tr><td>'+NAMES[p]+'</td>'+''.join(f'<td>{score_["correct"][f]}/{score_["requests"]} ({100*score_["accuracy"][f]:.1f}%)</td>' for f in FIELDS)
        s+=f'<td>{t["pipeline_ms"]["mean"]/1000:.3f}초</td><td>{t["pipeline_ms"]["p95"]/1000:.3f}초</td><td>{t["file_to_output_ms"]["mean"]/1000:.3f}초</td></tr>'
    s+='</table></div><p>정확도: 첫 회의 고유 사진. 속도: 새 프로세스2회 전체 요청(첫 요청 포함).</p><table><tr><th>설정</th><th>항목</th><th>오탐</th><th>누락</th><th>판단 불가</th><th>기존 대비 오탐 / 누락 증감</th></tr>'
    for p,v in group.items():
        for f in ('equipment','path'):
            e=v['errors'][f];b=group['baseline']['errors'][f]
            s+=f'<tr><td>{NAMES[p]}</td><td>{FIELDS[f]}</td><td>{len(e["false_positive"])}건</td><td>{len(e["miss"])}건</td><td>{len(e["unknown"])}건</td><td>{len(e["false_positive"])-len(b["false_positive"]):+d} / {len(e["miss"])-len(b["miss"]):+d}건</td></tr>'
    return s+'</table><p><small>오탐: 없음→있음 또는 정상→차단. 누락: 실제 있음·차단을 검출하지 못함(판단 불가 포함). 증감의 음수는 감소입니다.</small></p>'


def gallery(dataset,ann,path,rows,group):
    folder=OUT/dataset;folder.mkdir(parents=True,exist_ok=True)
    page=head(DATA[dataset]+' · 512px 프롬프트 비교')+'<p><a href="../report.html">전체 결과</a></p><section>'+tables(group)+'</section>'
    page+='''<section><label>비교 후보 <select id="profile" onchange="filterCards()"><option value="equipment">장비 질문 수정</option><option value="path">경로 질문 수정</option><option value="both">두 질문 수정</option></select></label> <label>장면 필터 <select id="filter" onchange="filterCards()"><option value="all">전체 사진</option><option value="fixed">기존 오답을 수정</option><option value="regressed">기존 정답이 오답으로 변경</option><option value="equipment">장비 오답</option><option value="path">경로 오답</option></select></label><p id="count"></p><p>이미지를 누르면 원본을 엽니다. 초록색은 정답과 일치, 붉은색은 불일치입니다. 아래 정답 설명은 모델의 설명이 아닙니다.</p></section><div class="grid">'''
    for i,ref in enumerate(ann['images']):
        tags={};base=rows['baseline'][i]['states'];truth=ref['expected_states']
        for p in ('equipment','path','both'):
            state=rows[p][i]['states'];tags[p]=[f for f in FIELDS if state[f]!=truth[f]]
            if any(base[f]!=truth[f]==state[f] for f in ('equipment','path')):tags[p].append('fixed')
            if any(base[f]==truth[f]!=state[f] for f in ('equipment','path')):tags[p].append('regressed')
        image=os.path.relpath(path.parent/ref.get('preview',ref['file']),folder).replace('\\','/')
        full=os.path.relpath(path.parent/ref['file'],folder).replace('\\','/')
        page+=f'<article id="image-{ref["number"]}" data-tags="{esc(json.dumps(tags))}"><h2>#{ref["number"]:02d}</h2><a href="{esc(full)}"><img loading="lazy" src="{esc(image)}" alt="확정 사진 {ref["number"]}"></a><div class="scroll"><table><tr><th>항목</th><th>확정 정답</th>'+''.join('<th>'+NAMES[p]+'</th>' for p in PROFILES)+'</tr>'
        for f,name in FIELDS.items():
            page+='<tr><td>'+name+'</td><td>'+LABELS[truth[f]]+'</td>'
            for p in PROFILES:
                actual=rows[p][i]['states'][f]
                page+='<td class="'+('good' if actual==truth[f] else 'bad')+'">'+LABELS[actual]+'</td>'
            page+='</tr>'
        page+='<tr><td>처리시간</td><td>전처리+추론</td>'+''.join(f'<td>{rows[p][i]["pipeline_ms"]/1000:.3f}초</td>' for p in PROFILES)+'</tr></table></div>'
        for p in ('equipment','path','both'):
            fixed=[FIELDS[f] for f in FIELDS if base[f]!=truth[f]==rows[p][i]['states'][f]]
            worse=[FIELDS[f] for f in FIELDS if base[f]==truth[f]!=rows[p][i]['states'][f]]
            if fixed or worse:page+='<p>'+NAMES[p]+': '+('수정 '+', '.join(fixed)+' ' if fixed else '')+(' / 새 오답 '+', '.join(worse) if worse else '')+'</p>'
        page+='<details><summary>실제 VLM 원문 · 항목별 한 단어</summary><pre>'+esc(json.dumps({NAMES[p]:rows[p][i]['raw_calls'] for p in PROFILES},ensure_ascii=False,indent=2))+'</pre></details>'
        page+='<details><summary>사용자 확정 정답·기존 설명 (VLM 출력 아님)</summary><pre>'+esc(json.dumps(dict(expected_states=truth,reasons=ref.get('reasons')),ensure_ascii=False,indent=2))+'</pre></details></article>'
    page+='''</div><script>function filterCards(){let p=document.getElementById('profile').value,f=document.getElementById('filter').value,n=0;document.querySelectorAll('article').forEach(e=>{e.hidden=f!=='all'&&!JSON.parse(e.dataset.tags)[p].includes(f);if(!e.hidden)n++});document.getElementById('count').textContent=n+'장 표시'}filterCards();</script></html>'''
    (folder/'report.html').write_text(page,encoding='utf-8')


def main():
    freeze=read(FREEZE);suite=read(OUT/'suite.json')
    assert suite['completed'] and len(suite['runs'])==16
    for name,digest in freeze['source_sha256'].items():assert sha(ROOT/name)==digest,name
    summary=dict(created_at=datetime.now(timezone.utc).isoformat(),confirmed_only=True,independent_holdout=False,
                 image_edge=512,output_biases={},datasets={},freeze=freeze)
    firsts={};annotations={}
    for dataset,definition in freeze['datasets'].items():
        path=ROOT/definition['annotations'];assert sha(path)==definition['sha256'];ann=read(path)
        assert ann['approved_for_evaluation'] and (dataset!='dev60' or ann['full_review_confirmed'])
        firsts[dataset]={};annotations[dataset]=(ann,path);group={}
        for p,mode in PROFILES.items():
            runs=[read(OUT/dataset/p/f'pass{n}'/'predictions.json') for n in (1,2)]
            for run in runs:
                assert run['freeze_sha256']==sha(FREEZE) and run['annotations_sha256']==sha(path)
                assert run['queries']==freeze['queries'][p] and run['policy']==query_policy(mode)
                assert len(run['predictions'])==len(ann['images'])
                for ref,row in zip(ann['images'],run['predictions']):
                    assert row['success'] and row['image_number']==ref['number'] and row['image_sha256']==ref['image_sha256']
                    assert sha(path.parent/ref['file'])==ref['image_sha256']
                    assert row['states']==states_from_calls(row['raw_calls'],mode)
                    assert len(row['raw_calls'])==3 and len({c['image_uri_sha256'] for c in row['raw_calls']})==1
                    assert all(not c['word_bias'] and not c['logit_bias'] for c in row['raw_calls'])
                    assert max(row['preprocessing']['sent_size'])<=512 and 'per_field' not in row['preprocessing']
                    assert row['file_to_output_ms']>=row['pipeline_ms']>=row['inference_ms']>0
            first=runs[0]['predictions'];firsts[dataset][p]=first;scored=score(first,ann);assert scored==runs[0]['score']
            allrows=[r for run in runs for r in run['predictions']]
            group[p]=dict(score=scored,errors={f:errors(ann['images'],first,f) for f in FIELDS},
                          timings={k:stats([r[k] for r in allrows]) for k in ('pipeline_ms','file_to_output_ms','preprocess_ms','inference_ms')},
                          repeat_disagreement={f:[ref['number'] for i,ref in enumerate(ann['images']) if runs[0]['predictions'][i]['states'][f]!=runs[1]['predictions'][i]['states'][f]] for f in FIELDS},
                          pass_means=[statistics.mean(r['pipeline_ms'] for r in run['predictions']) for run in runs])
        for p in PROFILES:
            group[p]['changes']={f:dict(fixed=[ref['number'] for ref,a,b in zip(ann['images'],firsts[dataset]['baseline'],firsts[dataset][p]) if a['states'][f]!=ref['expected_states'][f]==b['states'][f]],
                regressed=[ref['number'] for ref,a,b in zip(ann['images'],firsts[dataset]['baseline'],firsts[dataset][p]) if a['states'][f]==ref['expected_states'][f]!=b['states'][f]]) for f in FIELDS}
            assert all(a['preprocessing']==b['preprocessing'] for a,b in zip(firsts[dataset]['baseline'],firsts[dataset][p]))
        summary['datasets'][dataset]=group
    # 어느 집합에서든 오탐/누락이 늘어난 질문은 자동 채택하지 않는다.
    eligible={}
    for field,profile in [('equipment','equipment'),('path','path')]:
        eligible[field]=all(g[profile]['score']['accuracy'][field]>=g['baseline']['score']['accuracy'][field]
            and all(len(g[profile]['errors'][field][e])<=len(g['baseline']['errors'][field][e]) for e in ('false_positive','miss'))
            and g[profile]['timings']['pipeline_ms']['mean']<=700 for g in summary['datasets'].values())
    summary['non_regression_eligible']=eligible
    selected=('both' if all(eligible.values()) else 'equipment' if eligible['equipment'] else 'path' if eligible['path'] else 'baseline')
    summary['recommended_profile']=selected
    summary['default_mode']=PROFILES[selected]
    dump(OUT/'summary.json',summary)
    page=head('512px 고정 · 프롬프트만 변경한 확정110장 비교')
    page+='<section><h2>결론: '+NAMES[selected]+'</h2><p>각 집합에서 오탐과 누락이 기존보다 늘지 않고 정확도·속도 조건을 만족한 질문을 선택했습니다. 경로 오차단이 감소하더라도 실제 차단 누락이 늘면 채택하지 않습니다.</p>'
    if selected=='equipment':
        page+='<p><b>장비 질문의 두 문장 추가만 선택하고, 경로는 기존 질문을 유지합니다.</b> 제안한 짧은 경로 질문은50장에서 오차단이 늘고60장에서 차단 누락이 늘어 채택하지 않았습니다. 아래에 실패한 후보를 포함한 전체 결과를 공개합니다.</p>'
    page+='</section>'
    page+='<section><p><b>모든 항목512px · 같은 이미지 공유 · 출력 보정 없음 · 질문3회 · 각 조건 새 프로세스2회</b></p><p>확정된 사진50장과 직접 검토한 영상60장만 사용했습니다. 정답을 바꾸거나 새 임시 정답을 만들지 않았습니다. 기존은 path_binary_v1의 무보정512px이며 이번 실행에서 다시 측정했습니다.</p><p class="note">이110장에 대한 개발용 비교입니다. 새 영상 일반화 성능이 아닙니다. 평균0.7초의 범위는 디코딩 이후 전처리와3항목 추론이며, 파일 읽기·디코딩 포함 시간도 별도 표시합니다.</p><p>'+ ' · '.join(f'<a href="{d}/report.html">{name} 이미지·판정 보기</a>' for d,name in DATA.items())+' · <a href="summary.json">전체 검산 결과</a></p></section>'
    for dataset,group in summary['datasets'].items():
        page+='<section><h2>'+DATA[dataset]+'</h2>'+tables(group)+f'<p><a href="{dataset}/report.html">사진별 기존·변경 결과 / 수정·새 오답 필터</a></p></section>'
        gallery(dataset,*annotations[dataset],firsts[dataset],group)
    page+='<section><h2>측정 조건과 변경 원문</h2><p>AWQ 가중치·양자화 유지. 전체 프레임의 긴 변512px, 종횡비 유지, OpenCV AREA. 같은 프레임의 시각 임베딩을 사람·장비·경로가 공유합니다. T=0, seed=1, 최대8토큰, 문맥 재사용 없음. 두 번째 반복은 실행 순서를 뒤집었습니다. 시간에 모델 로딩·검산·결과 저장은 포함하지 않습니다.</p><p>판정은 실제 VLM 한 단어 출력입니다. 정답 설명은 채점 기준이며 VLM 설명으로 표시하지 않았습니다.</p><pre>'+esc(json.dumps(freeze['queries'],ensure_ascii=False,indent=2))+'</pre></section></html>'
    (OUT/'report.html').write_text(page,encoding='utf-8')
    print(json.dumps({d:{p:{'correct':v['score']['correct'],'errors':{f:{k:len(a) for k,a in e.items()} for f,e in v['errors'].items()},'mean_ms':v['timings']['pipeline_ms']['mean']} for p,v in g.items()} for d,g in summary['datasets'].items()},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
