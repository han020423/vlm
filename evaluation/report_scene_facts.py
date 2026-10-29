"""모델 선택 코드·번역·이미지를 함께 표시하고 근거 불일치를 숨기지 않는다."""
import hashlib,html,json,os,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.run_fast_state_matrix import score
from src.fast_queries import states_from_calls,query_settings
OUT=ROOT/'results/scene_facts_20261016';FREEZE=ROOT/'data/scene_facts_20261016/freeze.json'
KOREAN={'yes':'있음','no':'없음','unknown':'판단 불가','clear':'정상','blocked':'차단',
 'left':'왼쪽','center':'중앙','right':'오른쪽','multiple':'여러 위치','none':'식별 안 됨','unclear':'불명확',
 'forklift':'지게차','pallet_truck':'핸드파레트/전동 팔레트 트럭','cart':'운반 카트','vehicle':'기타 운반 차량',
 'open_forward':'앞으로 열린 통로','open_left':'왼쪽으로 열린 통로','open_right':'오른쪽으로 열린 통로',
 'blocked_person':'사람이 통로를 막음','blocked_equipment':'운반장비가 통로를 막음',
 'blocked_goods':'적재물이 통로를 막음','blocked_rack':'선반·작업대에서 통로가 막힘',
 'blocked_wall':'벽·닫힌 문에서 통로가 끝남'}
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def esc(s):return html.escape(str(s))
def rel(p):return esc(os.path.relpath(p,OUT).replace('\\','/'))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def display(row,ko=False):
    raw={c['field']:c['response'] for c in row['raw_calls']}
    t=(lambda x:KOREAN[x]) if ko else (lambda x:x)
    lines=[]
    for field,label,extra in [('people','사람' if ko else 'People',['people_position']),
                             ('equipment','장비' if ko else 'Equipment',['equipment_kind','equipment_position']),
                             ('path','통로' if ko else 'Path',['passage_evidence'])]:
        values=[t(raw[field])]+[t(raw[f]) for f in extra if f in raw]
        lines.append(label+': '+' · '.join(values))
    return '\n'.join(lines)

def main():
    freeze=read(FREEZE);doc=read(OUT/'results.json')
    assert doc['completed'] and doc['freeze_sha256']==sha(FREEZE) and len(doc['predictions'])==110
    rows={(r['dataset'],r['image_number']):r for r in doc['predictions']};assert len(rows)==110
    baseline=read(ROOT/'results/scene_analysis_en_20261016/results.json')
    base={(r['dataset'],r['image_number']):r for r in baseline['predictions']}
    refs={};groups={};summary=dict(total=110,format='model-selected short codes',description_accuracy=None,
        note='3상태만 기존확정정답으로 채점. 위치/종류/통로근거는 새 정답을 만들지 않았으므로 정확도 미산출. 불일치는 코드간 논리충돌이지 정답판정이 아님.',datasets={})
    translations=dict(translator='assistant',is_freeform_model_description=False,mapping=KOREAN,items={})
    for d,definition in freeze['datasets'].items():
        path=ROOT/definition['annotations'];assert sha(path)==definition['sha256'];ann=read(path)
        assert ann['approved_for_evaluation'];refs[d]=(path,ann['images']);group=[]
        previous=read(ROOT/'results/pathonly_20261016/final'/d/'selected/pass1/predictions.json')
        oldstates={r['image_number']:r['states'] for r in previous['predictions']}
        for ref in ann['images']:
            r=rows[d,ref['number']];a=base[d,ref['number']]
            assert r['success'] and r['image_sha256']==ref['image_sha256']==sha(path.parent/ref['file'])
            assert r['preprocessing']==a['preprocessing'] and max(r['preprocessing']['sent_size'])==512
            assert sha(OUT/'inputs'/d/f'{ref["number"]:02d}.png')==r['preprocessing']['sent_sha256']
            assert r['states']==states_from_calls(r['raw_calls'][:3],freeze['state_mode'])
            expected=['people_position'] if r['states']['people']=='present' else []
            if r['states']['equipment']=='present':expected+=['equipment_kind','equipment_position']
            expected+=['passage_evidence']
            assert [c['field'] for c in r['raw_calls'][3:]]==expected
            for c in r['raw_calls'][3:]:
                assert c['finish_reason']=='stop' and c['response'] in freeze['queries'][c['field']]['labels']
                assert r['facts'][c['field']]==c['response']
            assert len({c['image_uri_sha256'] for c in r['raw_calls']})==1
            translations['items'][f'{d}:{ref["number"]}']={'source_calls_sha256':hashlib.sha256(json.dumps(r['raw_calls'],sort_keys=True).encode()).hexdigest(),
                'english':display(r),'korean':display(r,True)}
            group.append(r)
        groups[d]=group;times=sorted(r['pipeline_ms'] for r in group)
        scored=[dict(r,first_request=(d=='old50' and i==0),inference_ms=r['base_state_ms']+r['added_facts_ms']) for i,r in enumerate(group)]
        summary['datasets'][d]=dict(count=len(group),score=score(scored,ann),mean_ms=statistics.mean(times),
            p95_ms=times[int((len(times)-1)*.95)],max_ms=max(times),
            mean_generated_tokens=statistics.mean(r['generated_tokens'] for r in group),
            old_prose_mean_ms=statistics.mean(base[d,r['image_number']]['pipeline_ms'] for r in group),
            old_prose_mean_tokens=statistics.mean(base[d,r['image_number']]['generated_tokens'] for r in group),
            mean_added_facts_ms=statistics.mean(r['added_facts_ms'] for r in group),
            state_differences=[r['image_number'] for r in group if r['states']!=oldstates[r['image_number']]],
            conflicts={f:[r['image_number'] for r in group if f in r['conflicts']] for f in ('people','equipment','path')},
            unclear_evidence=[r['image_number'] for r in group if r['facts']['passage_evidence']=='unclear'],
            truncated_calls=sum(c['finish_reason']!='stop' for r in group for c in r['raw_calls']))
    save(OUT/'summary.json',summary);save(OUT/'translations_ko.json',translations)
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>핵심 정보만 · 위치와 통로 근거</title><style>
    :root{font-family:system-ui,sans-serif;color:#e9eff8;background:#111723}body{max-width:1450px;margin:30px auto;padding:0 24px;line-height:1.6}a{color:#91cbff}section,article{padding:22px;background:#1c2635;border:1px solid #35475e;border-radius:12px;margin:18px 0}h1,h2{margin:5px 0 14px}.sub{color:#b1c2d8}.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:25px}img{width:100%;max-height:520px;object-fit:contain;background:#0b1120}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}.raw,.translation{padding:18px;background:#102035;border-left:4px solid #76bbff;font-size:18px}.translation{background:#15322e;border-color:#70d8bd}th,td{text-align:left;padding:9px;border-bottom:1px solid #405571}table{width:100%;border-collapse:collapse}.warn{color:#ffd098;background:#392b19;padding:12px;border-radius:6px}nav{position:sticky;top:0;background:#111723ef;padding:12px;z-index:1}input,select{font:inherit;color:white;background:#27364a;padding:7px;border:1px solid #4b6384;border-radius:6px}details{margin-top:15px}summary{cursor:pointer}article[hidden]{display:none}@media(max-width:850px){.grid{grid-template-columns:1fr}body{padding:0 10px}}</style>
    <h1>핵심 정보만 · 사람·장비 위치와 통로 근거</h1><p class="sub">512px · 기존 최상3상태 유지 · 추가 위치/종류/통로 근거 · 영어 코드와 한국어 뜻</p>
    <section><b>길게 설명하지 않고 모델이 짧은 항목값을 선택합니다.</b><p>영어 값은 실제 VLM 출력입니다. 항목명·구분점은 프로그램이 붙였고, 한국어는 Codex가 정한 번역표입니다. 자연어 설명을 사람이 요약해 모델 답변처럼 보여주는 방식이 아닙니다.</p><p>사람·장비가 있음으로 판정됐을 때만 위치·종류를 추가 질문합니다. 통로 근거는 기존 정상/차단 결과를 알려주지 않고 별도로 질문합니다. 기존 판정과 근거가 다르면 둘 다 보존하고 불일치 경고를 표시합니다. 새 임시정답은 만들지 않았습니다.</p></section>'''
    page+='<section><h2>확정110장 실행 결과</h2><table><tr><th>세트</th><th>평균 시간<br>긴 설명 → 핵심 항목</th><th>평균 생성 토큰</th><th>사람/장비/경로 정확도</th><th>통로 상태·근거 불일치</th></tr>'
    for d,g in summary['datasets'].items():
        acc='/'.join(f'{g["score"]["accuracy"][f]*100:.1f}%' for f in ('people','equipment','path'))
        page+=f'<tr><td>{"사진50장" if d=="old50" else "영상60장"}</td><td>{g["old_prose_mean_ms"]/1000:.2f} → {g["mean_ms"]/1000:.2f}초</td><td>{g["old_prose_mean_tokens"]:.0f} → {g["mean_generated_tokens"]:.1f}</td><td>{acc}</td><td>{len(g["conflicts"]["path"])}건</td></tr>'
    page+='</table><p class="sub">현재 시간은 전처리+기존3상태+추가 근거 전체입니다. 파일 읽기·디코딩/모델 준비/저장 제외, 최초 요청 포함. 1회 개발 비교입니다. 위치·장비 종류·근거 정확도는 정답이 없어 계산하지 않았습니다. 3상태 정확도를 설명 전체의 정확도로 해석하면 안 됩니다.</p></section>'
    page+='<p><a href="results.json">실제 원문 JSON</a> · <a href="summary.json">통계</a> · <a href="translations_ko.json">영어/한국어 대응</a> · <a href="../scene_analysis_en_20261016/report.html">이전 긴 설명</a></p>'
    page+='<details><summary>추가 질문 영어 원문</summary><pre>'+esc('\n\n'.join(k+'\n'+v['prompt'] for k,v in freeze['queries'].items()))+'</pre></details>'
    page+='''<nav><select id="dataset" onchange="filter()"><option value="all">전체110장</option><option value="old50">사진50장</option><option value="dev60">영상60장</option></select> <input id="number" type="number" min="1" max="60" placeholder="번호" oninput="filter()" style="width:75px"> <select id="flag" onchange="filter()"><option value="all">전체 결과</option><option value="conflict">상태·근거 불일치</option></select> <input id="query" placeholder="영어/한국어 검색" oninput="filter()"> <span id="count"></span></nav>'''
    truthlabels={'present':'있음','not_observed':'없음','unknown':'판단 불가','clear':'정상','blocked_suspected':'차단'}
    for d,(path,images) in refs.items():
        for ref in images:
            n=ref['number'];r=rows[d,n];key=f'{d}:{n}'
            preview=rel(path.parent/ref.get('preview',ref['file']));full=rel(path.parent/ref['file'])
            page+=f'<article id="{d}-{n}" data-dataset="{d}" data-number="{n}" data-conflict="{str(bool(r["conflicts"])).lower()}"><h2>{"사진50장" if d=="old50" else "영상60장"} #{n:02d}</h2><div class="grid"><div><a href="{full}"><img loading="lazy" src="{preview}" alt="{d} {n}"></a><p><a href="{full}">원본 확대</a> · <a href="inputs/{d}/{n:02d}.png">모델 실제512px 입력</a></p></div><div><p>{r["pipeline_ms"]/1000:.2f}초 · {r["call_count"]}회 짧은 질의 · {r["generated_tokens"]}토큰</p><b>영어 · 모델이 선택한 값</b><pre class="raw">{esc(display(r))}</pre><b>한국어 · 코드 번역</b><pre class="translation">{esc(display(r,True))}</pre>'
            if r['conflicts']:
                names={'people':'사람','equipment':'장비','path':'통로'}
                page+='<p class="warn">상태·추가 근거 불일치: '+', '.join(names[f] for f in r['conflicts'])+'. 어느 쪽도 임의로 고치지 않았습니다.</p>'
            page+='<p class="sub">사용자 확정 정답: '+' · '.join(name+' '+truthlabels[ref['expected_states'][f]] for f,name in [('people','사람'),('equipment','장비'),('path','경로')])+'</p></div></div>'
            page+='<details><summary>질의별 실제 원문·시간</summary><pre>'+esc(json.dumps(r['raw_calls'],ensure_ascii=False,indent=2))+'</pre></details>'
            page+='<details><summary>이전 긴 영어 설명</summary><pre>'+esc(base[d,n]['response'])+'</pre></details></article>'
    page+='''<script>function filter(){let d=document.querySelector('#dataset').value,n=document.querySelector('#number').value,q=document.querySelector('#query').value.toLowerCase(),f=document.querySelector('#flag').value,c=0;document.querySelectorAll('article').forEach(a=>{let t=[...a.querySelectorAll('.raw,.translation')].map(e=>e.textContent).join(' ').toLowerCase();a.hidden=!((d==='all'||d===a.dataset.dataset)&&(!n||n===a.dataset.number)&&(f==='all'||a.dataset.conflict==='true')&&(!q||t.includes(q)));if(!a.hidden)c++;});document.querySelector('#count').textContent=c+'장 표시';}filter();</script></html>'''
    (OUT/'report.html').write_text(page,encoding='utf-8');print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
