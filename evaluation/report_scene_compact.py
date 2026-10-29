"""짧은 실제 응답과 번역·이미지를 보여주고 길이/시간을 이전 시험과 비교한다."""
from collections import Counter
import hashlib,html,json,os,re,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/scene_compact_v3_20261016'
FREEZE=ROOT/'data/scene_compact_v3_20261016/freeze.json'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def esc(s):return html.escape(str(s))
def relative(p):return esc(os.path.relpath(p,OUT).replace('\\','/'))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def words(r):return len(re.sub(r'(?m)^(Scene|Passage):\s*','',r['response']).split())
def format_ok(r,pattern=None):
    calls=r.get('raw_calls',[])
    return len(calls)==2 and [c['field'] for c in calls]==['Scene','Passage'] and all(c['finish_reason']=='stop' and c['response'].strip() and '\n' not in c['response'] for c in calls)
def stats(rows):
    good=[r for r in rows if r['success']];times=sorted(r['pipeline_ms'] for r in good)
    return dict(count=len(rows),successful=len(good),normal_stop=sum(r['finish_reason']=='stop' for r in good),
        length_stops=[r['image_number'] for r in good if r['finish_reason']=='length'],
        mean_ms=statistics.mean(times),p95_ms=times[int((len(times)-1)*.95)],max_ms=max(times),
        mean_words=statistics.mean(words(r) for r in good),mean_tokens=statistics.mean(r['generated_tokens'] for r in good))

def main():
    freeze=read(FREEZE);doc=read(OUT/'results.json');old=read(ROOT/freeze['baseline'])
    ko=read(OUT/'translations_ko.json');oldko=read(ROOT/'results/scene_analysis_en_20261016/translations_ko.json')
    assert doc['completed'] and doc['freeze_sha256']==sha(FREEZE) and len(doc['predictions'])==110
    assert ko['translator']=='assistant' and ko['is_model_output'] is False
    rows={(r['dataset'],r['image_number']):r for r in doc['predictions']}
    previous={(r['dataset'],r['image_number']):r for r in old['predictions']}
    assert len(rows)==110 and rows.keys()==previous.keys()
    refs={};summary=dict(total=110,confirmed_only=True,description_accuracy=None,datasets={},
        note='프롬프트와 형식 제한을 함께 변경한1회 비교. 설명 정확도 정답은 새로 만들지 않음.',freeze_sha256=sha(FREEZE))
    for dataset,definition in freeze['datasets'].items():
        path=ROOT/definition['annotations'];assert sha(path)==definition['sha256']
        ann=read(path);assert ann['approved_for_evaluation'];refs[dataset]=(path,ann['images'])
        group=[];prior=[]
        for ref in ann['images']:
            r=rows[dataset,ref['number']];a=previous[dataset,ref['number']];key=f'{dataset}:{ref["number"]}'
            assert r['success'] and r['image_sha256']==ref['image_sha256']==sha(path.parent/ref['file'])
            assert r['preprocessing']==a['preprocessing'] and max(r['preprocessing']['sent_size'])==512
            assert sha(OUT/'inputs'/dataset/f'{ref["number"]:02d}.png')==r['preprocessing']['sent_sha256']
            assert ko['items'][key]['source_sha256']==hashlib.sha256(r['response'].encode()).hexdigest()
            group.append(r);prior.append(a)
        summary['datasets'][dataset]={'before':stats(prior),'compact':stats(group)}
        summary['datasets'][dataset]['compact']['format_pass']=sum(format_ok(r) for r in group)
    save(OUT/'summary.json',summary)
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>핵심 두 줄 장면 분석</title><style>
    :root{font-family:system-ui,sans-serif;color:#e6edf6;background:#111722}body{max-width:1450px;margin:30px auto;padding:0 24px;line-height:1.65}a{color:#8ecbff}section,article{background:#1c2635;border:1px solid #3b4b60;border-radius:12px;margin:18px 0;padding:22px}h1,h2{margin:6px 0 16px}.sub{color:#b4c1d3}.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:25px}img{max-height:550px;width:100%;object-fit:contain;background:#0a101b}pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere}.raw,.translation{padding:18px;background:#0d1b2e;border-left:4px solid #69b9ff;font-size:18px}.translation{background:#142b29;border-color:#73d5bb}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:9px;border-bottom:1px solid #465369}nav{position:sticky;top:0;z-index:1;background:#111722ee;padding:10px}select,input{font:inherit;color:white;background:#27364a;padding:7px;border:1px solid #546a88;border-radius:6px}details{margin-top:15px}summary{cursor:pointer}.timing{color:#9bdcc8}.warn{color:#ffd28c}article[hidden]{display:none}@media(max-width:850px){.grid{grid-template-columns:1fr}body{padding:0 10px}}</style>
    <h1>핵심 두 줄 장면 분석</h1><p class="sub">사람·운반장비 위치 / 통로의 열린 연결 또는 차단 근거 · 영어 원문 + Codex 한국어 번역</p>
    <section>같은 AWQ 모델·512px·확정110장으로 시험했습니다. 위치와 통로를 각각 짧게 질문하고 첫 마침표/줄바꿈에서 생성을 종료합니다. 항목당12단어 이내로 요청하지만 단어 수를 강제하지 않습니다. Scene/Passage 항목명은 프로그램이 붙이고 그 뒤 내용은 실제 모델 원문입니다. 기존 속도형은 유지하며 정답·기존 판정·정상 보정값을 새 설명 입력에 제공하지 않았습니다. 번역은 원문 오류도 그대로 전달하며 정답이 아닙니다.</section>'''
    page+='<section><h2>길이와 시간 비교</h2><table><tr><th>세트</th><th>평균 단어 수</th><th>평균 시간</th><th>토큰 상한 종료</th><th>새 형식 준수</th></tr>'
    for d,g in summary['datasets'].items():
        a=g['before'];b=g['compact']
        page+=f'<tr><td>{"사진50장" if d=="old50" else "영상60장"}</td><td>{a["mean_words"]:.1f} → {b["mean_words"]:.1f}</td><td>{a["mean_ms"]/1000:.2f} → {b["mean_ms"]/1000:.2f}초</td><td>{len(a["length_stops"])} → {len(b["length_stops"])}건</td><td>{b["format_pass"]}/{b["count"]}</td></tr>'
    page+='</table><p class="sub">단어 수: Scene/Passage 제목 제외. 시간: 이전은 전처리+긴 설명1회, 변경 후는 전처리+짧은 설명2회. 최초 요청 포함, 파일 디코딩·모델 준비·번역·저장 제외. 원래3항목 판정+설명을 함께 실행한 시간은 아닙니다. 길이·형식 개선을 내용 정확도 개선으로 해석하지 않습니다.</p></section>'
    page+='<details><summary>실제 영어 프롬프트와 실행 조건</summary><pre>'+esc(freeze['prompt'])+'</pre><pre>'+esc(json.dumps(freeze['sampling'],indent=2))+'</pre></details>'
    page+='<p><a href="results.json">실제 응답 JSON</a> · <a href="translations_ko.json">번역</a> · <a href="summary.json">비교 통계</a> · <a href="../scene_analysis_en_20261016/report.html">이전 긴 설명 전체</a></p>'
    page+='''<nav><label>세트 <select id="dataset" onchange="filter()"><option value="all">전체110장</option><option value="old50">사진50장</option><option value="dev60">영상60장</option></select></label> <label>번호 <input id="number" type="number" min="1" max="60" placeholder="전체" oninput="filter()" style="width:75px"></label> <input id="query" placeholder="영어/한국어 검색" oninput="filter()"> <span id="count"></span></nav>'''
    labels={'present':'있음','not_observed':'없음','unknown':'판단 불가','clear':'정상','blocked_suspected':'차단'}
    for d,(path,images) in refs.items():
        for ref in images:
            n=ref['number'];r=rows[d,n];a=previous[d,n];key=f'{d}:{n}'
            image=relative(path.parent/ref.get('preview',ref['file']));full=relative(path.parent/ref['file'])
            page+=f'<article id="{d}-{n}" data-dataset="{d}" data-number="{n}"><h2>{"사진50장" if d=="old50" else "영상60장"} #{n:02d}</h2><div class="grid"><div><a href="{full}"><img loading="lazy" src="{image}" alt="{d} {n}"></a><p><a href="{full}">원본 확대</a> · <a href="inputs/{d}/{n:02d}.png">실제512px 입력</a></p></div><div><p class="timing">{r["pipeline_ms"]/1000:.2f}초 · {words(r)}단어 · {r["generated_tokens"]}토큰</p><b>실제 VLM 영어 원문</b><pre class="raw">{esc(r["response"])}</pre><b>한국어 번역 · Codex 작성</b><pre class="translation">{esc(ko["items"][key]["text"])}</pre>'
            if not format_ok(r):page+='<p class="warn">생성 종료 또는 형식 조건을 충족하지 못한 응답입니다.</p>'
            page+='<p class="sub">기존 확정 정답: '+ ' · '.join(f'{name} {labels[ref["expected_states"][field]]}' for field,name in [('people','사람'),('equipment','장비'),('path','경로')])+'. 모델 입력에 제공하지 않았습니다.</p></div></div>'
            page+='<details><summary>이전 긴 응답과 비교</summary><pre>'+esc(a['response'])+'</pre><pre>'+esc(oldko['items'][key]['text'])+'</pre></details></article>'
    page+='''<script>function filter(){let d=document.querySelector('#dataset').value,n=document.querySelector('#number').value,q=document.querySelector('#query').value.toLowerCase(),c=0;document.querySelectorAll('article').forEach(a=>{let t=[...a.querySelectorAll('.raw,.translation')].map(e=>e.textContent).join(' ').toLowerCase();a.hidden=!((d==='all'||d===a.dataset.dataset)&&(!n||n===a.dataset.number)&&(!q||t.includes(q)));if(!a.hidden)c++;});document.querySelector('#count').textContent=c+'장 표시';}filter();</script></html>'''
    (OUT/'report.html').write_text(page,encoding='utf-8')
    assert page.count('<article ')==110
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
