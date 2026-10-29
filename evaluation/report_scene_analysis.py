"""이미지와 자유 설명 원문을 함께 보여주며 기존 확정 판정과 출처를 구분한다."""
import hashlib
import html
import json
import os
from pathlib import Path
import statistics
from collections import Counter
import re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/scene_analysis_en_20261016'
FREEZE=ROOT/'data/scene_analysis_en_20261016/freeze.json'
FIELDS={'people':'사람','equipment':'장비','path':'경로'}
LABELS={'present':'있음','not_observed':'없음','unknown':'판단 불가','clear':'정상','blocked_suspected':'차단'}

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def esc(v):
    return html.escape(str(v))

def link(p):
    return esc(os.path.relpath(p,OUT).replace('\\','/'))

def stats(vals):
    s=sorted(vals)
    return {'count':len(s),'mean':statistics.mean(s),'median':statistics.median(s),'min':s[0],
            'p95':s[min(len(s)-1,int((len(s)-1)*.95))],'max':s[-1]}

def format_ok(row):
    lines=[s.strip() for s in row.get('response','').splitlines() if s.strip()]
    return len(lines)==2 and lines[0].startswith('Scene:') and lines[1].startswith('Passage:')

def flags(row):
    text=row.get('response','')
    sentences=[s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+',text) if s.strip()]
    counts=Counter(re.sub(r'^(Scene:|Passage:)\s*','',s) for s in sentences)
    result=[]
    if row.get('finish_reason')=='length':result.append('length')
    if any(n>=3 for n in counts.values()):result.append('repeat')
    if 'forklzeug' in text:result.append('nonstandard')
    if not format_ok(row):result.append('format')
    return result

def main():
    doc=read(OUT/'results.json');freeze=read(FREEZE)
    assert doc['completed'] and doc['freeze_sha256']==sha(FREEZE)
    assert len(doc['predictions'])==110
    translations=read(OUT/'translations_ko.json')
    assert translations['translator']=='assistant' and translations['is_model_output'] is False
    rows={(r['dataset'],r['image_number']):r for r in doc['predictions']}
    assert len(rows)==110
    refs={};best={}
    for dataset,definition in freeze['datasets'].items():
        path=ROOT/definition['annotations'];assert sha(path)==definition['sha256']
        ann=read(path);assert ann['approved_for_evaluation']
        refs[dataset]=(path,ann['images'])
        baseline=read(ROOT/'results/pathonly_20261016/final'/dataset/'selected/pass1/predictions.json')
        best[dataset]={r['image_number']:r for r in baseline['predictions']}
        for ref in ann['images']:
            row=rows[dataset,ref['number']]
            assert sha(path.parent/ref['file'])==row['image_sha256']==ref['image_sha256']
            if row['success']:
                assert max(row['preprocessing']['sent_size'])==512
                assert sha(OUT/'inputs'/dataset/f'{ref["number"]:02d}.png')==row['preprocessing']['sent_sha256']
                assert row['preprocessing']==best[dataset][ref['number']]['preprocessing']
    summary=dict(freeze_sha256=sha(FREEZE),raw_results_sha256=sha(OUT/'results.json'),
        completed=True,total=110,description_accuracy=None,
        accuracy_note='자유 설명의 사람 검토 정답이 없어 설명 정확도는 계산하지 않음. 새 임시정답 생성 안 함.',
        sampling=freeze['sampling'],datasets={})
    for dataset in refs:
        group=[r for r in doc['predictions'] if r['dataset']==dataset]
        success=[r for r in group if r['success']]
        summary['datasets'][dataset]=dict(count=len(group),successful=len(success),
            normal_stop=sum(r.get('finish_reason')=='stop' for r in success),
            format_two_lines=sum(format_ok(r) for r in success),
            timings_ms={k:stats([r[k] for r in success]) for k in ['pipeline_ms','file_to_output_ms','inference_ms','preprocess_ms']},
            generated_tokens=stats([r['generated_tokens'] for r in success]))
        summary['datasets'][dataset]['review_flags']={f:[r['image_number'] for r in group if f in flags(r)] for f in ('length','repeat','nonstandard','format')}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>장면 분석 · 확정 110장</title><style>
    :root{font-family:system-ui,sans-serif;color:#e9edf5;background:#111621}body{max-width:1500px;margin:32px auto;padding:0 24px;line-height:1.65}a{color:#8dc5ff}h1{margin-bottom:8px}h2{margin:8px 0}section,article{background:#1b2331;border:1px solid #344154;border-radius:12px;padding:22px;margin:18px 0}.sub{color:#b4bfd0}.grid{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:26px}img{width:100%;object-fit:contain;max-height:650px;background:#090e17}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}pre.raw{background:#0c192b;border-left:4px solid #6db9ff;padding:18px;font-size:18px}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #354259;text-align:left}select,input,button{font:inherit;padding:8px;background:#202d41;color:white;border:1px solid #536683;border-radius:6px}nav{position:sticky;top:0;background:#111621ee;padding:12px;z-index:1}.pill{display:inline-block;background:#283a50;border-radius:6px;padding:2px 9px}.warn{color:#ffd795}.bad{color:#ffa89e}details{margin:12px 0}summary{cursor:pointer}article[hidden]{display:none}@media(max-width:850px){.grid{grid-template-columns:1fr}body{padding:0 12px}section,article{padding:14px}}</style>
    <h1>장면 분석 · 이미지 / 영어 원문 / 한국어 번역</h1><p class="sub">Qwen3-VL-2B INT4 AWQ · 입력512px · 영어 지시 / 영어 응답 · 속도 제한 없이 자유 설명</p>'''
    page+='<section><b>영어는 VLM 실제 원문, 한국어는 Codex가 번역한 내용입니다.</b><p>이전 확정 사진50장·영상60장만 사용했습니다. 정답이나 속도형 결과를 모델에 주지 않았고, 설명 질의에는 정상 +0.2 보정과 단어 선택 제약을 적용하지 않았습니다. 기존 최상 속도형 설정은 별도로 보존했습니다. 번역은 원문의 오류나 추측도 그대로 전달하며 정답을 의미하지 않습니다.</p><p>아래 표의 확정 정답과 기존 속도형 출력은 참고용입니다. 자유 설명의 정답을 새로 만들거나 설명 정확도를 임의로 산출하지 않았습니다. 이번 실험은 설명1회 호출이며, 기존3항목 판정과 설명을 함께 실행한 지연은 아닙니다.</p>'
    page+=f'<p><a href="{link(ROOT/"data/scene_analysis_20261016/saved_best_path512_v2/prompts.txt")}">저장한 최상 프롬프트</a> · <a href="{link(ROOT/"data/scene_analysis_20261016/saved_best_path512_v2/config.json")}">보정·실행 설정</a> · <a href="results.json">모든 원문 JSON</a> · <a href="summary.json">시간·완료 통계</a></p></section>'
    page+='<section><h2>실행 결과</h2><table><tr><th>세트</th><th>응답 / 자연 종료</th><th>2줄 형식 준수</th><th>평균</th><th>P95</th><th>최대</th><th>파일 읽기 포함 평균</th></tr>'
    for d,g in summary['datasets'].items():
        t=g['timings_ms']['pipeline_ms']
        page+=f'<tr><td>{"기존 사진50장" if d=="old50" else "영상60장"}</td><td>{g["successful"]}/{g["count"]} · {g["normal_stop"]}건</td><td>{g["format_two_lines"]}/{g["count"]}</td><td>{t["mean"]/1000:.2f}초</td><td>{t["p95"]/1000:.2f}초</td><td>{t["max"]/1000:.2f}초</td><td>{g["timings_ms"]["file_to_output_ms"]["mean"]/1000:.2f}초</td></tr>'
    page+='</table><p class="sub">평균·P95·최대: 전처리+장면 설명1회, 최초 요청 포함, 모델 로딩/결과 저장 제외. 1회 순차 시험으로 반복 안정성 검증은 아님. 형식 준수는 내용 정확도와 다릅니다.</p></section>'
    length_count=sum(len(g['review_flags']['length']) for g in summary['datasets'].values())
    repeat_count=sum(len(g['review_flags']['repeat']) for g in summary['datasets'].values())
    page+=f'<section><h2>결과를 읽을 때 확인할 점</h2><p>110장 모두 응답을 받았지만 <b>{length_count}장은384토큰 상한에서 종료</b>했습니다. 같은 완성 문장이3회 이상 나타난 응답은 <b>{repeat_count}장</b>입니다. 아래 필터로 해당 결과를 확인할 수 있습니다. 이 수치는 내용 정확도가 아닌 기계적 검토 지표입니다.</p><p>객체·색상·위치 설명을 생성하지만, 통로 설명의 모순과 움직임 추정도 남아 있습니다. 예를 들어 <a href="#old50-31">사진50장 #31</a>은 확정 정답이 차단인데 설명은 장애물 없이 열려 있다고 합니다. <a href="#dev60-38">영상60장 #38</a>도 확정 차단 장면을 열려 있다고 설명합니다. 이 두 건은 기존 확정 정답과의 대조이며 새 임시정답을 만든 것이 아닙니다.</p></section>'
    page+='<details><summary>실제 장면 설명 프롬프트</summary><pre>'+esc(freeze['prompt'])+'</pre><p>최대384토큰은 비정상적으로 긴 생성을 막기 위한 상한이며, 도달 시 해당 카드에 표시합니다.</p></details>'
    page+='''<nav><label>세트 <select id="dataset" onchange="filter()"><option value="all">전체110장</option><option value="old50">기존 사진50장</option><option value="dev60">영상60장</option></select></label> <label>번호 <input id="number" type="number" min="1" max="60" placeholder="전체" oninput="filter()" style="width:80px"></label> <label>검토 <select id="flag" onchange="filter()"><option value="all">전체</option><option value="length">토큰 상한 종료</option><option value="repeat">같은 문장3회 이상</option><option value="nonstandard">forklzeug 표현</option><option value="format">2줄 형식 이탈</option></select></label> <label>검색 <input id="query" placeholder="영어/한국어 검색" oninput="filter()"></label> <span id="count"></span></nav>'''
    for d,(path,images) in refs.items():
        for ref in images:
            n=ref['number'];row=rows[d,n];prior=best[d][n]
            full=link(path.parent/ref['file']);preview=link(path.parent/ref.get('preview',ref['file']))
            exact=f'inputs/{d}/{n:02d}.png'
            page+=f'<article id="{d}-{n}" data-dataset="{d}" data-number="{n}" data-flags="{" ".join(flags(row))}"><h2>{"사진50장" if d=="old50" else "영상60장"} · #{n:02d}</h2><div class="grid"><div><a href="{full}"><img loading="lazy" src="{preview}" alt="{d} {n} 원본 이미지"></a><p><a href="{full}">원본 확대</a> · <a href="{exact}">모델 실제 입력512px PNG</a></p></div><div>'
            if row['success']:
                translation=translations['items'][f'{d}:{n}']
                assert translation['source_sha256']==hashlib.sha256(row['response'].encode()).hexdigest()
                page+=f'<span class="pill">전처리+설명 {row["pipeline_ms"]/1000:.2f}초</span> <span class="sub">{row["generated_tokens"]}토큰 · 종료 {esc(row["finish_reason"])}</span><h3>VLM 실제 영어 출력 · 편집 없음</h3><pre class="raw">{esc(row["response"])}</pre><h3>한국어 번역 · Codex 작성, VLM 출력 아님</h3><pre class="translation">{esc(translation["text"])}</pre>'
                if row['finish_reason']!='stop':
                    page+='<p class="warn">응답이 자연 종료되지 않았습니다. 토큰 상한 도달 여부를 확인해 주세요.</p>'
            else:
                page+='<pre class="raw">실행 실패: '+esc(row.get('error'))+'</pre>'
            page+='<table><tr><th>참고 항목</th><th>사용자 확정 정답</th><th>저장된 최상 속도형</th></tr>'
            for f,label in FIELDS.items():
                truth=ref['expected_states'][f];pred=prior['states'][f]
                page+=f'<tr><td>{label}</td><td>{LABELS[truth]}</td><td class="{"bad" if pred!=truth else ""}">{LABELS[pred]}</td></tr>'
            page+='</table><p class="sub">위 3항목은 설명 원문에서 자동 추출한 판정이 아닙니다. 기존 속도형의 저장된 결과이며, 이번 설명 모델의 입력에 포함되지 않았습니다.</p></div></div>'
            page+='<details><summary>원문·시간·입력 해시 상세</summary><pre>'+esc(json.dumps(row,ensure_ascii=False,indent=2))+'</pre></details></article>'
    page+='''<script>function filter(){let d=document.querySelector('#dataset').value,n=document.querySelector('#number').value,q=document.querySelector('#query').value.toLowerCase(),f=document.querySelector('#flag').value,c=0;document.querySelectorAll('article').forEach(a=>{let t=[...a.querySelectorAll('.raw,.translation')].map(e=>e.textContent).join(' ').toLowerCase();a.hidden=!((d==='all'||a.dataset.dataset===d)&&(!n||a.dataset.number===n)&&(f==='all'||a.dataset.flags.split(' ').includes(f))&&(!q||t.includes(q)));if(!a.hidden)c++;});document.querySelector('#count').textContent=c+'장 표시';}function reveal(){let a=document.getElementById(location.hash.slice(1));if(a&&a.tagName==='ARTICLE'){document.querySelector('#dataset').value='all';document.querySelector('#number').value='';document.querySelector('#query').value='';document.querySelector('#flag').value='all';filter();a.scrollIntoView();}}filter();window.addEventListener('hashchange',reveal);reveal();</script></html>'''
    (OUT/'report.html').write_text(page,encoding='utf-8')
    assert page.count('<article ')==110
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
