"""AMR 설명의 실제 이미지·영문·번역·시간을 대조하는 정적 보고서를 만든다."""
from collections import Counter
import hashlib
import html
import json
import os
from pathlib import Path
import re
import statistics
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.verify_scene_artifacts import Gallery
OUT = ROOT / 'results/scene_amr_20261016'
FREEZE = ROOT / 'data/scene_amr_20261016/freeze.json'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def esc(value):
    return html.escape(str(value))

def link(path):
    return esc(os.path.relpath(path, OUT).replace('\\', '/'))

def stats(values):
    values = sorted(values)
    return dict(count=len(values), mean=statistics.mean(values), median=statistics.median(values),
        p95=values[int((len(values)-1)*.95)], max=values[-1])

def inspect(row):
    raw = row.get('response', '')
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    # 단어 수는 공백 기준이며 제목 Objects:/Passage:는 제외한다.
    content = re.sub(r'(?m)^\s*(?:-\s*)?(Objects|Passage):[ \t]*', '', raw)
    words = len(content.split())
    valid = len(lines) == 2 and bool(re.match(r'^(?:-\s*)?Objects:', lines[0])) and bool(re.match(r'^(?:-\s*)?Passage:', lines[1]))
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', content) if s.strip()]
    flags = []
    if not valid: flags.append('format')
    if words > 35: flags.append('long')
    if row.get('finish_reason') == 'length': flags.append('length')
    if any(count >= 3 for count in Counter(sentences).values()): flags.append('repeat')
    if 'forklzeug' in raw: flags.append('nonstandard')
    return dict(words=words, two_lines=valid, flags=flags)

def main():
    doc = read(OUT/'results.json'); freeze = read(FREEZE); ko = read(OUT/'translations_ko.json')
    assert doc['completed'] and doc['freeze_sha256'] == sha(FREEZE)
    rows = doc['predictions']
    assert len(rows) == 110 and all(r['success'] for r in rows)
    assert [json.loads(s) for s in (OUT/'responses.jsonl').read_text(encoding='utf-8').splitlines()] == rows
    keyed = {(r['dataset'], r['image_number']):r for r in rows}
    assert len(keyed) == 110 and ko['translator'] == 'assistant' and not ko['is_model_output']
    previous = read(ROOT/'results/scene_analysis_en_20261016/results.json')['predictions']
    before = {(r['dataset'], r['image_number']):r for r in previous}
    refs = {}; summary = dict(total=110, description_accuracy=None, new_truth_created=False,
        timing_scope=doc['latency_scope'], freeze_sha256=sha(FREEZE), datasets={})
    for dataset, definition in freeze['datasets'].items():
        path = ROOT/definition['annotations']
        assert sha(path) == definition['sha256']
        ann = read(path); assert ann['approved_for_evaluation']
        refs[dataset] = (path, ann['images'])
        for ref in ann['images']:
            row = keyed[dataset, ref['number']]
            assert sha(path.parent/ref['file']) == row['image_sha256'] == ref['image_sha256']
            assert row['preprocessing'] == before[dataset, ref['number']]['preprocessing']
            assert max(row['preprocessing']['sent_size']) == 512
            assert sha(OUT/'inputs'/dataset/f'{ref["number"]:02d}.png') == row['preprocessing']['sent_sha256']
        group = [r for r in rows if r['dataset']==dataset]
        old = [r for r in previous if r['dataset']==dataset]
        summary['datasets'][dataset] = dict(count=len(group), successful=len(group),
            timings_ms={key:stats([r[key] for r in group]) for key in ('pipeline_ms','inference_ms','preprocess_ms','file_to_output_ms')},
            old_pipeline_ms=stats([r['pipeline_ms'] for r in old]),
            generated_tokens=stats([r['generated_tokens'] for r in group]),
            words=stats([inspect(r)['words'] for r in group]),
            two_lines=sum(inspect(r)['two_lines'] for r in group),
            within_35_words=sum(inspect(r)['words']<=35 for r in group),
            two_lines_and_35_words=sum(inspect(r)['two_lines'] and inspect(r)['words']<=35 for r in group),
            flags={flag:[r['image_number'] for r in group if flag in inspect(r)['flags']] for flag in ('format','long','length','repeat','nonstandard')})
    (OUT/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    page = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AMR 통로 설명 · 확정 110장</title><style>
    :root{font-family:system-ui,sans-serif;color:#e7eef8;background:#101722}body{max-width:1480px;margin:32px auto;padding:0 24px;line-height:1.65}h1{margin-bottom:8px}a{color:#91c9ff}section,article,details.prompt{border:1px solid #35455c;background:#1b2637;border-radius:12px;padding:22px;margin:20px 0}.sub{color:#bac7d9}.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.1fr);gap:24px}img{width:100%;max-height:600px;object-fit:contain;background:#0b1019}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}pre.raw{background:#0e1c30;border-left:4px solid #80bfff;padding:16px}pre.translation{background:#172d2c;border-left:4px solid #7fc4b5;padding:16px}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #40516a;padding:10px;text-align:left}.table{overflow:auto}.pill{display:inline-block;padding:4px 10px;background:#304966;border-radius:6px}.warn{color:#ffcd83}select,input{font:inherit;padding:7px;border:1px solid #647994;border-radius:6px;background:#21334b;color:white}nav{position:sticky;top:0;background:#101722f5;padding:12px;z-index:1}summary{cursor:pointer}article[hidden]{display:none}@media(max-width:850px){.grid{grid-template-columns:1fr}body{padding:0 10px}section,article{padding:14px}}</style>
    <h1>AMR 통로 중심 설명 · 확정 110장</h1><p class="sub">Qwen3-VL-2B INT4 AWQ · 512px · 이미지별 영어 원문 / 한국어 번역 / 출력 시간</p>
    <section><b>영어는 실제 VLM 원문입니다. 한국어는 Codex가 번역했습니다.</b><p>사용자가 확정한 사진50장과 영상60장만 사용했습니다. 제안한 두 줄 프롬프트를 그대로 적용했으며, 이전 영문 시험과 같은 384토큰 상한·온도0을 유지했습니다. 정답이나 기존 판정을 모델에 전달하지 않았습니다. 생성 문장을 자르거나 오류를 고치지 않았습니다.</p><p>설명 정확도의 새 정답은 만들지 않았습니다. 아래 확정3항목은 참고용이며 설명의 정답이나 이번 모델 출력에서 추출한 값이 아닙니다. 35단어·두 줄 준수는 형식 지표이며 내용 정확도가 아닙니다.</p>
    <p><a href="results.json">원본 결과 JSON</a> · <a href="translations_ko.json">번역 JSON</a> · <a href="summary.json">집계</a>'''
    page += f' · <a href="{link(FREEZE.parent/"prompt.txt")}">실제 프롬프트</a> · <a href="{link(FREEZE)}">실행 설정</a></p></section>'
    page += '<section><h2>이전 긴 설명과 비교</h2><div class="table"><table><tr><th>세트</th><th>이전 평균</th><th>이번 평균</th><th>이번 P95 / 최대</th><th>두 줄</th><th>35단어 이내</th><th>두 조건 모두</th></tr>'
    for dataset, group in summary['datasets'].items():
        t=group['timings_ms']['pipeline_ms']; count=group['count']
        page+=f'<tr><td>{"사진50장" if dataset=="old50" else "영상60장"}</td><td>{group["old_pipeline_ms"]["mean"]/1000:.2f}초</td><td>{t["mean"]/1000:.2f}초</td><td>{t["p95"]/1000:.2f} / {t["max"]/1000:.2f}초</td><td>{group["two_lines"]}/{count}</td><td>{group["within_35_words"]}/{count}</td><td>{group["two_lines_and_35_words"]}/{count}</td></tr>'
    length=sum(len(g['flags']['length']) for g in summary['datasets'].values())
    repeat=sum(len(g['flags']['repeat']) for g in summary['datasets'].values())
    page+=f'</table></div><p class="sub">시간: 디코딩 후 512px 축소·PNG/base64 준비 + 영어 설명1회 완료까지. 최초 요청 포함. 모델 로딩·파일 읽기/디코딩·결과 저장·한국어 번역 제외. 기존 속도형3항목 판정은 이번 시간에 포함되지 않습니다. 각 이미지1회 시험이며, 이전 결과는 과거 실행과 비교한 값입니다.</p><p>384토큰 상한 종료 <b>{length}장</b> · 동일 완성 문장3회 이상 반복 <b>{repeat}장</b>. 반복과 비표준 단어도 원문·번역에 보존했습니다.</p></section>'
    compact=sum(g['two_lines_and_35_words'] for g in summary['datasets'].values())
    old_caps=sum(r.get('finish_reason')=='length' for r in previous)
    page+=f'<section><h2>이번 시험의 결론</h2><p>평균 출력 시간은 감소했지만, <b>두 줄·35단어 이내를 모두 지킨 응답은 {compact}/110장</b>입니다. 생성 상한 종료는 이전 {old_caps}장 → 이번 {length}장으로 늘었습니다. 이 프롬프트만으로 짧은 출력을 안정적으로 얻지는 못했습니다.</p><p>원문에는 움직임 추정과 서로 모순되는 설명도 남아 있습니다. 번역에서 이를 고치거나 짧게 요약하지 않았습니다. 비표준 객체명 <code>forklzeug</code>도 그대로 보존했습니다. 기존 속도형 기본 설정은 변경하지 않았습니다.</p><p class="sub">형식 집계는 빈 줄을 제외한 Objects/Passage 두 줄을 검사하며, 줄 앞의 선택적 하이픈은 허용합니다. 단어 수는 제목을 제외한 공백 구분 기준입니다. 이러한 지표는 장면 분석 정확도를 뜻하지 않습니다.</p></section>'
    page+=f'<details class="prompt"><summary>AMR용 실제 영어 프롬프트</summary><pre>{esc(freeze["prompt"])}</pre></details>'
    page+='''<nav><label>세트 <select id="dataset" onchange="filter()"><option value="all">전체110장</option><option value="old50">사진50장</option><option value="dev60">영상60장</option></select></label> <label>번호 <input id="number" type="number" min="1" max="60" style="width:70px" oninput="filter()"></label> <label>검토 <select id="flag" onchange="filter()"><option value="all">전체</option><option value="long">35단어 초과</option><option value="format">두 줄 이탈</option><option value="length">토큰 상한</option><option value="repeat">문장 반복</option><option value="nonstandard">forklzeug 표현</option></select></label> <input id="query" placeholder="원문·번역 검색" oninput="filter()"> <span id="count"></span></nav>'''
    labels={'present':'있음','not_observed':'없음','unknown':'판단 불가','clear':'정상','blocked_suspected':'차단'}
    flag_names={'long':'35단어 초과','format':'두 줄 형식 이탈','length':'384토큰 상한 종료','repeat':'동일 문장 반복','nonstandard':'비표준 단어 forklzeug'}
    for dataset,(path,images) in refs.items():
        for ref in images:
            n=ref['number']; row=keyed[dataset,n]; info=inspect(row); key=f'{dataset}:{n}'
            translation=ko['items'][key]
            assert translation['source_sha256']==hashlib.sha256(row['response'].encode()).hexdigest()
            image=f'inputs/{dataset}/{n:02d}.png'
            page+=f'<article id="{dataset}-{n}" data-dataset="{dataset}" data-number="{n}" data-flags="{" ".join(info["flags"])}"><h2>{"사진50장" if dataset=="old50" else "영상60장"} · #{n:02d}</h2><div class="grid"><div><a href="{link(path.parent/ref["file"])}"><img loading="lazy" src="{image}" alt="{dataset} {n} 실제 모델 입력"></a><p><a href="{image}">실제 입력512px</a> · <a href="{link(path.parent/ref["file"])}">원본 확대</a></p>'
            page+='<p class="sub">참고: 사용자 확정 정답 — '+ ' / '.join(f'{name} {labels[ref["expected_states"][field]]}' for field,name in [('people','사람'),('equipment','장비'),('path','경로')])+'</p></div><div>'
            page+=f'<span class="pill">전처리+영어 출력 {row["pipeline_ms"]/1000:.2f}초</span><p class="sub">전처리 {row["preprocess_ms"]/1000:.3f}초 · 추론 {row["inference_ms"]/1000:.3f}초 · 파일 읽기/디코딩 포함 {row["file_to_output_ms"]/1000:.2f}초<br>{info["words"]}단어 · {row["generated_tokens"]}토큰 · 종료: {esc(row["finish_reason"])}</p>'
            if info['flags']: page+='<p class="warn">'+' · '.join(flag_names[f] for f in info['flags'])+'</p>'
            page+=f'<h3>VLM 영어 원문 · 편집 없음</h3><pre class="raw">{esc(row["response"])}</pre><h3>한국어 번역 · Codex 작성</h3><pre class="translation">{esc(translation["text"])}</pre></div></div>'
            old=before[dataset,n]
            page+=f'<details><summary>이전 긴 프롬프트의 영어 출력 · {old["pipeline_ms"]/1000:.2f}초</summary><pre>{esc(old["response"])}</pre></details><details><summary>이번 원문·시간·해시 상세</summary><pre>{esc(json.dumps(row,ensure_ascii=False,indent=2))}</pre></details></article>'
    page+='''<script>function filter(){let d=document.querySelector('#dataset').value,n=document.querySelector('#number').value,f=document.querySelector('#flag').value,q=document.querySelector('#query').value.toLowerCase(),count=0;document.querySelectorAll('article').forEach(a=>{let text=[...a.querySelectorAll('.raw,.translation')].map(e=>e.textContent).join(' ').toLowerCase();a.hidden=!((d==='all'||a.dataset.dataset===d)&&(!n||a.dataset.number===n)&&(f==='all'||a.dataset.flags.split(' ').includes(f))&&(!q||text.includes(q)));if(!a.hidden)count++;});document.querySelector('#count').textContent=count+'장 표시';}filter();</script></html>'''
    report=OUT/'report.html';report.write_text(page,encoding='utf-8')
    parser=Gallery();parser.feed(page)
    assert len(parser.cards)==110
    for href in parser.links:
        parsed=urlsplit(href)
        assert not parsed.scheme
        assert (OUT/unquote(parsed.path)).is_file(),href
    for row in rows:
        key=f'{row["dataset"]}:{row["image_number"]}'
        assert parser.cards[key]['raw']==row['response']
        assert parser.cards[key]['translation']==ko['items'][key]['text']
    saved=ROOT/'data/scene_analysis_20261016/saved_best_path512_v2'
    for name,digest in read(saved/'config.json')['source_sha256'].items():
        assert sha(ROOT/name)==sha(saved/name)==digest
    verification=dict(verified_cards=110,raw_exact=True,translation_source_bound=True,local_links_checked=len(parser.links),
        exact_512_inputs_verified=True,confirmed_truth_unchanged=True,best_speed_sources_unchanged=True,
        report_sha256=sha(report),rendered_visual_check=False)
    (OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(verification,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
