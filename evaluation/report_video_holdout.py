"""새 구간의 고정 비교 결과를 검산하고 전체 이미지 갤러리와 요약을 만든다."""
from collections import Counter
from datetime import datetime
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.fast_queries import states_from_calls, query_policy

DATA = ROOT/'data/video_holdout_20261015'
OUT = ROOT/'results/video_holdout_20261015'
MODES = ('simple','path_ensemble_v1')
NAMES = {'simple':'기존','path_ensemble_v1':'개선'}
LABELS = {'clear':'정상 통로','blocked_suspected':'차단 의심','unknown':'판단 불가','unavailable':'화질로 평가 불가','failure':'실행 실패'}

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def write(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def stats(values):
    values = sorted(values)
    return dict(count=len(values),mean=statistics.mean(values),p50=statistics.median(values),
        p95=values[max(0,math.ceil(len(values)*.95)-1)],max=max(values),
        under_700=sum(v<=700 for v in values),over_700=sum(v>700 for v in values))

def metrics(references, predictions):
    confusion = Counter((r['path_reference'],p.get('states',{}).get('path','failure')) for r,p in zip(references,predictions))
    count = lambda ref,pred: confusion[ref,pred]
    actual_block = sum(r['path_reference']=='blocked_suspected' for r in references)
    actual_clear = sum(r['path_reference']=='clear' for r in references)
    tp = count('blocked_suspected','blocked_suspected')
    fp = count('clear','blocked_suspected')
    predicted_block = sum(p.get('states',{}).get('path')=='blocked_suspected' for p in predictions)
    correct = sum(r['path_reference']==p.get('states',{}).get('path') for r,p in zip(references,predictions))
    ratio = lambda a,b: a/b if b else None
    return dict(count=len(references),reference_counts=dict(Counter(r['path_reference'] for r in references)),
        correct=correct,accuracy=ratio(correct,len(references)),
        blocked_correct=tp,blocked_total=actual_block,blocked_recall=ratio(tp,actual_block),
        normal_false_block=fp,normal_total=actual_clear,normal_false_block_rate=ratio(fp,actual_clear),
        normal_correct=count('clear','clear'),normal_recall=ratio(count('clear','clear'),actual_clear),
        block_precision=ratio(tp,predicted_block),
        confusion=[dict(reference=r,predicted=p,count=n) for (r,p),n in sorted(confusion.items())])

def main():
    annotations = read(DATA/'annotations.json')
    freeze = read(DATA/'freeze.json')
    assert hashlib.sha256((DATA/'annotations.json').read_bytes()).hexdigest()==freeze['annotations_sha256']
    refs = annotations['images']
    assert len(refs)==45 and len({r['image_sha256'] for r in refs})==45
    oldrefs=read(ROOT/'data/evaluation50_states_confirmed_20261014/annotations.json')['images']
    assert not {r['image_sha256'] for r in refs}.intersection(r['image_sha256'] for r in oldrefs)
    audit=(ROOT/'.cache/holdout_final_audit_20261015.log').read_text(encoding='utf-8')
    video_sha=read(DATA/'manifest.json')['video_sha256']
    assert video_sha+'  data/videos/S_I_051_Video.mp4' in audit
    assert '40W' in audit
    for name,digest in freeze['frozen_source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    suite = read(OUT/'suite.json')
    assert suite['completed'] and suite['final_source_sha256']==freeze['frozen_source_sha256']
    all_runs = {}
    first = {}
    summary = dict(reference_status=annotations['reference_status'],annotations_sha256=freeze['annotations_sha256'],
        unique_images=45,independent_site_test=False,accuracy_uses_one_prediction_per_image=True,
        frozen_source_verified=True,live_source_video_sha256_verified=video_sha,
        old50_exact_file_hash_overlap=0,modes={},live=[])
    for mode in MODES:
        runs = [read(OUT/mode/f'pass{n}'/'predictions.json') for n in (1,2,3)]
        all_runs[mode] = runs
        first[mode] = runs[0]['predictions']
        for run in runs:
            assert run['mode']==mode and run['freeze']==freeze
            assert datetime.fromisoformat(run['started_at'])>datetime.fromisoformat(freeze['created_at'])
            assert run['policy']==query_policy(mode)
            assert len(run['predictions'])==len(refs)
            for ref,row in zip(refs,run['predictions']):
                assert ref['number']==row['image_number'] and ref['image_sha256']==row['image_sha256']
                assert row['success'],row
                assert row['states']==states_from_calls(row['raw_calls'],mode)
                assert row['preprocessing']['sent_size']==[512,288]
                assert row['preprocessing']['decoded_size']==[3840,2160]
                assert row['file_to_output_ms'] >= row['pipeline_ms'] >= row['inference_ms'] > 0
                assert abs(row['file_to_output_ms']-row['decode_ms']-row['pipeline_ms'])<.01
        rows = [r for run in runs for r in run['predictions']]
        disagreement = [r['number'] for i,r in enumerate(refs)
            if len({run['predictions'][i]['states']['path'] for run in runs})>1]
        subsets = {}
        for name, indices in {
            'all':list(range(len(refs))),
            'systematic':[i for i,r in enumerate(refs) if r['cohort']=='systematic'],
            'event_neighborhood':[i for i,r in enumerate(refs) if r['cohort']=='event_neighborhood'],
            'high_confidence':[i for i,r in enumerate(refs) if r['confidence']=='high'],
        }.items():
            subsets[name] = metrics([refs[i] for i in indices],[first[mode][i] for i in indices])
        summary['modes'][mode] = dict(subsets=subsets,repeat_disagreement=disagreement,
            passes=[{key:stats([r[key] for r in run['predictions']]) for key in
                ('pipeline_ms','file_to_output_ms','decode_ms','preprocess_ms','inference_ms')} for run in runs],
            timings={key:stats([r[key] for r in rows]) for key in
                ('pipeline_ms','file_to_output_ms','decode_ms','preprocess_ms','inference_ms')},
            model_calls=dict(Counter(len(r['raw_calls']) for r in rows)),failures=0)
    for left,right in zip(first['simple'],first['path_ensemble_v1']):
        assert left['image_sha256']==right['image_sha256']
        assert left['preprocessing']['sent_sha256']==right['preprocessing']['sent_sha256']
    live_rows = {m:[] for m in MODES}
    for record in suite['live_runs']:
        directory = OUT/'live'/Path(record['directory']).name
        session = read(directory/'session.json')
        rows = [json.loads(s) for s in (directory/'responses.jsonl').read_text(encoding='utf-8').splitlines()]
        assert session['start_seconds'] in (603,1023)
        assert session['failures']==0 and session['worker_exit_code']==0
        assert session['precision']=='INT4_AWQ_W4A16_group128'
        assert session['image_edge']==512 and session['temperature']==0 and session['reuse_context'] is False
        for row in rows:
            assert row['success'] and row['states']==states_from_calls(row['raw_calls'],session['path_mode'])
        live_rows[session['path_mode']].extend(rows)
        summary['live'].append(dict(mode=session['path_mode'],start_seconds=session['start_seconds'],
            displayed_frames=session['displayed_frames'],late_skipped_frames=session['late_skipped_frames'],
            playback_wall_seconds=session['playback_wall_seconds'],results=len(rows),failures=0,
            timings={key:stats([r[key] for r in rows]) for key in
                ('pipeline_ms','frame_to_output_ms','inference_ms','preprocess_ms')}))
    summary['live_combined'] = {m:{k:stats([r[k] for r in rows]) for k in
        ('pipeline_ms','frame_to_output_ms','inference_ms','preprocess_ms')} for m,rows in live_rows.items()}
    summary['people_equipment_same_between_modes'] = all(
        a['states'][key]==b['states'][key] for a,b in zip(first['simple'],first['path_ensemble_v1']) for key in ('people','equipment'))
    summary['blocked_reference_event_groups']=sorted({r['event_group'] for r in refs if r['path_reference']=='blocked_suspected'})
    summary['examples']={}
    for mode in MODES:
        summary['examples'][mode]={
            'missed_block':[r['number'] for r,p in zip(refs,first[mode]) if r['path_reference']=='blocked_suspected' and p['states']['path']!='blocked_suspected'],
            'false_block':[r['number'] for r,p in zip(refs,first[mode]) if r['path_reference']=='clear' and p['states']['path']=='blocked_suspected'],
            'unknown_reference_predictions':dict(Counter(p['states']['path'] for r,p in zip(refs,first[mode]) if r['path_reference']=='unknown'))}
    write(OUT/'summary.json',summary)
    csvrows=[]
    for i,ref in enumerate(refs):
        row = {k:ref[k] for k in ('number','seconds','cohort','event_group','path_reference','confidence','reason','file','image_sha256')}
        for mode in MODES:
            row[mode] = first[mode][i]['states']['path']
            row[mode+'_correct'] = row[mode]==ref['path_reference']
            row[mode+'_pipeline_mean_ms'] = statistics.mean(run['predictions'][i]['pipeline_ms'] for run in all_runs[mode])
        csvrows.append(row)
    with (OUT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(csvrows[0]))
        writer.writeheader();writer.writerows(csvrows)
    make_report(summary,refs,first,csvrows)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

def make_report(summary,refs,first,csvrows):
    pct = lambda v:'—' if v is None else f'{v*100:.1f}%'
    old=summary['modes']['simple']['subsets']['all']
    new=summary['modes']['path_ensemble_v1']['subsets']['all']
    realtime=summary['live_combined']['path_ensemble_v1']['pipeline_ms']
    filetime=summary['modes']['path_ensemble_v1']['timings']['file_to_output_ms']
    conclusion=(f"새 45장에서는 차단 검출이 {old['blocked_correct']}/{old['blocked_total']} → {new['blocked_correct']}/{new['blocked_total']}, "
        f"정상 통로 오차단이 {old['normal_false_block']}/{old['normal_total']} → {new['normal_false_block']}/{new['normal_total']}이었다. "
        +('두 지표의 동시 개선이 재현되었다. ' if new['blocked_recall']>old['blocked_recall'] and new['normal_false_block_rate']<old['normal_false_block_rate'] else '기존 50장에서의 두 지표 개선은 이번 새 표본에서 재현되지 않았다. ')
        +f"개선 설정의 전체 경로 정확도는 {new['correct']}/{new['count']} ({pct(new['accuracy'])}). "
        +f"실제 영상 전처리+전체 추론 평균은 {realtime['mean']/1000:.3f}초로 평균 0.7초 목표를 {'충족' if realtime['mean']<=700 else '미충족'}했다. "
        +f"단, 4K PNG 파일 읽기·디코딩을 포함한 이미지 시험은 평균 {filetime['mean']/1000:.3f}초로 0.7초를 {'초과' if filetime['mean']>700 else '충족'}했다. "
        +'평균 목표 충족과 모든 응답이 0.7초 이내인 것은 다르며 아래에 P95·최대도 공개한다.')
    s = ['# 새 영상 구간 검증 결과 — 2026-10-15','',
        conclusion,'',
        '기존 50장과 다른 시간의 AIHub S_I_051 영상 10:09–26:21에서 추출한 45장. 동일 장소·동일 영상의 시간 분리 검증이며 새 현장 일반화 시험은 아니다.',
        '정답은 모델 응답을 보기 전에 작성한 도우미의 임시 시각 판독이다. 사용자 승인 정답은 아니며, 전체 화면과 판독 이유를 아래 갤러리에서 확인할 수 있다. 평가 중 프롬프트·보정값·해상도·모델을 바꾸지 않았다.','',
        '| 평가 집합 | 설정 | 차단 검출 | 정상 통로→차단 오판 | 정상 정답 | 전체 경로 정답 |',
        '|---|---|---:|---:|---:|---:|']
    cohort_names={'all':'전체45장','systematic':'고정 간격33장','event_neighborhood':'이벤트 주변12장','high_confidence':'판독 확실한 장면'}
    for cohort in cohort_names:
        for mode in MODES:
            v=summary['modes'][mode]['subsets'][cohort]
            s.append(f"|{cohort_names[cohort]}|{NAMES[mode]}|{v['blocked_correct']}/{v['blocked_total']} ({pct(v['blocked_recall'])})|{v['normal_false_block']}/{v['normal_total']} ({pct(v['normal_false_block_rate'])})|{v['normal_correct']}/{v['normal_total']}|{v['correct']}/{v['count']} ({pct(v['accuracy'])})|")
    s += ['', '차단 검출률은 기준 차단 중 차단으로 응답한 비율이다. 정상 오차단률은 기준 정상 중 차단으로 응답한 비율이다. 정상에서 unknown 응답은 오차단에는 포함되지 않지만 전체 정확도에서는 오답이다. 전체 정확도는 unknown 기준 장면도 포함한다.',
        '33장은 사전 고정한 30초 간격 추출, 12장은 원본 영상에서 골라낸 6개 이벤트의 앞뒤 6초다. 이벤트 주변 프레임은 서로 연관되므로 45개 독립 사건으로 해석하지 않는다. 판독 확실한 장면 결과는 사전 confidence=high인 부분집합이며, 나머지는 판독 경계 사례다.','',
        '## 실제 실패 장면','',
        f"차단 기준 14장은 {len(summary['blocked_reference_event_groups'])}개 이벤트에 속한다. 기존 차단 놓침 번호: {summary['examples']['simple']['missed_block']}. 개선 차단 놓침 번호: {summary['examples']['path_ensemble_v1']['missed_block']}.",
        f"기존 정상 오차단 번호: {summary['examples']['simple']['false_block']}. 개선 정상 오차단 번호: {summary['examples']['path_ensemble_v1']['false_block']}.",
        '21번(17:21)은 지게차 왼쪽의 열린 통로가 보이는 장면이다. 개선 설정의 원문은 path_route=clear, path_near=yes였고, 어느 질문이든 차단이면 차단으로 합치는 규칙 때문에 최종 blocked_suspected가 되었다. 19·20·43·44번 지게차 장면은 path_route=clear, path_near=no여서 두 질문 모두 차단을 놓쳤다.',
        f"통로 판단 불가 기준 10장의 응답 분포: 기존 {summary['examples']['simple']['unknown_reference_predictions']}, 개선 {summary['examples']['path_ensemble_v1']['unknown_reference_predictions']}. 이 10장을 제외하지 않고 전체 정확도에 포함했다.",
        '지게차가 통로를 가로지르거나 중앙을 점유한 17:09·17:15·26:09·26:15 장면의 기준은 경계 판독(medium)이므로 원본 화면과 함께 검토해야 한다.','',
        '## 속도', '', '| 실행 | 설정 | 응답 수 | 평균 | P95 | 최대 | 0.7초 초과 |', '|---|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        for key,label in [('pipeline_ms','이미지: 전처리+전체 추론'),('file_to_output_ms','이미지: 파일 읽기·디코딩 포함')]:
            v=summary['modes'][mode]['timings'][key]
            s.append(f"|{label} (3회)|{NAMES[mode]}|{v['count']}|{v['mean']/1000:.3f}s|{v['p95']/1000:.3f}s|{v['max']/1000:.3f}s|{v['over_700']}/{v['count']}|")
        for key,label in [('pipeline_ms','실제 영상: 전처리+전체 추론'),('frame_to_output_ms','실제 영상: 프레임→터미널 응답 수신')]:
            v=summary['live_combined'][mode][key]
            s.append(f"|{label}|{NAMES[mode]}|{v['count']}|{v['mean']/1000:.3f}s|{v['p95']/1000:.3f}s|{v['max']/1000:.3f}s|{v['over_700']}/{v['count']}|")
    s += ['', '모델 로딩·입력 검증·채점·저장은 시간에서 제외했다. 첫 응답은 포함했다. 이미지 시험은 원본 4K PNG를 매번 읽어 전체 프레임을 512×288로 축소했다. 실제 영상은 디코딩된 최신 프레임부터 시작하는 기존 실시간 파이프라인을 그대로 사용했다. 사람·운반장비·경로의 모든 질의 시간이며 경로만의 추론 시간이 아니다.','',
        '| 실제 재생 구간 | 설정 | 표시 프레임 | 늦어 건너뛴 프레임 | 응답 수 | 평균 처리 | 평균 프레임→출력 |', '|---|---|---:|---:|---:|---:|---:|']
    for run in summary['live']:
        start=int(run['start_seconds']); t=run['timings']
        s.append(f"|{start//60:02d}:{start%60:02d}부터30초|{NAMES[run['mode']]}|{run['displayed_frames']}|{run['late_skipped_frames']}|{run['results']}|{t['pipeline_ms']['mean']/1000:.3f}s|{t['frame_to_output_ms']['mean']/1000:.3f}s|")
    s += ['', '## 재현·검산','',
        '- 동일 45장에 설정별 독립 프로세스 3회. 실행 순서: 기존→개선, 개선→기존, 기존→개선.',
        '- 정확도 표는 첫 회의 이미지별 1개 응답으로 계산했다. 반복 측정 수를 정확도 표본 수에 더하지 않았다.',
        '- 동일 이미지의 512×288 실제 모델 입력 해시가 두 설정에서 일치한다.',
        '- 모든 응답의 원문·질의·보정값과 최종 상태 결합을 재검산했다. 코드 해시가 사전 고정값과 일치한다.',
        '- 모델: Qwen3-VL-2B-Instruct INT4 AWQ W4A16 group128, TensorRT Edge-LLM, Jetson Orin NX16GB, 40W. T=0, seed=1, KV 문맥 재사용 없음.',
        f"- 경로 반복 결과 불일치: 기존 {summary['modes']['simple']['repeat_disagreement']}, 개선 {summary['modes']['path_ensemble_v1']['repeat_disagreement']}.",
        '- 사람·운반장비는 실제로 함께 추론했지만 이번 시험의 시각 정답은 경로만 작성했으므로 두 항목의 신규 정확도는 주장하지 않는다.',
        f"- 기준 파일 SHA256: {summary['annotations_sha256']}",
        '- 사람과 가까운 물체가 있는 경계 장면은 사용자 검토가 필요하다. 이 표본만으로 통계적으로 유의한 개선이나 다른 현장 성능을 확정할 수 없다.','',
        '전체 장면: results/video_holdout_20261015/report.html · 상세 CSV: comparison.csv · 원문: 각 설정/pass1~3/predictions.json 및 live/*/responses.jsonl.']
    report='\n'.join(s)+'\n'
    (ROOT/'reports/video_holdout_2026-10-15.md').write_text(report,encoding='utf-8')
    cards=[]
    for ref,row in zip(refs,csvrows):
        number=ref['number']; seconds=ref['seconds']
        predtext=[]
        for mode in MODES:
            state=row[mode]; good=state==ref['path_reference']
            predtext.append(f'<p class="{"ok" if good else "bad"}">{NAMES[mode]}: {LABELS[state]} · {"정답" if good else "오답"} · 평균 {row[mode+"_pipeline_mean_ms"]/1000:.3f}초</p>')
        preview='../../data/video_holdout_20261015/'+ref['preview']
        full='../../data/video_holdout_20261015/'+ref['file']
        tags=[]
        if not row['path_ensemble_v1_correct']:tags.append('wrong')
        if row['path_reference']=='clear' and row['path_ensemble_v1']=='blocked_suspected':tags.append('falseblock')
        if row['path_reference']=='blocked_suspected' and row['path_ensemble_v1']!='blocked_suspected':tags.append('miss')
        cards.append(f'<article data-tags="{" ".join(tags)}"><h3>#{number:02d} · {seconds//60:02d}:{seconds%60:02d} · {"고정 간격" if ref["cohort"]=="systematic" else "이벤트 주변"}</h3><a href="{full}"><img loading="lazy" src="{preview}" alt="장면 {number}"></a><p><b>사전 기준: {LABELS[ref["path_reference"]]}</b> · 판독 {"확실" if ref["confidence"]=="high" else "경계 사례"}</p><p>{html.escape(ref["reason"])}</p>{"".join(predtext)}</article>')
    # 요약은 텍스트 그대로 포함하여 표·수치의 이중 구현을 피한다.
    tablerows=[]
    for mode in MODES:
        v=summary['modes'][mode]['subsets']['all']; t=summary['live_combined'][mode]
        tablerows.append(f"<tr><td>{NAMES[mode]}</td><td>{v['blocked_correct']}/{v['blocked_total']} ({pct(v['blocked_recall'])})</td><td>{v['normal_false_block']}/{v['normal_total']} ({pct(v['normal_false_block_rate'])})</td><td>{v['correct']}/{v['count']} ({pct(v['accuracy'])})</td><td>{t['pipeline_ms']['mean']/1000:.3f}초</td><td>{t['frame_to_output_ms']['mean']/1000:.3f}초</td></tr>")
    table='<div style="overflow:auto"><table><thead><tr><th>설정</th><th>차단 검출</th><th>정상→차단 오판</th><th>전체 경로 정답</th><th>실시간 평균 처리</th><th>평균 프레임→출력</th></tr></thead><tbody>'+''.join(tablerows)+'</tbody></table></div>'
    controls='<nav><button data-filter="">전체 45장</button><button data-filter="wrong">개선 설정 오답</button><button data-filter="falseblock">정상 오차단</button><button data-filter="miss">차단 놓침</button></nav>'
    script='<script>document.querySelectorAll("button[data-filter]").forEach(b=>b.onclick=()=>{const f=b.dataset.filter;document.querySelectorAll("article").forEach(a=>a.hidden=!!f&&!a.dataset.tags.split(" ").includes(f));});</script>'
    page='<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>새 영상 구간 경로 검증</title><style>body{font-family:Malgun Gothic,sans-serif;background:#f4f6f8;color:#18242f;margin:28px}h1{font-size:28px}.intro{background:white;padding:20px;border-radius:12px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:20px}article{background:white;padding:18px;border-radius:12px}article[hidden]{display:none}img{width:100%;height:auto}p{line-height:1.6;margin:8px 0}.ok{color:#087344}.bad{color:#b72e26}pre{white-space:pre-wrap;font:14px/1.7 Malgun Gothic,sans-serif;overflow-wrap:anywhere}a{color:#175a9e}table{border-collapse:collapse;width:100%;margin:22px 0}th,td{text-align:left;border-bottom:1px solid #dbe2e8;padding:14px;white-space:nowrap}button{font:16px Malgun Gothic;padding:12px;margin:0 8px 18px 0;background:white;border:1px solid #b4c4d1;border-radius:8px;cursor:pointer}</style><h1>새 영상 구간: 기존·개선 비교</h1><div class="intro"><p><b>'+html.escape(conclusion)+'</b></p><p>사전 시각 판독 기준과 전체 45장. 사용자 미승인 임시 정답이며, 이미지를 누르면 원본 4K PNG를 엽니다.</p>'+table+'<a href="comparison.csv">CSV 상세 결과</a> · <a href="summary.json">JSON 집계</a><details><summary>전체 측정 결과·구간별 표·해석 범위</summary><pre>'+html.escape(report)+'</pre></details></div><h2>장면별 실제 결과</h2>'+controls+'<div class="grid">'+''.join(cards)+'</div>'+script+'</html>'
    (OUT/'report.html').write_text(page,encoding='utf-8')
    make_figure(summary,refs,csvrows)

def make_figure(summary,refs,rows):
    from PIL import Image, ImageDraw, ImageFont
    fontpath='C:/Windows/Fonts/malgun.ttf'
    font=lambda size:ImageFont.truetype(fontpath,size)
    canvas=Image.new('RGB',(1600,1660),'#f4f6f8'); d=ImageDraw.Draw(canvas)
    d.text((36,20),'새 영상 구간 검증 · 사전 고정 기준 45장',font=font(36),fill='#142b40')
    d.text((36,76),'기존 50장 제외 · 같은 AIHub 영상의 다른 시간 · 사용자 미승인 임시 시각 정답',font=font(22),fill='#54616d')
    for col,mode in enumerate(MODES):
        x=36+col*780; v=summary['modes'][mode]['subsets']['all']; speed=summary['live_combined'][mode]['pipeline_ms']
        d.rounded_rectangle((x,120,x+748,327),radius=14,fill='white')
        d.text((x+22,134),NAMES[mode],font=font(29),fill='#142b40')
        lines=[f"차단 검출 {v['blocked_correct']}/{v['blocked_total']} ({v['blocked_recall']*100:.1f}%)",
            f"정상→차단 오판 {v['normal_false_block']}/{v['normal_total']} ({v['normal_false_block_rate']*100:.1f}%)",
            f"전체 경로 정답 {v['correct']}/{v['count']} ({v['accuracy']*100:.1f}%)",
            f"실제 영상 평균 처리 {speed['mean']/1000:.3f}초 / P95 {speed['p95']/1000:.3f}초"]
        for j,line in enumerate(lines):d.text((x+22,179+j*32),line,font=font(23),fill='#203b50')
    file_old=summary['modes']['simple']['timings']['file_to_output_ms']['mean']/1000
    file_new=summary['modes']['path_ensemble_v1']['timings']['file_to_output_ms']['mean']/1000
    d.text((36,330),f'4K PNG 파일 읽기·디코딩 포함: 기존 {file_old:.3f}초 / 개선 {file_new:.3f}초 (평균)',font=font(20),fill='#54616d')
    changed=[r['number'] for r in rows if r['simple_correct']!=r['path_ensemble_v1_correct']]
    gain=[n for n in changed if rows[n-1]['path_ensemble_v1_correct']]
    loss=[n for n in changed if rows[n-1]['simple_correct']]
    picks=[]
    # 개선과 악화 사례를 모두 포함하고, 실패와 정상 사례로 나머지를 채운다.
    for group in [gain,loss,[r['number'] for r in rows if r['path_reference']=='blocked_suspected' and not r['path_ensemble_v1_correct']],
                  [r['number'] for r in rows if r['path_reference']=='clear' and r['path_ensemble_v1_correct']],
                  [r['number'] for r in rows if r['path_reference']=='blocked_suspected' and r['path_ensemble_v1_correct']],
                  list(range(1,46))]:
        for n in group:
            if n not in picks:
                picks.append(n);break
        if len(picks)>=4:break
    for index,n in enumerate(picks[:4]):
        ref=refs[n-1];row=rows[n-1]; x=36+(index%2)*780;y=356+(index//2)*630
        picture=Image.open(DATA/ref['preview']).convert('RGB').resize((748,421),Image.Resampling.LANCZOS)
        canvas.paste(picture,(x,y))
        d.rectangle((x,y+421,x+748,y+598),fill='white')
        sec=ref['seconds']
        lines=[f"#{n:02d}  {sec//60:02d}:{sec%60:02d}  기준: {LABELS[ref['path_reference']]}",
            f"기존: {LABELS[row['simple']]}  →  개선: {LABELS[row['path_ensemble_v1']]}",
            f"판독: {'확실' if ref['confidence']=='high' else '경계 사례'} · 원본/설명은 전체 결과에 포함"]
        for j,line in enumerate(lines): d.text((x+14,y+435+j*44),line,font=font(23),fill='#183348')
    d.text((36,1620),'45장은 독립 사건 45건이 아니며, 신규 현장 일반화나 물리적 통과 가능성을 보장하지 않습니다.',font=font(21),fill='#54616d')
    canvas.save(OUT/'summary.png')

if __name__=='__main__':
    main()
