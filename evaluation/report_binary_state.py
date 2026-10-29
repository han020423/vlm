"""새 이진 경로 구현의 실제 응답을 검산하고 두 평가 집합의 결과를 공개한다."""
from collections import Counter
from datetime import datetime
import csv,hashlib,html,json,math
from pathlib import Path
import statistics,sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.fast_queries import states_from_calls,query_settings,query_policy
from evaluation.run_fast_state_matrix import score

DATA=ROOT/'data/video_binary_holdout_20261015'
OUT=ROOT/'results/path_binary_20261015'
MODES=('simple','path_binary_v1')
NAMES={'simple':'기존 속도형','path_binary_v1':'정상/차단 이진형'}
FIELDS=('people','equipment','path')
FIELD_KO={'people':'사람','equipment':'운반장비','path':'경로'}
LABELS={'present':'있음','not_observed':'없음','unknown':'판단 불가','unavailable':'평가 불가','clear':'정상','blocked_suspected':'차단','failed':'실행 실패'}

def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def stats(values):
    values=sorted(values)
    return dict(count=len(values),mean=statistics.mean(values),p50=statistics.median(values),
        p95=values[math.ceil(len(values)*.95)-1],max=max(values),over_700=sum(x>700 for x in values))

def rates(scored):
    results={}
    for field in FIELDS:
        matrix=scored['confusion'][field]
        positive='blocked_suspected' if field=='path' else 'present'
        negative='clear' if field=='path' else 'not_observed'
        tp=matrix.get(positive,{}).get(positive,0);p=sum(matrix.get(positive,{}).values())
        fp=matrix.get(negative,{}).get(positive,0);n=sum(matrix.get(negative,{}).values())
        results[field]=dict(positive_correct=tp,positive_total=p,positive_recall=tp/p if p else None,
                           negative_false_positive=fp,negative_total=n,false_positive_rate=fp/n if n else None)
    return results

def main():
    freeze=read(DATA/'freeze.json');suite=read(OUT/'suite.json')
    assert suite['completed'] and suite['tests_passed']
    assert suite['freeze']==freeze and suite['source_video_sha256']==freeze['video_sha256']
    assert suite['final_source_sha256']==freeze['frozen_source_sha256']
    display_fix=read(OUT/'post_validation_fix.json') if (OUT/'post_validation_fix.json').exists() else None
    for name,digest in freeze['frozen_source_sha256'].items():
        if sha(ROOT/name)==digest:continue
        assert name=='scripts/run_video_vlm.py' and display_fix
        assert display_fix['source_before_sha256']==digest and display_fix['source_after_sha256']==sha(ROOT/name)
        snapshot=ROOT/'.cache/binary_deploy_20261015/run_video_vlm.py'
        assert sha(snapshot)==digest
        replacement=display_fix['exact_text_replacement']
        assert (ROOT/name).read_text(encoding='utf-8')==snapshot.read_text(encoding='utf-8').replace(replacement['old'],replacement['new'])
    summary=dict(freeze=freeze,new_inference_performed=True,first_request_included=True,
        frozen_before_new60_inference=True,production_source_verified=True,post_validation_display_fix=display_fix,datasets={},live=[])
    first={};refs={};annotation_paths={}
    for dataset in ('old50','new60'):
        path=ROOT/freeze['datasets'][dataset]['annotations'];assert sha(path)==freeze['datasets'][dataset]['annotations_sha256']
        annotations=read(path);refs[dataset]=annotations['images'];annotation_paths[dataset]=path
        summary['datasets'][dataset]=dict(reference_status=annotations.get('reference_status',annotations.get('review_status')),
            counts={f:dict(Counter(r['expected_states'][f] for r in annotations['images'])) for f in FIELDS},modes={})
        first[dataset]={}
        for mode in MODES:
            runs=[read(OUT/dataset/mode/f'pass{n}'/'predictions.json') for n in (1,2,3)]
            for run in runs:
                assert run['freeze_sha256']==sha(DATA/'freeze.json') and run['annotations_sha256']==sha(path)
                assert run['queries']==json.loads(json.dumps(query_settings(mode))) and run['policy']==query_policy(mode)
                assert datetime.fromisoformat(run['started_at'])>datetime.fromisoformat(freeze['created_at'])
                assert len(run['predictions'])==len(annotations['images'])
                for ref,row in zip(annotations['images'],run['predictions']):
                    assert ref['number']==row['image_number'] and ref['image_sha256']==row['image_sha256']
                    assert row['success'] and row['states']==states_from_calls(row['raw_calls'],mode)
                    assert len(row['raw_calls'])==3
                    assert all(not c['word_bias'] and not c['logit_bias'] for c in row['raw_calls'])
                    assert max(row['preprocessing']['sent_size'])<=512
                    assert row['file_to_output_ms']>=row['pipeline_ms']>=row['inference_ms']>0
                    if mode=='path_binary_v1':assert row['states']['path'] in ('clear','blocked_suspected')
            rows=runs[0]['predictions'];first[dataset][mode]=rows
            scored=score(rows,annotations);assert scored==runs[0]['score']
            changed={f:[ref['number'] for i,ref in enumerate(annotations['images'])
                if len({run['predictions'][i]['states'][f] for run in runs})>1] for f in FIELDS}
            repeated=[r for run in runs for r in run['predictions']]
            subsets={}
            if dataset=='new60':
                for f in FIELDS:
                    selected=[i for i,r in enumerate(annotations['images']) if r['confidence'][f]=='high']
                    subsets[f]=dict(count=len(selected),correct=sum(rows[i]['states'][f]==annotations['images'][i]['expected_states'][f] for i in selected))
            summary['datasets'][dataset]['modes'][mode]=dict(score=scored,rates=rates(scored),
                repeat_disagreement=changed,high_confidence=subsets,
                incorrect={f:[r['number'] for r,p in zip(annotations['images'],rows) if r['expected_states'][f]!=p['states'][f]] for f in FIELDS},
                timings={k:stats([r[k] for r in repeated]) for k in ('pipeline_ms','file_to_output_ms','preprocess_ms','decode_ms','inference_ms')},
                pass_pipeline_means=[statistics.mean(r['pipeline_ms'] for r in run['predictions']) for run in runs])
        left=first[dataset]['simple'];right=first[dataset]['path_binary_v1']
        assert all(a['preprocessing']['sent_sha256']==b['preprocessing']['sent_sha256'] for a,b in zip(left,right))
        summary['datasets'][dataset]['same_people_equipment_between_modes']=all(a['states'][f]==b['states'][f] for a,b in zip(left,right) for f in ('people','equipment'))
        make_gallery(dataset,annotations,first[dataset],summary['datasets'][dataset],path)
    assert not {r['image_sha256'] for r in refs['old50']}.intersection(r['image_sha256'] for r in refs['new60'])
    live_rows={mode:[] for mode in MODES}
    for record in suite['live_runs']:
        directory=OUT/'live'/Path(record['directory']).name
        session=read(directory/'session.json')
        rows=[json.loads(s) for s in (directory/'responses.jsonl').read_text(encoding='utf-8').splitlines()]
        mode=session['path_mode']
        assert session['video'].endswith('/S_I_050_Video.mp4') and session['start_seconds'] in (540,960)
        assert session['failures']==0 and session['worker_exit_code']==0
        assert session['image_edge']==512 and session['temperature']==0 and session['reuse_context'] is False
        for r in rows:
            assert r['success'] and r['states']==states_from_calls(r['raw_calls'],mode)
            if mode=='path_binary_v1':assert r['states']['path'] in ('clear','blocked_suspected')
        live_rows[mode].extend(rows)
        summary['live'].append(dict(mode=mode,start_seconds=session['start_seconds'],count=len(rows),
            displayed_frames=session['displayed_frames'],late_skipped_frames=session['late_skipped_frames'],
            timings={k:stats([r[k] for r in rows]) for k in ('pipeline_ms','inference_ms','preprocess_ms','frame_to_output_ms')}))
    summary['live_combined']={m:{k:stats([r[k] for r in rows]) for k in
        ('pipeline_ms','inference_ms','preprocess_ms','frame_to_output_ms')} for m,rows in live_rows.items()}
    summary['target_pass']={d:dict(each_field_accuracy70=summary['datasets'][d]['modes']['path_binary_v1']['score']['each_field_70_pass'],
        mean_pipeline700=summary['datasets'][d]['modes']['path_binary_v1']['timings']['pipeline_ms']['mean']<=700,
        mean_file_to_output700=summary['datasets'][d]['modes']['path_binary_v1']['timings']['file_to_output_ms']['mean']<=700) for d in ('old50','new60')}
    summary['target_pass']['live_mean_pipeline700']=summary['live_combined']['path_binary_v1']['pipeline_ms']['mean']<=700
    write(OUT/'summary.json',summary)
    make_report(summary)
    make_figure(summary,refs,first,annotation_paths)
    print(json.dumps(dict(target_pass=summary['target_pass'],datasets=summary['datasets'],live=summary['live_combined']),ensure_ascii=False,indent=2))

def make_gallery(dataset,annotations,predictions,summary,annotation_path):
    directory=OUT/dataset
    rows=[];cards=[]
    for i,ref in enumerate(annotations['images']):
        row=dict(number=ref['number'],file=str((annotation_path.parent/ref['file']).resolve()))
        descriptions=[]
        for f in FIELDS:
            row[f+'_reference']=ref['expected_states'][f]
            for mode in MODES:row[mode+'_'+f]=predictions[mode][i]['states'][f]
            descriptions.append('<tr><th>'+FIELD_KO[f]+'</th>'+''.join('<td>'+LABELS[v]+'</td>' for v in
                (ref['expected_states'][f],predictions['simple'][i]['states'][f],predictions['path_binary_v1'][i]['states'][f]))+'</tr>')
        rows.append(row)
        source=(annotation_path.parent/ref.get('preview',ref['file'])).resolve()
        import os
        relative=os.path.relpath(source,directory).replace('\\','/')
        full=os.path.relpath(annotation_path.parent/ref['file'],directory).replace('\\','/')
        reason=ref.get('reasons',ref.get('expected_states'))
        raw={mode:predictions[mode][i]['raw_calls'] for mode in MODES}
        confidence=' · '.join(FIELD_KO[f]+': '+ref.get('confidence',{}).get(f,'사용자 확정 기준') for f in FIELDS)
        seconds=ref.get('seconds');stamp=f" · {seconds//60:02d}:{seconds%60:02d}" if seconds is not None else ''
        cards.append(f'<article><h3>#{ref["number"]:02d}{stamp}</h3><a href="{full}"><img loading="lazy" src="{relative}" alt="평가 장면 {ref["number"]}"></a><table><tr><th>항목</th><th>기준</th><th>기존</th><th>이진형</th></tr>{"".join(descriptions)}</table><p>{html.escape(confidence)}</p><details><summary>판독 이유·모델 원문</summary><pre>{html.escape(json.dumps(dict(reasons=reason,raw_calls=raw),ensure_ascii=False,indent=2))}</pre></details></article>')
    with (directory/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    title='새 영상 S_I_050 · 60장' if dataset=='new60' else '기존 확정 사진 · 50장'
    table=accuracy_table({dataset:summary})
    warning='추론 전에 작성한 도우미 임시 시각 판독이며 사용자 승인 정답은 아닙니다.' if dataset=='new60' else '기존 사용자 확정 정답을 수정하지 않고 채점했습니다.'
    page=page_start(title)+f'<p>{warning}</p><p>원본 이미지를 누르면 전체 크기로 엽니다. 정확도는 첫 회의 이미지별 응답으로 계산했습니다.</p><a href="../report.html">전체 결과</a> · <a href="comparison.csv">CSV</a>'+table+'<div class="grid">'+''.join(cards)+'</div></html>'
    (directory/'report.html').write_text(page,encoding='utf-8')

def page_start(title):
    return '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>body{font:16px/1.7 Malgun Gothic,sans-serif;margin:28px;background:#f3f6f8;color:#183246}article,section{background:white;padding:20px;border-radius:12px;margin:18px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,500px),1fr));gap:20px}img{width:100%}table{border-collapse:collapse;background:white;width:100%;margin:20px 0}td,th{border-bottom:1px solid #ddd;padding:12px;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#175a9e}.scroll{overflow:auto}</style><h1>'+title+'</h1>'

def accuracy_table(datasets):
    rows=[]
    for dataset,s in datasets.items():
        for mode,v in s['modes'].items():
            values=[('새60장' if dataset=='new60' else '기존50장'),NAMES[mode]]
            values += [f"{v['score']['correct'][f]}/{v['score']['requests']} ({v['score']['accuracy'][f]*100:.1f}%)" for f in FIELDS]
            rows.append('<tr>'+''.join('<td>'+x+'</td>' for x in values)+'</tr>')
    return '<div class="scroll"><table><thead><tr><th>평가 집합</th><th>설정</th><th>사람</th><th>운반장비</th><th>경로</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'

def make_report(summary):
    lines=['# 정상/차단 이진 경로 구현·검증 — 2026-10-15','',
        '기존 속도형의 사람·장비 질문을 그대로 유지하고 경로 질문 하나를 clear/blocked 두 단어로 제한했다. 선반·벽·작업대로 진행 공간이 끝나는 장면도 차단에 포함하며, 옆 연결 통로가 열려 있으면 정상으로 판단한다. 질의는 프레임당 3회이며 보정값·추가 경로 질문·가중치 변경은 없다.',
        '기존 내부 상태값 clear/blocked_suspected는 유지하고 이 모드의 터미널 경로 표시는 정상/차단으로 바꿨다. 사람·장비의 unknown 및 파일 읽기·추론 실패 처리는 유지한다.',
        '사용자가 요청한 이전 45장 중 9번은 별도 수정본에서 차단으로 확정했다. 그 45장은 이번 새 검증에 포함하지 않았다.','',
        '## 정확도','', '| 평가 | 설정 | 사람 | 운반장비 | 경로 |', '|---|---|---:|---:|---:|']
    for dataset,s in summary['datasets'].items():
        for mode,v in s['modes'].items():
            fields=[f"{v['score']['correct'][f]}/{v['score']['requests']} ({v['score']['accuracy'][f]*100:.1f}%)" for f in FIELDS]
            lines.append('| '+('새 영상60장' if dataset=='new60' else '기존 확정50장')+' | '+NAMES[mode]+' | '+' | '.join(fields)+' |')
    new=summary['datasets']['new60']['modes']['path_binary_v1']['rates']['path']
    old=summary['datasets']['new60']['modes']['simple']['rates']['path']
    lines += ['', f"새60장 차단 검출은 기존 {old['positive_correct']}/{old['positive_total']} → 이진형 {new['positive_correct']}/{new['positive_total']}, 정상 오차단은 {old['negative_false_positive']}/{old['negative_total']} → {new['negative_false_positive']}/{new['negative_total']}였다. 이진형은 차단 누락을 줄였지만 정상 오차단을 늘렸다. 전체 경로70%라는 최소 목표 충족을 두 오류의 동시 개선으로 해석하면 안 된다."]
    lines += ['', '새60장은 AIHub S_I_050 00:15부터 30초 간격으로 고정 추출했다. 기존 50장의 AIHub 이미지와 이전 45장은 S_I_049/051/052이며 S_I_050과 다르다. 같은 산업시설 계열이므로 독립 새 현장 검증은 아니다.',
        '새60장의 정답은 두 모드 추론 전에 4K 프레임에서 생성한 연락판과 1280px 확대 미리보기로 작성한 도우미 임시 판독이다. 항목별 경계 판독은 medium으로 표시하고 전체 갤러리에 공개했다. 기존50장은 사용자 확정 정답을 그대로 사용했다.',
        '반복 3회는 속도·일치성 확인용이다. 정확도 표는 첫 회 이미지별 1개 응답으로 계산했다. 정답을 프롬프트에 넣거나 새60장 결과를 보고 프롬프트를 수정하지 않았다.','',
        '| 평가 | 항목 | 양성 검출 | 음성을 양성으로 오판 |', '|---|---|---:|---:|']
    for dataset,s in summary['datasets'].items():
        v=s['modes']['path_binary_v1']
        for f,r in v['rates'].items():
            lines.append(f"|{dataset}|{FIELD_KO[f]}|{r['positive_correct']}/{r['positive_total']}|{r['negative_false_positive']}/{r['negative_total']}|")
    lines += ['', '양성은 사람·장비의 있음, 경로의 차단이다. 음성은 사람·장비의 미관찰, 경로의 정상이다. unknown 기준/응답은 전체 정확도에 포함하되 양성/음성 표에는 별도 클래스다.','',
        '## 전처리 포함 지연','', '| 입력·범위 | 설정 | 응답 수 | 평균 | P95 | 최대 | 0.7초 초과 |', '|---|---|---:|---:|---:|---:|---:|']
    for dataset,s in summary['datasets'].items():
        for mode,v in s['modes'].items():
            for key,label in [('pipeline_ms','디코딩 후 전처리+3항목 추론'),('file_to_output_ms','파일 읽기·디코딩 포함')]:
                t=v['timings'][key]
                lines.append(f"|{dataset} {label}|{NAMES[mode]}|{t['count']}|{t['mean']/1000:.3f}초|{t['p95']/1000:.3f}초|{t['max']/1000:.3f}초|{t['over_700']}/{t['count']}|")
    for mode,timings in summary['live_combined'].items():
        for key,label in [('pipeline_ms','실제 영상 전처리+전체 추론'),('frame_to_output_ms','실제 프레임→출력 수신')]:
            t=timings[key]
            lines.append(f"|{label}|{NAMES[mode]}|{t['count']}|{t['mean']/1000:.3f}초|{t['p95']/1000:.3f}초|{t['max']/1000:.3f}초|{t['over_700']}/{t['count']}|")
    lines += ['', 'pipeline은 디코딩된 전체 프레임을 512px로 축소하고 PNG/base64 인코딩한 뒤 사람·장비·경로를 모두 추론하고 해석할 때까지다. 파일 읽기부터의 시간은 별도 열로 공개했다. 모델 로딩·해시 검증·채점·저장은 제외했고 각 프로세스 첫 응답은 포함했다.',
        '실제 영상은 S_I_050 09:00·16:00부터 각각30초, 설정별 두 구간을 실제 Jetson GUI로 재생했다. 최신 프레임만 분석하고 10fps 재생을 유지한다. 프레임→출력 수신은 UI 프로세스가 결과를 받은 시점까지이며 화면 픽셀 표시 시간을 실측한 것은 아니다.','',
        '## 목표 충족 여부','']
    for d,v in summary['target_pass'].items():lines.append(f'- {d}: {v}')
    lines += ['', '## 재현 및 실패 사례','',
        '- Qwen3-VL-2B-Instruct INT4 AWQ W4A16 group128, Jetson Orin NX16GB 40W, TensorRT Edge-LLM. 모델·해상도·양자화는 기존과 동일.',
        '- T=0, seed=1, KV 문맥 재사용 없음. 동일 이미지의 인코더 임베딩은 해당 프레임 3질의 안에서 재사용.',
        '- 설정별 데이터 집합별 새 프로세스 3회. 실행 순서는 기존→이진, 이진→기존, 기존→이진. 다른 설정 사이에 이미지 인코더 캐시를 공유하지 않음.',
        '- 원본 이미지 해시·모델에 보낸 입력 해시·질의·응답 결합·고정 코드 해시·원본 영상 해시를 검산.',
        '- 기존 정답을 바꾸지 않았고 새60장 기준은 추론 전에 파일 해시로 고정했다.','']
    for d,s in summary['datasets'].items():
        v=s['modes']['path_binary_v1']
        lines += [f"- {d} 이진형 오답 번호: {v['incorrect']}",f"- {d} 항목별 3회 결과 불일치: {v['repeat_disagreement']}"]
    lines += ['', '## 실행','', 'Jetson 프로젝트 폴더에서:', '```bash','bash scripts/run_video_fast.sh','```',
        '새 영상으로 재생하려면:', '```bash','bash scripts/run_video_fast.sh --video data/videos/S_I_050_Video.mp4','```',
        '기존 속도형 비교 실행은 `--path-mode simple`을 붙인다. 기본값은 `path_binary_v1`이다.','',
        '실제 사용 프롬프트와 원문은 각 실행의 predictions.json, 응답은 responses.jsonl, 설치 백업 경로는 deployment.json에 보존했다.']
    lines += ['', '## 실제 경로 프롬프트','', '```text',query_settings('path_binary_v1')[2][1],'```',
        '', '원문은 영어이며 실제 출력 허용값은 clear와 blocked 두 개다. 내부 상태와 기존 파서 호환을 위해 blocked는 blocked_suspected로 저장하고 터미널에서는 차단으로 표시한다.',
        '벤치마크 종료 뒤 MOCK 전용 unknown 표시 호환성을 보완하고 실제 기본 실행을 한 번 더 점검했다. 실제 모델의 프롬프트·허용값·전처리·3회 질의에는 변경이 없다. 해당 확인은 post_validation_fix.json에 보존하며 MOCK 결과는 성능 수치에 포함하지 않았다.']
    report='\n'.join(lines)+'\n'
    (ROOT/'reports/path_binary_2026-10-15.md').write_text(report,encoding='utf-8')
    page=page_start('정상/차단 이진 경로 · 기존50장 + 새60장')
    page+='<section><p>사람·장비 질문은 기존 속도형과 동일하며 경로만 두 상태로 바꿨습니다. 새 추론을 수행했고, 시험 중 프롬프트는 고정했습니다.</p>'
    page+=accuracy_table(summary['datasets'])
    r=summary['datasets']['new60']['modes']['path_binary_v1']['rates']
    page+=f"<p><b>남은 문제: 새60장 정상 통로 {r['path']['negative_total']}장 중 {r['path']['negative_false_positive']}장을 차단으로 오판했습니다. 사람 있음 {r['people']['positive_total']}장 중 {r['people']['positive_correct']}장만 검출했습니다. 전체 정확도와 양성 검출률은 구분해서 봐야 합니다.</b></p>"
    page+='<p>새60장 기준은 추론 전 도우미 임시 판독, 기존50장은 사용자 확정 기준입니다. 상세 화면에 모든 원본·정답·출력을 제공합니다.</p><a href="new60/report.html">새 영상60장 전체 비교</a> · <a href="old50/report.html">기존50장 전체 비교</a> · <a href="summary.json">검산 집계 JSON</a><details open><summary>속도·목표·검증 범위·실행 방법</summary><pre>'+html.escape(report)+'</pre></details></section></html>'
    (OUT/'report.html').write_text(page,encoding='utf-8')

def make_figure(summary,refs,first,paths):
    from PIL import Image,ImageDraw,ImageFont
    font=lambda n:ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',n)
    canvas=Image.new('RGB',(1600,1600),'#f3f6f8');d=ImageDraw.Draw(canvas)
    d.text((35,20),'정상/차단 이진 경로 · 실제 모델 검증',font=font(37),fill='#153349')
    d.text((35,80),'사람·장비 질문 유지 / 경로 질문 1개 / 프레임당 3회 질의 / 전처리 포함',font=font(23),fill='#526673')
    y=135
    for dataset in ('new60','old50'):
        title='새 영상 S_I_050 · 60장 (사전 임시 시각 정답)' if dataset=='new60' else '기존 사진 · 50장 (사용자 확정 정답)'
        d.text((35,y),title,font=font(28),fill='#153349');y+=50
        for col,mode in enumerate(MODES):
            x=35+col*780;v=summary['datasets'][dataset]['modes'][mode];s=v['score']
            d.rounded_rectangle((x,y,x+750,y+190),radius=12,fill='white')
            d.text((x+18,y+10),NAMES[mode],font=font(27),fill='#153349')
            for j,f in enumerate(FIELDS):d.text((x+18,y+55+j*35),f"{FIELD_KO[f]}: {s['correct'][f]}/{s['requests']} · {s['accuracy'][f]*100:.1f}%",font=font(24),fill='#153349')
        y+=215
    speed=summary['live_combined']['path_binary_v1']['pipeline_ms']
    t=summary['datasets']['new60']['modes']['path_binary_v1']['timings']['file_to_output_ms']
    d.text((35,y),f"이진형 실제 영상: 평균 {speed['mean']/1000:.3f}초 / P95 {speed['p95']/1000:.3f}초 / 최대 {speed['max']/1000:.3f}초",font=font(27),fill='#153349');y+=44
    d.text((35,y),f"새 4K PNG 파일 읽기·디코딩 포함 평균 {t['mean']/1000:.3f}초 · 첫 응답 포함",font=font(23),fill='#526673');y+=60
    new=refs['new60'];binary=first['new60']['path_binary_v1']
    failures=[r['number'] for r,p in zip(new,binary) if any(r['expected_states'][f]!=p['states'][f] for f in FIELDS)]
    falseblocks=[r['number'] for r,p in zip(new,binary) if r['expected_states']['path']=='clear' and p['states']['path']=='blocked_suspected']
    missedblocks=[r['number'] for r,p in zip(new,binary) if r['expected_states']['path']=='blocked_suspected' and p['states']['path']!='blocked_suspected']
    picks=[]
    for group in [falseblocks,missedblocks,failures,list(range(1,61))]:
        for n in group:
            if n not in picks:picks.append(n);break
        if len(picks)==2:break
    for col,n in enumerate(picks):
        r=new[n-1];p=binary[n-1];x=35+col*780
        image=Image.open(paths['new60'].parent/r['preview']).convert('RGB').resize((750,422),Image.Resampling.LANCZOS)
        canvas.paste(image,(x,y))
        sec=r['seconds'];d.text((x,y+435),f"#{n:02d} · {sec//60:02d}:{sec%60:02d}  기준 → 이진형 출력",font=font(23),fill='#153349')
        for j,f in enumerate(FIELDS):d.text((x,y+475+j*38),f"{FIELD_KO[f]}: {LABELS[r['expected_states'][f]]} → {LABELS[p['states'][f]]}",font=font(23),fill='#153349')
    r=summary['datasets']['new60']['modes']['path_binary_v1']['rates']
    d.text((35,1420),f"새 영상의 남은 문제: 정상 통로 {r['path']['negative_total']}장 중 {r['path']['negative_false_positive']}장 오차단 ({r['path']['false_positive_rate']*100:.1f}%)",font=font(25),fill='#a52b28')
    d.text((35,1465),f"사람 있음 {r['people']['positive_total']}장 중 {r['people']['positive_correct']}장 검출 ({r['people']['positive_recall']*100:.1f}%) · 전체 정확도와 별도 지표",font=font(24),fill='#a52b28')
    d.text((35,1540),'정확도는 이미지별 1회, 속도는 설정별 3회 측정. 새60장은 사용자 미승인 임시 기준입니다.',font=font(21),fill='#526673')
    canvas.save(OUT/'summary.png')

if __name__=='__main__':main()
