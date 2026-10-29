"""기존·개선형의 원문·정답 출처·실측 지연을 검산하고 장면별 공개 보고서를 만든다."""
from datetime import datetime
import csv,hashlib,html,json,os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.fast_queries import query_settings,query_policy,states_from_calls
from evaluation.run_fast_state_matrix import score
from evaluation.report_binary_state import stats,rates,page_start
from evaluation.verify_video_live import verify
OUT=ROOT/'results/state_refine_20261016/final'
MODES=('path_binary_v1','state_refined_v1')
NAMES={'path_binary_v1':'기존 이진형','state_refined_v1':'보정 후보'}
DATA_NAMES={'old50':'기존 사진50장 · 사용자 확정 · 개발용','dev60':'영상60장 · 사용자 확정 · 개발용','holdout40':'별도 영상40장 · 사전 임시 정답 · 검증용'}
FIELDS={'people':'사람','equipment':'운반장비','path':'경로'}
LABELS={'present':'있음','not_observed':'없음','unknown':'판단 불가','unavailable':'평가 불가','clear':'정상','blocked_suspected':'차단'}


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def gallery(dataset,ann,path,first,table):
    folder=OUT/dataset;folder.mkdir(parents=True,exist_ok=True);cards=[];csvrows=[]
    for i,ref in enumerate(ann['images']):
        mismatch=[];rows=[];export=dict(number=ref['number'],seconds=ref.get('seconds'))
        for f,name in FIELDS.items():
            expected=ref['expected_states'][f];values=[first[m][i]['states'][f] for m in MODES]
            if values[-1]!=expected:mismatch.append(f)
            rows.append('<tr><td>'+name+'</td><td>'+LABELS[expected]+'</td>'+''.join(
                '<td style="color:'+('#aa2727' if value!=expected else '#227048')+'">'+LABELS[value]+'</td>' for value in values)+'</tr>')
            export[f+'_reference']=expected
            for m,value in zip(MODES,values):export[f+'_'+m]=value
        csvrows.append(export)
        image=os.path.relpath(path.parent/ref.get('preview',ref['file']),folder).replace('\\','/')
        full=os.path.relpath(path.parent/ref['file'],folder).replace('\\','/')
        raw={NAMES[m]:first[m][i]['raw_calls'] for m in MODES}
        refdoc=dict(source='사용자 확정' if dataset!='holdout40' else '도우미 사전 임시 판독 · 사용자 미확정',
                    expected_states=ref['expected_states'],confidence=ref.get('confidence'),annotation_reasons=ref.get('reasons'))
        time_label=f" · {ref['seconds']//60:02d}:{ref['seconds']%60:02d}" if 'seconds' in ref else ''
        cards.append(f'<article data-wrong="{" ".join(mismatch)}"><h2>#{ref["number"]:02d}{time_label}</h2><a href="{full}"><img loading="lazy" src="{image}"></a>'
            '<table><tr><th>항목</th><th>기준 정답</th>'+''.join('<th>'+NAMES[m]+'</th>' for m in MODES)+'</tr>'+''.join(rows)+'</table>'
            '<details><summary>실제 VLM 원문 응답</summary><pre>'+html.escape(json.dumps(raw,ensure_ascii=False,indent=2))+'</pre></details>'
            '<details><summary>채점 정답·작성자 설명 (VLM 출력 아님)</summary><pre>'+html.escape(json.dumps(refdoc,ensure_ascii=False,indent=2))+'</pre></details></article>')
    with (folder/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
    page=page_start(DATA_NAMES[dataset])+'<p><a href="../report.html">전체 결과</a> · <a href="comparison.csv">CSV</a></p>'+table
    page+='<p>정확도는 첫 회의 서로 다른 이미지로 계산했습니다. 붉은 값은 기준과 다른 응답입니다. 아래 원문은 모델이 실제로 생성한 단어이며, 정답 설명은 별도로 구분했습니다.</p>'
    page+='<label>마지막 후보 오답 필터 <select onchange="document.querySelectorAll(\'article\').forEach(e=>e.hidden=this.value!==\'all\'&&!e.dataset.wrong.split(\' \').includes(this.value))"><option value="all">전체 장면</option>'+''.join('<option value="'+f+'">'+name+' 오답</option>' for f,name in FIELDS.items())+'</select></label>'
    (folder/'report.html').write_text(page+'<div class="grid">'+''.join(cards)+'</div></html>',encoding='utf-8')


def accuracy_table(summary,only=None):
    body=[]
    for dataset,s in summary['datasets'].items():
        if only and only!=dataset:continue
        for m in MODES:
            v=s['modes'][m]['score'];body.append('<tr><td>'+DATA_NAMES[dataset]+'</td><td>'+NAMES[m]+'</td>'+''.join(f"<td>{v['correct'][f]}/{v['requests']} ({100*v['accuracy'][f]:.1f}%)</td>" for f in FIELDS)+'</tr>')
    return '<table><tr><th>자료</th><th>설정</th><th>사람</th><th>장비</th><th>경로</th></tr>'+''.join(body)+'</table>'


def main():
    if (ROOT/'data/state_confirmed_20261016/plan.json').exists():
        raise RuntimeError('미확정 영상은 평가에서 제외했습니다. evaluation/report_confirmed_refinement.py를 사용하세요.')
    freeze_path=ROOT/'data/state_refine_holdout_20261016/selection_freeze.json'
    freeze=read(freeze_path);suite=read(OUT/'suite.json')
    assert suite['completed'] and suite['tests_passed'] and suite['freeze']==freeze
    assert suite['final_source_sha256']==freeze['source_sha256']
    for path,digest in freeze['source_sha256'].items():assert sha(ROOT/path)==digest,path
    summary=dict(freeze=freeze,tests_passed=True,raw_responses_verified=True,first_request_included=True,datasets={},live={})
    references={};firsts={}
    for dataset,definition in freeze['datasets'].items():
        path=ROOT/definition['annotations'];assert sha(path)==definition['sha256']
        ann=read(path);references[dataset]=(ann,path);firsts[dataset]={}
        group=dict(reference_status=definition['reference_status'],modes={})
        for mode in MODES:
            runs=[read(OUT/dataset/mode/f'pass{n}'/'predictions.json') for n in (1,2,3)]
            for run in runs:
                assert run['freeze_sha256']==sha(freeze_path) and run['annotations_sha256']==sha(path)
                assert datetime.fromisoformat(run['started_at'])>datetime.fromisoformat(freeze['created_at'])
                assert run['queries']==json.loads(json.dumps(query_settings(mode))) and run['policy']==query_policy(mode)
                assert len(run['predictions'])==len(ann['images'])
                for ref,row in zip(ann['images'],run['predictions']):
                    assert ref['number']==row['image_number'] and ref['image_sha256']==row['image_sha256']
                    assert row['success'] and len(row['raw_calls'])==3 and row['states']==states_from_calls(row['raw_calls'],mode)
                    assert row['states']['path'] in ('clear','blocked_suspected')
                    assert row['file_to_output_ms']>=row['pipeline_ms']>=row['inference_ms']>0
                    assert max(row['preprocessing']['sent_size'])<=512
                    for call in row['raw_calls']:
                        expected=query_policy(mode)['word_biases'].get(call['field'],{})
                        assert call['word_bias']==expected
                        assert sorted(call['logit_bias'].values())==sorted(expected.values())
            rows=runs[0]['predictions'];firsts[dataset][mode]=rows;scored=score(rows,ann);assert scored==runs[0]['score']
            repeated=[r for run in runs for r in run['predictions']]
            group['modes'][mode]=dict(score=scored,rates=rates(scored),
                timings={k:stats([r[k] for r in repeated]) for k in ('pipeline_ms','file_to_output_ms','preprocess_ms','inference_ms')},
                incorrect={f:[ref['number'] for ref,row in zip(ann['images'],rows) if row['states'][f]!=ref['expected_states'][f]] for f in FIELDS},
                repeat_disagreement={f:[ref['number'] for i,ref in enumerate(ann['images']) if len({run['predictions'][i]['states'][f] for run in runs})>1] for f in FIELDS},
                high_confidence={f:dict(count=sum(ref.get('confidence',{}).get(f)=='high' for ref in ann['images']),
                    correct=sum(ref.get('confidence',{}).get(f)=='high' and row['states'][f]==ref['expected_states'][f] for ref,row in zip(ann['images'],rows))) for f in FIELDS})
        group['paired_changes']={f:dict(fixed=[ref['number'] for ref,a,b in zip(ann['images'],firsts[dataset][MODES[0]],firsts[dataset][MODES[1]]) if a['states'][f]!=ref['expected_states'][f]==b['states'][f]],
            regressed=[ref['number'] for ref,a,b in zip(ann['images'],firsts[dataset][MODES[0]],firsts[dataset][MODES[1]]) if a['states'][f]==ref['expected_states'][f]!=b['states'][f]]) for f in FIELDS}
        for a,b in zip(firsts[dataset][MODES[0]],firsts[dataset][MODES[1]]):
            assert a['preprocessing']==b['preprocessing']
            assert a['states']['people']==b['states']['people']
        summary['datasets'][dataset]=group
    for mode in MODES:
        rows=[]
        for start in (300,1400):
            directory=OUT/'live'/f'{mode}_t{start}';verify(directory)
            session=read(directory/'session.json');assert session['query_policy']==query_policy(mode)
            rows.extend(json.loads(line) for line in (directory/'responses.jsonl').read_text(encoding='utf-8').splitlines())
        summary['live'][mode]=dict(count=len(rows),failures=0,timings={k:stats([r[k] for r in rows]) for k in ('pipeline_ms','frame_to_output_ms','inference_ms')})
    summary['targets']={d:dict(each_field_accuracy_70=s['modes']['state_refined_v1']['score']['each_field_70_pass'],
        mean_pipeline_700ms=s['modes']['state_refined_v1']['timings']['pipeline_ms']['mean']<=700)
        for d,s in summary['datasets'].items()}
    summary['targets']['live_mean_pipeline_700ms']=summary['live']['state_refined_v1']['timings']['pipeline_ms']['mean']<=700
    holdout=summary['datasets']['holdout40']['modes']
    adopt=(all(v['each_field_accuracy_70'] and v['mean_pipeline_700ms'] for k,v in summary['targets'].items() if isinstance(v,dict))
        and summary['targets']['live_mean_pipeline_700ms']
        and all(holdout['state_refined_v1']['score']['accuracy'][f]>=holdout['path_binary_v1']['score']['accuracy'][f] for f in ('equipment','path')))
    summary['adoption']=dict(default_changed=False,eligible_on_measured_targets=adopt,
        decision='기본 설정 유지. 새 영상의 장비70% 목표 또는 경로 비열화 조건을 충족하지 못하면 후보를 기본값으로 채택하지 않는다.')
    write(OUT/'summary.json',summary)
    lines=['# 장비·경로 보정 후보 검증 — 2026-10-16','',
        '새 영상40장에서 장비 목표를 충족하지 못하고 경로 정확도가 낮아져, 이 보정 후보는 기본 설정으로 채택하지 않았다. 개발110장 개선과 새 시퀀스의 일반화는 달랐다.' if not adopt else '측정 목표를 충족한 보정 후보의 결과다. 기본값 적용 여부는 별도 설치 기록을 따른다.','',
        'Qwen3-VL-2B INT4 AWQ와 512px 전체 프레임, 사람 질문은 유지했다. 프레임당 3회 짧은 질의이며, 같은 프레임의 시각 임베딩을 재사용한다. 선택한 질문과 출력 보정은 다음과 같다.','',
        '```json',json.dumps(freeze['selection'],ensure_ascii=False,indent=2),'```','',
        '기존50장과 사용자 검토를 마친60장은 개발용이다. 이110장으로 후보를 선택했으므로 이 집합의 개선을 독립 검증으로 볼 수 없다. 별도 S_I_053 영상40장은 선택 전에 추출·임시 정답을 고정하고 선택 후에만 추론했다. 같은 산업시설 계열이며 새 현장 검증은 아니다. 새40장 정답은 사용자 미확정 도우미 판독이다.','',
        '| 자료 | 설정 | 사람 | 장비 | 경로 |','|---|---|---:|---:|---:|']
    for dataset,g in summary['datasets'].items():
        for m,v in g['modes'].items():
            s=v['score'];lines.append('|'+DATA_NAMES[dataset]+'|'+NAMES[m]+'|'+ '|'.join(f"{s['correct'][f]}/{s['requests']} ({s['accuracy'][f]*100:.1f}%)" for f in FIELDS)+'|')
    lines+=['','| 자료 | 설정 | 항목 | 양성 검출 | 음성 오탐 |','|---|---|---|---:|---:|']
    for dataset,g in summary['datasets'].items():
        for m,v in g['modes'].items():
            for f in ('equipment','path'):
                r=v['rates'][f];lines.append(f"|{dataset}|{NAMES[m]}|{FIELDS[f]}|{r['positive_correct']}/{r['positive_total']}|{r['negative_false_positive']}/{r['negative_total']}|")
    lines+=['','양성은 장비 있음/경로 차단이다. 전체 정확도와 검출률은 다른 값이다. 경로는 정상/차단 두 상태, 사람·장비는 판단 불가 응답을 유지한다. 실패와 판단 불가는 정답과 다르면 오답에 포함한다.','',
        '| 실측 범위 | 설정 | 수 | 평균 | P95 | 최대 | 0.7초 초과 |','|---|---|---:|---:|---:|---:|---:|']
    for dataset,g in summary['datasets'].items():
        for m,v in g['modes'].items():
            for k,label in [('pipeline_ms','전처리+전체 추론'),('file_to_output_ms','파일 읽기·디코딩 포함')]:
                t=v['timings'][k];lines.append(f"|{dataset} {label}|{NAMES[m]}|{t['count']}|{t['mean']/1000:.3f}초|{t['p95']/1000:.3f}초|{t['max']/1000:.3f}초|{t['over_700']}|")
    for m,v in summary['live'].items():
        for k,label in [('pipeline_ms','실제 영상 전처리+전체 추론'),('frame_to_output_ms','실제 프레임→출력 수신')]:
            t=v['timings'][k];lines.append(f"|{label}|{NAMES[m]}|{t['count']}|{t['mean']/1000:.3f}초|{t['p95']/1000:.3f}초|{t['max']/1000:.3f}초|{t['over_700']}|")
    lines+=['','전처리+전체 추론은 디코딩된4K 프레임의 OpenCV 축소·PNG/base64·사람/장비/경로3회 질의·상태 해석까지다. 파일 읽기·디코딩 포함 시간은 별도다. 모델 준비·해시 검증·채점·저장은 제외했다. 각 실행 첫 요청은 포함했다.','',
        '설정·집합마다 새 프로세스로3회 실행하고 순서를 번갈아 비교했다. 다른 설정 사이의 시각 캐시는 공유하지 않았다. 정확도는 첫 회의 서로 다른 이미지로 계산하며 반복을 새 표본 수로 세지 않았다. 실제 GUI 영상은 S_I_053의05:00·23:20부터 각각30초 재생했다. 최신 프레임을 분석하며, 프레임→출력은 결과 수신 시점까지다.','',
        'Jetson에서 상태 질의·출력 보정·잘못된 응답 거부·공유 메모리 최신 프레임 전달·종료를 포함한12개 테스트를 통과했다. PC의 상태 관련10개 테스트도 통과했다. PC에서는 OpenCV가 없어 영상 테스트를 수행할 수 없었으며 Jetson에서 수행했다.','',
        'Jetson Orin NX16GB, 40W, TensorRT Edge-LLM0.11, AWQ W4A16 group128. T=0, seed=1, max_tokens=8, KV 문맥 재사용 없음. 모델 가중치·양자화·해상도는 변경하지 않았다. 출력 보정은 모든 이미지에 동일하게 적용한 logit_bias이며 특정 장면의 정답을 강제로 덮어쓰는 처리가 아니다.','',
        '## 장면별 검토','']
    for dataset,g in summary['datasets'].items():
        lines += [f"- {DATA_NAMES[dataset]}: 개선형 오답 {g['modes']['state_refined_v1']['incorrect']}",
            f"- 기존 대비 수정/새 오답: {g['paired_changes']}",f"- 3회 불일치: {g['modes']['state_refined_v1']['repeat_disagreement']}"]
    lines+=['','## 실행 및 원문','',
        'Jetson의 `/home/hana/Desktop/vlm`에서 개선 후보를 실행한다. 이 검증 중 기존 실행기의 기본값은 이진형으로 유지했다.','',
        '```bash','bash scripts/run_video_fast.sh --path-mode state_refined_v1','```','',
        '기존 이진형 비교는 `--path-mode path_binary_v1`, 별도 영상 재생은 `--video data/videos/S_I_053_Video.mp4`를 붙인다.',
        '모델이 생성한 원문은 각 실행의 `raw_calls[].response`에 있다. `expected_states`, `annotation_reasons`는 채점 정답과 작성자 설명이며 모델 출력이 아니다. 모든 장면·CSV·원문은 같은 폴더의 HTML에서 확인할 수 있다.','',
        '설치 전 파일의 해시 백업은 `results/state_refine_20261016/deployment.json`, 선택 당시 전체 설정은 `data/state_refine_holdout_20261016/selection_freeze.json`에 남겼다.']
    report='\n'.join(lines)+'\n';(ROOT/'reports/state_refine_2026-10-16.md').write_text(report,encoding='utf-8')
    for dataset,(ann,path) in references.items():gallery(dataset,ann,path,firsts[dataset],accuracy_table(summary,dataset))
    page=page_start('장비·경로 보정 후보 검증 · 2026-10-16')+'<section><p><b>새 영상에서 개선이 이어지지 않아 기본값으로 채택하지 않았습니다.</b></p><p>기존50장·사용자 확정60장으로 후보를 선택하고, 별도 영상40장으로 확인했습니다. 새40장은 사용자 미확정 임시 정답입니다.</p>'+accuracy_table(summary)
    page+='<p>'+ ' · '.join(f'<a href="{d}/report.html">{DATA_NAMES[d]} 전체 장면</a>' for d in summary['datasets'])+'</p><p><a href="summary.json">검산 JSON</a></p><details open><summary>오탐·검출률·속도·선택 기준·한계</summary><pre>'+html.escape(report)+'</pre></details></section></html>'
    (OUT/'report.html').write_text(page,encoding='utf-8')
    print(json.dumps({d:{m:v['score']['correct'] for m,v in s['modes'].items()} for d,s in summary['datasets'].items()},ensure_ascii=False))
    print(json.dumps(summary['live'],ensure_ascii=False))


if __name__=='__main__':main()
