"""사용자 확정50장·60장의 실제 원문만 채점해 최신 비교 화면을 만든다."""
from datetime import datetime,timezone
import hashlib,html,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.fast_queries import query_settings,query_policy,states_from_calls,query_image_edges
from evaluation.run_fast_state_matrix import score
from evaluation.report_binary_state import stats,rates,page_start
import evaluation.report_state_refinement as gallery
OUT=ROOT/'results/state_confirmed_20261016'
FIELDS={'people':'사람','equipment':'장비','path':'경로'}
DATA_NAMES={'old50':'기존 사진50장 · 사용자 확정','dev60':'영상 캡처60장 · 사용자 확정'}


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def table(summary,profiles,only=None):
    rows=[]
    for dataset,group in summary['datasets'].items():
        if only and dataset!=only:continue
        for key,definition in profiles.items():
            s=group['profiles'][key]['score']
            rows.append('<tr><td>'+DATA_NAMES[dataset]+'</td><td>'+definition['name']+'</td>'+''.join(f"<td>{s['correct'][f]}/{s['requests']} ({100*s['accuracy'][f]:.1f}%)</td>" for f in FIELDS)+'</tr>')
    return '<table><tr><th>확정 자료</th><th>설정</th><th>사람</th><th>장비</th><th>경로</th></tr>'+''.join(rows)+'</table>'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plan=read(ROOT/'data/state_confirmed_20261016/plan.json')
    choice=read(ROOT/'data/state_confirmed_20261016/selection_freeze.json')
    profiles={'baseline512':dict(name='기존 이진형512',path_mode='path_binary_v1',image_edge=512),
              'balanced512':dict(name='보정 후보512',path_mode='state_refined_v1',image_edge=512)}
    chosen=choice['conditions']['selected']
    selected_key='balanced512' if chosen=={k:profiles['balanced512'][k] for k in ('path_mode','image_edge')} else 'selected'
    if selected_key=='selected':profiles['selected']=dict(name='사람·경로512 / 장비640' if chosen['path_mode']=='state_detail_v1' else '선택 후보'+str(chosen['image_edge']),**chosen)
    for file,digest in choice['source_sha256'].items():assert sha(ROOT/file)==digest,file
    summary=dict(created_at=datetime.now(timezone.utc).isoformat(),confirmed_only=True,
        independent_holdout=False,scope=plan['scope'],selection=choice,profiles=profiles,datasets={})
    refs={};firsts={}
    for dataset,definition in plan['active_datasets'].items():
        path=ROOT/definition['annotations'];assert sha(path)==definition['sha256']
        ann=read(path);assert ann['approved_for_evaluation']
        if dataset=='dev60':assert ann['full_review_confirmed']
        refs[dataset]=(ann,path);firsts[dataset]={};group=dict(profiles={})
        for key,profile in profiles.items():
            mode=profile['path_mode'];edge=profile['image_edge']
            if key=='selected':
                paths=[ROOT/'results/state_resolution_20261016/confirmed'/dataset/'selected'/'predictions.json']
            else:
                paths=[ROOT/'results/state_refine_20261016/final'/dataset/mode/f'pass{n}'/'predictions.json' for n in (1,2,3)]
            runs=[read(p) for p in paths]
            for run in runs:
                assert run['annotations_sha256']==definition['sha256'] and run['mode']==mode and run['image_edge']==edge
                assert run['queries']==json.loads(json.dumps(query_settings(mode))) and run['policy']==query_policy(mode)
                assert len(run['predictions'])==len(ann['images'])
                for ref,row in zip(ann['images'],run['predictions']):
                    assert ref['number']==row['image_number'] and ref['image_sha256']==row['image_sha256']
                    assert row['success'] and len(row['raw_calls'])==3 and row['states']==states_from_calls(row['raw_calls'],mode)
                    assert max(row['preprocessing']['sent_size'])<=edge
                    if mode=='state_detail_v1':
                        meta=row['preprocessing'];assert meta['query_image_edges']==query_image_edges(mode,edge) and meta['unique_encoded_images']==2
                        assert meta['per_field']['people']==meta['per_field']['path']
                        assert max(meta['per_field']['equipment']['sent_size'])<=640
                        calls=row['raw_calls'];assert calls[0]['image_uri_sha256']==calls[2]['image_uri_sha256']!=calls[1]['image_uri_sha256']
                    assert row['file_to_output_ms']>=row['pipeline_ms']>=row['inference_ms']>0
                    for call in row['raw_calls']:
                        expected=query_policy(mode)['word_biases'].get(call['field'],{})
                        assert call['word_bias']==expected and sorted(call['logit_bias'].values())==sorted(expected.values())
            first=runs[0]['predictions'];firsts[dataset][key]=first;s=score(first,ann);assert s==runs[0]['score']
            rows=[r for run in runs for r in run['predictions']]
            group['profiles'][key]=dict(score=s,rates=rates(s),raw_files=[str(p.relative_to(ROOT)) for p in paths],
                timings={k:stats([r[k] for r in rows]) for k in ('pipeline_ms','file_to_output_ms','preprocess_ms','inference_ms')},
                incorrect={f:[ref['number'] for ref,row in zip(ann['images'],first) if row['states'][f]!=ref['expected_states'][f]] for f in FIELDS},
                repeat_disagreement={f:[ref['number'] for i,ref in enumerate(ann['images']) if len({r['predictions'][i]['states'][f] for r in runs})>1] for f in FIELDS})
        old=firsts[dataset]['baseline512'];new=firsts[dataset][selected_key]
        group['selected_changes']={f:dict(fixed=[ref['number'] for ref,a,b in zip(ann['images'],old,new) if a['states'][f]!=ref['expected_states'][f]==b['states'][f]],
            regressed=[ref['number'] for ref,a,b in zip(ann['images'],old,new) if a['states'][f]==ref['expected_states'][f]!=b['states'][f]]) for f in FIELDS}
        summary['datasets'][dataset]=group
    summary['selected_profile']=selected_key
    summary['targets']={d:dict(each_field_70=s['profiles'][selected_key]['score']['each_field_70_pass'],
        mean_pipeline_700ms=s['profiles'][selected_key]['timings']['pipeline_ms']['mean']<=700) for d,s in summary['datasets'].items()}
    write(OUT/'summary.json',summary)
    lines=['# 확정110장 장비·경로 개선 비교 — 2026-10-16','',
        '사용자 확정 기존 사진50장과 전체 검토를 마친 영상 캡처60장만 사용했다. 앞서 만든 도우미 임시 정답은 이 보고서의 채점과 선택 근거에서 제외했고, 사용자 지시 이후 임시 정답 생성도 중단했다.','',
        '이110장으로 후보를 비교·선택했으므로 아래 수치는 개발용 정확도다. 별도 영상·새 현장의 독립 검증 정확도가 아니다. 정답은 변경하지 않았고 이미지 해시와 정답 파일 해시를 검산했다.','',
        '```json',json.dumps(choice['selection_note'],ensure_ascii=False,indent=2),'```','',
        '| 확정 자료 | 설정 | 사람 | 장비 | 경로 |','|---|---|---:|---:|---:|']
    for dataset,group in summary['datasets'].items():
        for key,profile in profiles.items():
            s=group['profiles'][key]['score'];lines.append('|'+DATA_NAMES[dataset]+'|'+profile['name']+'|'+ '|'.join(f"{s['correct'][f]}/{s['requests']} ({100*s['accuracy'][f]:.1f}%)" for f in FIELDS)+'|')
    lines+=['','| 확정 자료 | 설정 | 항목 | 실제 양성 검출 | 음성 오탐 |','|---|---|---|---:|---:|']
    for dataset,g in summary['datasets'].items():
        for key in ('baseline512',selected_key):
            for f in ('equipment','path'):
                r=g['profiles'][key]['rates'][f];lines.append(f"|{dataset}|{profiles[key]['name']}|{FIELDS[f]}|{r['positive_correct']}/{r['positive_total']}|{r['negative_false_positive']}/{r['negative_total']}|")
    lines+=['','양성은 사람·장비 있음, 경로 차단이다. 오탐 감소가 실제 양성 검출 감소를 동반하는지도 함께 확인해야 한다. 전체 정확도와 차단 검출률은 같은 지표가 아니다.','',
        '| 확정 자료 | 설정 | 범위 | 응답 수 | 평균 | P95 | 최대 | 700ms 초과 |','|---|---|---|---:|---:|---:|---:|---:|']
    for dataset,g in summary['datasets'].items():
        for key,p in profiles.items():
            for k,name in [('pipeline_ms','전처리+3항목 추론'),('file_to_output_ms','파일 읽기·디코딩 포함')]:
                t=g['profiles'][key]['timings'][k];lines.append(f"|{dataset}|{p['name']}|{name}|{t['count']}|{t['mean']/1000:.3f}초|{t['p95']/1000:.3f}초|{t['max']/1000:.3f}초|{t['over_700']}|")
    lines+=['','전처리+3항목 추론은 디코딩된 전체 프레임의 OpenCV 축소·PNG/base64·사람/장비/경로3회 질의·상태 해석까지다. 모델 준비·해시 검증·채점·저장은 제외하며 각 새 프로세스의 첫 요청은 포함했다. 파일 읽기·디코딩 시간은 따로 공개했다.','',
        '512px 기존·보정은 새 프로세스3회씩 실행했다. 더 큰 해상도 후보를 최종 선택한 경우 새 프로세스로 각 집합1회 추가 실측했다. 정확도는 서로 다른 이미지에 대한 첫 회 응답이며 반복을 새 표본으로 세지 않았다. 후보 탐색에서 동일 이미지를 재사용한 시간은 최종 속도 수치에 쓰지 않았다.','',
        'Jetson Orin NX16GB 40W, TensorRT Edge-LLM0.11, Qwen3-VL-2B INT4 AWQ W4A16 group128, T=0, seed=1, max_tokens=8, KV 문맥 재사용 없음. 장비 상세 모드는 같은 원본에서512px·640px 전체 화면2종을 만들며 사람과 경로가512px 시각 임베딩을 공유한다. 추가640px 전처리·시각 인코딩까지 속도에 포함했다. 가중치 학습·양자화 변경은 없다.','',
        '이번 추가 평가에서는 확정 사진만 사용했다. 실제 연속 영상의 새 정확도나 프레임→화면 표시 지연을 측정한 결과가 아니다. Jetson의 항목별 이미지 전달·보정·응답 거부·공유 메모리·종료13개 테스트는 통과했다.','',
        '## 장면별 변경','']
    for dataset,g in summary['datasets'].items():lines.extend([f"- {DATA_NAMES[dataset]} 수정/새 오답: {g['selected_changes']}",f"- 선택 설정 오답: {g['profiles'][selected_key]['incorrect']}"])
    lines+=['','## 실행','',f"선택 설정: `bash scripts/run_video_fast.sh --path-mode {chosen['path_mode']} --image-edge {chosen['image_edge']}`",'',
        '원문은 `raw_calls[].response`에 보존했다. 갤러리의 기준 정답·설명은 사용자 확정 채점 기준이며 VLM 원문과 별도 영역에 표시한다. 경로는 정상/차단 두 상태다.','',
        '기존 이진형 재현: `bash scripts/run_video_fast.sh --path-mode path_binary_v1 --image-edge 512`']
    report='\n'.join(lines)+'\n';(ROOT/'reports/state_confirmed_2026-10-16.md').write_text(report,encoding='utf-8')
    gallery.OUT=OUT;gallery.MODES=tuple(profiles);gallery.NAMES={k:p['name'] for k,p in profiles.items()};gallery.DATA_NAMES=DATA_NAMES
    for dataset,(ann,path) in refs.items():gallery.gallery(dataset,ann,path,firsts[dataset],table(summary,profiles,dataset))
    page=page_start('사용자 확정110장 · 장비·경로 개선 비교')+'<section><p><b>확정 사진50장과 직접 검토한 영상 캡처60장만 사용했습니다. 임시 정답은 제외했습니다.</b></p><p>이110장으로 후보를 골랐으므로 개발용 비교이며 새 영상 일반화 성능은 아닙니다.</p>'+table(summary,profiles)
    page+='<p>'+ ' · '.join(f'<a href="{d}/report.html">{DATA_NAMES[d]} 전체 검토</a>' for d in refs)+'</p><p><a href="summary.json">검산 JSON</a></p><details open><summary>검출·오탐·속도·변경·한계</summary><pre>'+html.escape(report)+'</pre></details></section></html>'
    (OUT/'report.html').write_text(page,encoding='utf-8')
    print(json.dumps({d:{k:v['score']['correct'] for k,v in s['profiles'].items()} for d,s in summary['datasets'].items()}))


if __name__=='__main__':main()
