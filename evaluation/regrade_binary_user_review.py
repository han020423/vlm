"""사용자가 지정한 새60장 항목을 반영하고 저장 응답으로만 재채점한다."""
from datetime import datetime,timezone
from collections import Counter
import argparse,copy,csv,hashlib,html,json,os,shutil
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.run_fast_state_matrix import score
from evaluation.report_binary_state import rates

DATA=ROOT/'data/video_binary_holdout_20261015'
SOURCE=ROOT/'results/path_binary_20261015'
OUT=SOURCE/'user_review_20261016'
FIELDS=('people','equipment','path')
NAMES={'people':'사람','equipment':'장비','path':'경로'}
MODES=('simple','path_binary_v1')
MODE_NAMES={'simple':'기존 속도형','path_binary_v1':'정상/차단 이진형'}
LABELS={'present':'있음','not_observed':'없음','clear':'정상','blocked_suspected':'차단','unknown':'판단 불가','unavailable':'평가 불가'}
USER_MESSAGE='1번 사람없음, 2번 사람없음 4번 사람없음, 5번 사람없음, 6번 사람없음, 7번 사람없음, 20번 경로 정상, 24번 장비없음, 경로 차단, 26 사람 없음, 장비없음, 28 경로 정상, 29장비없음, 33사람없음, 장비없음, 34 장비없음, 36 경로 정상, 38 경로차단, 40 경로차단, 43 장비없음, 44 경로차단, 45 장비없음, 51 장비없음, 56 장비없음'
UPDATES={
    1:{'people':'not_observed'},2:{'people':'not_observed'},4:{'people':'not_observed'},
    5:{'people':'not_observed'},6:{'people':'not_observed'},7:{'people':'not_observed'},
    20:{'path':'clear'},24:{'equipment':'not_observed','path':'blocked_suspected'},
    26:{'people':'not_observed','equipment':'not_observed'},28:{'path':'clear'},
    29:{'equipment':'not_observed'},33:{'people':'not_observed','equipment':'not_observed'},
    34:{'equipment':'not_observed'},36:{'path':'clear'},38:{'path':'blocked_suspected'},
    40:{'path':'blocked_suspected'},43:{'equipment':'not_observed'},44:{'path':'blocked_suspected'},
    45:{'equipment':'not_observed'},51:{'equipment':'not_observed'},56:{'equipment':'not_observed'}}

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm-full',action='store_true',help='사용자가 전체 검토 완료와 미지정 항목 유지에 명시적으로 동의한 경우만 사용')
    args=parser.parse_args()
    annotation_path=DATA/'annotations_user_review_20261016.json'
    prior=read(annotation_path) if annotation_path.exists() else {}
    full=args.confirm_full or prior.get('full_review_confirmed',False)
    if full and not prior.get('full_review_confirmed',False):
        history=OUT/'history/partial_before_full_confirmation'
        history.mkdir(parents=True,exist_ok=False)
        for p in [annotation_path,OUT/'summary.json',OUT/'report.html',OUT/'comparison.csv']:
            if p.exists():shutil.copy2(p,history/p.name)
    original_path=DATA/'annotations.json';original_sha=sha(original_path)
    original=read(original_path);revised=copy.deepcopy(original)
    freeze=read(DATA/'freeze.json');assert original_sha==freeze['datasets']['new60']['annotations_sha256']
    reviewed_fields=sum(map(len,UPDATES.values()))
    revised.update(created_at=datetime.now(timezone.utc).isoformat(),user_review_date='2026-10-16',
        frozen=full,reference_status='user_confirmed_after_model_outputs' if full else 'partially_user_reviewed_after_model_outputs',
        reference_method='user_corrections_plus_explicit_full_review_confirmation' if full else 'original_assistant_reference_plus_explicit_user_field_corrections',
        original_annotations_sha256=original_sha,user_message=USER_MESSAGE,full_review_confirmed=full,
        approved_for_evaluation=full,user_reviewed_images=60 if full else len(UPDATES),user_reviewed_fields=180 if full else reviewed_fields,
        explicitly_listed_images=len(UPDATES),explicitly_listed_fields=reviewed_fields,
        review_scope='사용자가 60장 전체 검토 완료 및 수정 외 항목 유지에 동의. 60장·180개 항목을 사용자 확정 기준으로 사용.' if full else '지정한 21장·24개 항목만 사용자 판정. 미지정 156개 항목은 기존 도우미 임시 판독 유지. 전체60장 검토 완료 승인으로 해석하지 않음.')
    if full:
        revised.update(full_review_confirmation='60장 전체 검토 완료, 나머지는 기존 기준대로 맞음',
            full_review_confirmed_at=prior.get('full_review_confirmed_at') or datetime.now(timezone.utc).isoformat(),
            caution='모델 출력 후 사용자 전체 검토로 확정한 영상상 상태 기준. 실제 통과 폭·안전 여부의 정답은 아니며 독립 새 현장 검증도 아님.',
            confidence_source='초기 도우미 판독 당시의 항목별 confidence 이력이며 사용자 신뢰도 점수가 아님.')
    changes=[]
    for row in revised['images']:
        number=row['number']
        row['initial_expected_states']=copy.deepcopy(row['expected_states'])
        row['initial_reasons']=copy.deepcopy(row['reasons'])
        row['field_review_status']={f:'user_confirmed_unchanged' if full else 'assistant_provisional_unchanged' for f in FIELDS}
        for field,value in UPDATES.get(number,{}).items():
            previous=row['expected_states'][field]
            row['expected_states'][field]=value
            row['field_review_status'][field]='user_explicit'
            row['reasons'][field]='사용자 장면 검토 판정: '+LABELS[value]+'. 초기 도우미 판독 이유는 initial_reasons에 이력으로 보존.'
            changes.append(dict(number=number,field=field,previous=previous,revised=value,changed=previous!=value))
    assert len(changes)==24 and sum(c['changed'] for c in changes)==23
    OUT.mkdir(parents=True,exist_ok=True)
    write(annotation_path,revised)
    saved_summary=read(SOURCE/'summary.json')
    summary=dict(created_at=revised['created_at'],user_review_date='2026-10-16',
        new_inference_performed=False,model_prompt_changed=False,full_review_confirmed=full,
        reference_status=revised['reference_status'],scope=revised['review_scope'],
        original_annotations_sha256=original_sha,revised_annotations_sha256=sha(annotation_path),
        reviewed_image_count=60 if full else len(UPDATES),reviewed_field_count=180 if full else reviewed_fields,changed_field_count=23,
        explicitly_listed_images=len(UPDATES),explicitly_listed_fields=reviewed_fields,
        changes=changes,reference_counts={f:dict(Counter(r['expected_states'][f] for r in revised['images'])) for f in FIELDS},
        modes={},timings_reused_from_original_evaluation=True,
        original_live_timings=saved_summary['live_combined'])
    predictions={}
    for mode in MODES:
        runs=[read(SOURCE/'new60'/mode/f'pass{n}'/'predictions.json') for n in (1,2,3)]
        predictions[mode]=runs[0]['predictions']
        scores=[]
        for doc in runs:
            assert len(doc['predictions'])==len(revised['images'])==60
            assert doc['annotations_sha256']==original_sha
            assert all(r['success'] for r in doc['predictions'])
            scores.append(score(doc['predictions'],revised))
        assert all(s['correct']==scores[0]['correct'] and s['confusion']==scores[0]['confusion'] for s in scores)
        per_field={}
        for field in FIELDS:
            entries=[(r,p) for r,p in zip(revised['images'],predictions[mode]) if r['field_review_status'][field].startswith('user_')]
            per_field[field]=dict(count=len(entries),correct=sum(r['expected_states'][field]==p['states'][field] for r,p in entries))
        summary['modes'][mode]=dict(score=scores[0],rates=rates(scores[0]),repeat_scores_match=True,
            reviewed_fields_only=per_field,
            incorrect={f:[r['number'] for r,p in zip(revised['images'],predictions[mode]) if r['expected_states'][f]!=p['states'][f]] for f in FIELDS})
    write(OUT/'summary.json',summary);write(OUT/'review_changes.json',changes)
    create_report(revised,predictions,summary,saved_summary)
    assert sha(original_path)==original_sha
    print(json.dumps(dict(reviewed_images=summary['reviewed_image_count'],reviewed_fields=summary['reviewed_field_count'],changed_fields=23,
        modes={m:dict(correct=v['score']['correct'],accuracy=v['score']['accuracy'],rates=v['rates']) for m,v in summary['modes'].items()}),ensure_ascii=False,indent=2))
    return 0

def create_report(annotations,predictions,summary,initial):
    full=summary['full_review_confirmed']
    table=[]
    for mode,v in summary['modes'].items():
        table.append('| '+MODE_NAMES[mode]+' | '+' | '.join(f"{v['score']['correct'][f]}/60 ({v['score']['accuracy'][f]*100:.1f}%)" for f in FIELDS)+' |')
    lines=['# 새60장 사용자 수정 반영 재채점 — 2026-10-16','',
        '모델을 다시 실행하거나 프롬프트를 수정하지 않고 기존 실제 응답을 재채점했다. 속도 수치는 2026-10-15 실측을 그대로 참조한다.',
        annotations['review_scope'],'',
        '사용자가 지정한 21장·24개 항목을 기록했다. 이 중 23개 항목은 초기 판독에서 바뀌었고, 24번 경로 차단은 기존 기준과 같은 사용자 확인이다.','',
        '| 설정 | 사람 전체 정확도 | 장비 전체 정확도 | 경로 전체 정확도 |','|---|---:|---:|---:|',*table,'',
        ('위 표는 60장 전체 사용자 확정 기준으로 채점한 정확도다. ' if full else '위 표는 사용자 수정 기준과 미검토 도우미 기준이 함께 들어간 60장 점수다. 전체 사용자 확정 정확도가 아니다. ')
        +'점수 변화는 정답 기준 수정 때문이며 모델 성능 향상을 의미하지 않는다.','',
        '| 이진형 항목 | 있음/차단 검출 | 없음/정상을 있음/차단으로 오판 |','|---|---:|---:|']
    for f,r in summary['modes']['path_binary_v1']['rates'].items():
        lines.append(f"|{NAMES[f]}|{r['positive_correct']}/{r['positive_total']} ({r['positive_recall']*100:.1f}%)|{r['negative_false_positive']}/{r['negative_total']} ({r['false_positive_rate']*100:.1f}%)|")
    lines+=['','## 반영 내역','', '| 번호 | 항목 | 초기 기준 | 사용자 판정 |','|---:|---|---|---|']
    for c in summary['changes']:lines.append(f"|{c['number']}|{NAMES[c['field']]}|{LABELS[c['previous']]}|{LABELS[c['revised']]}{' (동일 확인)' if not c['changed'] else ''}|")
    lines+=['','## 해석 범위','',
        '- 사용자가 전체60장 검토 완료를 명시적으로 확인했다.' if full else '- 전체 검토 완료 확인은 아직 없다. 미지정 항목은 사용자 확인으로 취급하지 않는다.',
        '- 미지정 항목도 기존 판독대로 맞다는 사용자 동의를 반영했다.' if full else '- 같은 번호라도 지정하지 않은 다른 항목은 기존 도우미 판독이다.',
        '- 기존 확정50장 정답·점수와 추론 응답·프롬프트·프로그램은 변경하지 않았다.',
        '- 모델의 실제 원문은 raw_calls의 response이며, 판독 설명은 평가 기준 설명이다.',
        '- 새 영상의 원본 추론 3회에 수정 기준을 적용한 정확도·혼동행렬이 모두 동일함을 확인했다.']
    report='\n'.join(lines)+'\n'
    (ROOT/'reports/path_binary_user_review_2026-10-16.md').write_text(report,encoding='utf-8')
    cards=[];csvrows=[]
    for i,ref in enumerate(annotations['images']):
        number=ref['number'];sec=ref['seconds'];body=[]
        row=dict(number=number,seconds=sec)
        for f in FIELDS:
            confirmed=ref['field_review_status'][f]=='user_explicit'
            vals=[NAMES[f],LABELS[ref['expected_states'][f]],'사용자 지정' if confirmed else '사용자 확인·유지' if full else '미검토·임시',
                  LABELS[predictions['simple'][i]['states'][f]],LABELS[predictions['path_binary_v1'][i]['states'][f]]]
            body.append('<tr>'+''.join('<td>'+html.escape(x)+'</td>' for x in vals)+'</tr>')
            row[f+'_reference']=ref['expected_states'][f];row[f+'_review_status']=ref['field_review_status'][f]
            for mode in MODES:row[f+'_'+mode]=predictions[mode][i]['states'][f]
        csvrows.append(row)
        full=os.path.relpath(DATA/ref['file'],OUT).replace('\\','/')
        preview=os.path.relpath(DATA/ref['preview'],OUT).replace('\\','/')
        raw={mode:predictions[mode][i]['raw_calls'] for mode in MODES}
        cards.append(f'<article><h3>#{number:02d} · {sec//60:02d}:{sec%60:02d}</h3><a href="{full}"><img loading="lazy" src="{preview}" alt="장면 {number}"></a><div class="scroll"><table><tr><th>항목</th><th>현재 기준</th><th>확인 상태</th><th>기존 VLM</th><th>이진형 VLM</th></tr>{"".join(body)}</table></div><details><summary>평가 기준 설명 (모델 출력 아님)</summary><pre>{html.escape(json.dumps(ref["reasons"],ensure_ascii=False,indent=2))}</pre></details><details><summary>VLM 실제 원문 (raw_calls)</summary><pre>{html.escape(json.dumps(raw,ensure_ascii=False,indent=2))}</pre></details></article>')
    with (OUT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
    hero=[]
    for mode,v in summary['modes'].items():
        hero.append('<tr><td>'+MODE_NAMES[mode]+'</td>'+''.join(f"<td>{v['score']['correct'][f]}/60 ({v['score']['accuracy'][f]*100:.1f}%)</td>" for f in FIELDS)+'</tr>')
    page='<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>새60장 사용자 검토 반영</title><style>body{font:16px/1.7 Malgun Gothic,sans-serif;background:#f3f6f8;color:#183246;margin:26px}section,article{background:white;padding:20px;border-radius:12px;margin:18px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,550px),1fr));gap:20px}img{width:100%}table{width:100%;border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left;white-space:nowrap}pre{white-space:pre-wrap;overflow-wrap:anywhere}.scroll{overflow:auto}a{color:#175a9e}</style><h1>새60장 · 2026-10-16 사용자 수정 반영</h1><section><p><b>21장·24개 항목을 반영했습니다. 전체 검토 완료 전이며, 나머지는 임시 기준입니다.</b></p><p>새 추론 없이 정답을 수정해 재채점했습니다. 정확도 변화는 모델 변경 때문이 아닙니다.</p><div class="scroll"><table><tr><th>설정</th><th>사람 전체 정확도</th><th>장비 전체 정확도</th><th>경로 전체 정확도</th></tr>'+''.join(hero)+'</table></div><p>사진별 표에서 <b>현재 기준</b>과 <b>확인 상태</b>를 확인하세요. 같은 사진에서도 지정하지 않은 항목은 미검토로 표시했습니다.</p><a href="comparison.csv">상세 CSV</a> · <a href="summary.json">집계 JSON</a> · <a href="review_changes.json">24개 항목 반영 내역</a><details><summary>검출률·오판률·전체 반영 내역</summary><pre>'+html.escape(report)+'</pre></details></section><div class="grid">'+''.join(cards)+'</div></html>'
    if full:
        page=page.replace('21장·24개 항목을 반영했습니다. 전체 검토 완료 전이며, 나머지는 임시 기준입니다.',
                          '60장·180개 항목 전체를 사용자 검토 완료 기준으로 확정했습니다. 지정한 수정 외 항목도 확인을 완료했습니다.')
        page=page.replace('같은 사진에서도 지정하지 않은 항목은 미검토로 표시했습니다.',
                          '직접 지정한 항목과 기존 기준 유지로 확인한 항목을 구분해 표시했습니다.')
    (OUT/'report.html').write_text(page,encoding='utf-8')

if __name__=='__main__':raise SystemExit(main())
