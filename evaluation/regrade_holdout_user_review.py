"""사용자 장면 수정만 반영해 저장된 응답을 재채점한다. 모델을 실행하지 않는다."""
from collections import Counter
import copy
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.report_video_holdout import metrics

DATA=ROOT/'data/video_holdout_20261015'
SOURCE=ROOT/'results/video_holdout_20261015'
OUT=SOURCE/'user_review_20261015'
MODES=('simple','path_ensemble_v1')
NAMES={'simple':'기존 속도형','path_ensemble_v1':'경로 개선형'}
LABELS={'clear':'정상','blocked_suspected':'차단','unknown':'판단 불가','unavailable':'화질 평가 불가'}
USER_MESSAGE='8 차단, 9 차단 or 판단불가, 11 차단, 19 차단, 23 차단, 27 차단 30 차단, 31 차단, 35 차단, 39 차단, 40 차단, 43 차단, 44 정상 이게 맞는거같아. 그리고 판단 불가를 아예 빼는 방향은 어때'
BLOCKED={8,11,19,23,27,30,31,35,39,40,43}

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def write(path,doc):
    path.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    annotations=read(DATA/'annotations.json')
    freeze=read(DATA/'freeze.json')
    assert hashlib.sha256((DATA/'annotations.json').read_bytes()).hexdigest()==freeze['annotations_sha256']
    revised=copy.deepcopy(annotations)
    revised.update(created_at=datetime.now(timezone.utc).isoformat(),frozen=False,
        reference_status='partially_user_reviewed_after_model_outputs',
        reference_method='original_assistant_reference_plus_explicit_user_scene_corrections',
        original_annotations_sha256=freeze['annotations_sha256'],user_message=USER_MESSAGE,
        ambiguous_image_numbers=[9],
        scope='지정한 12장만 사용자 단일 판정. 9번은 차단/판단 불가 미확정. 나머지 32장은 기존 도우미 판독 유지. 전체 45장 사용자 승인으로 해석하지 않음.',
        definition='사용자 수정은 선반·벽·고정 설비로 진행 공간이 끝나는 장면도 차단에 포함한다. 44번처럼 장비 옆 연결 바닥이 보이는 장면은 정상. 새 이진 프롬프트는 아직 실행하지 않음.')
    for row in revised['images']:
        number=row['number']
        row['original_path_reference']=row['path_reference']
        if number in BLOCKED or number==44:
            row.update(path_reference='clear' if number==44 else 'blocked_suspected',
                       review_status='user_explicit',review_note='사용자 장면 번호별 판정 반영. 원래 판독 이유는 이력으로 보존.')
        elif number==9:
            row.update(review_status='user_ambiguous',allowed_references=['blocked_suspected','unknown'],
                       review_note='사용자가 차단 또는 판단 불가로 제시. 두 조건을 각각 채점하며 복수 정답으로 점수를 올리지 않음.')
        else:
            row['review_status']='assistant_provisional_unchanged'
    revised_path=DATA/'annotations_user_review_20261015.json'
    write(revised_path,revised)
    predictions={mode:read(SOURCE/mode/'pass1/predictions.json')['predictions'] for mode in MODES}
    original_summary=read(SOURCE/'summary.json')
    summary=dict(created_at=revised['created_at'],new_inference_performed=False,
        model_prompt_changed=False,reference_status=revised['reference_status'],
        review_scope=revised['scope'],original_annotations_sha256=freeze['annotations_sha256'],
        revised_annotations_sha256=hashlib.sha256(revised_path.read_bytes()).hexdigest(),
        unique_images=45,scenarios={},saved_timing_reused=True,
        original_timings={mode:{'live':original_summary['live_combined'][mode],
            'images':original_summary['modes'][mode]['timings']} for mode in MODES})
    for reference9 in ('blocked_suspected','unknown'):
        refs=copy.deepcopy(revised['images'])
        refs[8]['path_reference']=reference9
        scenario=dict(image9_reference=reference9,modes={})
        for mode,rows in predictions.items():
            for ref,row in zip(refs,rows):
                assert row['success'] and row['image_number']==ref['number'] and row['image_sha256']==ref['image_sha256']
            result=metrics(refs,rows)
            result['incorrect_numbers']=[r['number'] for r,p in zip(refs,rows) if r['path_reference']!=p['states']['path']]
            result['missed_block_numbers']=[r['number'] for r,p in zip(refs,rows) if r['path_reference']=='blocked_suspected' and p['states']['path']!='blocked_suspected']
            result['normal_false_block_numbers']=[r['number'] for r,p in zip(refs,rows) if r['path_reference']=='clear' and p['states']['path']=='blocked_suspected']
            scenario['modes'][mode]=result
        summary['scenarios'][reference9]=scenario
    write(OUT/'summary.json',summary)
    csvrows=[]
    cards=[]
    for i,row in enumerate(revised['images']):
        n=row['number'];sec=row['seconds']
        reftext='차단 / 판단 불가 (미확정)' if n==9 else LABELS[row['path_reference']]
        origin='사용자 판정' if row['review_status']=='user_explicit' else '사용자 미확정' if n==9 else '기존 도우미 판독 유지'
        result=dict(number=n,seconds=sec,original_reference=row['original_path_reference'],
                    revised_reference='blocked_suspected|unknown' if n==9 else row['path_reference'],
                    review_status=row['review_status'])
        answers=[]
        for mode in MODES:
            pred=predictions[mode][i]['states']['path'];result[mode]=pred
            answers.append(f'<p>{NAMES[mode]} 출력: <b>{LABELS[pred]}</b></p>')
        csvrows.append(result)
        raw=html.escape(json.dumps({m:predictions[m][i]['raw_calls'] for m in MODES},ensure_ascii=False,indent=2))
        preview='../../../data/video_holdout_20261015/'+row['preview']
        full='../../../data/video_holdout_20261015/'+row['file']
        cards.append(f'<article><h3>#{n:02d} · {sec//60:02d}:{sec%60:02d}</h3><a href="{full}"><img loading="lazy" src="{preview}" alt="장면 {n}"></a><p>수정 기준: <b>{reftext}</b> · {origin}</p><p>초기 기준: {LABELS[row["original_path_reference"]]}</p>{"".join(answers)}<details><summary>초기 판독 이유·모델 원문</summary><p>{html.escape(row["reason"])}</p><pre>{raw}</pre></details></article>')
    with (OUT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
    lines=['# 사용자 장면 수정 반영 재채점 — 2026-10-15','',
        '기존 저장 응답을 재채점했다. 새 추론이나 프롬프트 변경은 없다. 점수 변화는 정답 기준 수정에 따른 것이며 모델 개선 실험 결과가 아니다.',
        revised['scope'],'',
        '| 9번 기준 | 설정 | 전체 정확도 | 차단 검출 | 정상 오차단 |',
        '|---|---|---:|---:|---:|']
    table=[]
    for ref9,scenario in summary['scenarios'].items():
        for mode,v in scenario['modes'].items():
            vals=[LABELS[ref9],NAMES[mode],f"{v['correct']}/45 ({v['accuracy']*100:.1f}%)",
                  f"{v['blocked_correct']}/{v['blocked_total']} ({v['blocked_recall']*100:.1f}%)",
                  f"{v['normal_false_block']}/{v['normal_total']} ({v['normal_false_block_rate']*100:.1f}%)"]
            lines.append('| '+' | '.join(vals)+' |')
            table.append('<tr>'+''.join('<td>'+html.escape(x)+'</td>' for x in vals)+'</tr>')
    lines += ['', '9번의 두 선택을 각각 계산했다. 두 상태를 모두 정답으로 인정해 점수를 높이지 않았다.',
        '9번=차단일 때 기존 오답은 19·20·43번, 경로 개선형 오답은 8·19·20·21·40·43번이다. 9번=판단 불가이면 두 설정 모두 9번이 오답에 추가된다.',
        '새로 지정한 44번 정상은 두 설정 모두 맞혔다. 21번 정상 오차단은 경로 개선형에 남아 있다.','',
        '## 판단 불가를 없애는 방향','',
        '경로 출력을 정상/차단 두 상태로 단순화하는 실험을 권장한다. 이번 사용자 수정 기준에서는 선반·벽·고정 설비가 전방 진행 공간을 끝내는 경우도 차단에 포함한다. 장비 존재만으로 차단하지 않고, 장비 옆에 이어지는 열린 바닥이 보이면 정상으로 둔다.',
        '기존 unknown 응답의 사후 치환으로 구현하지 않고, 프롬프트와 출력 제약을 두 상태에 맞춰 다시 시험한다. 파일 읽기 실패·모델 실행 실패는 별도 실행 오류로 보존한다.',
        '이전 실측은 기존 속도형이 실제 영상 평균 0.458초, 경로 개선형이 0.544초였다. 이진화 자체의 정확도·속도 향상은 아직 측정하지 않았다. 새 이진 프롬프트를 만들 경우 이 45장은 이제 개발용으로 쓰고, 다른 새 구간에서 최종 검증해야 한다.','',
        '### 이진 경로 질문 초안','',
        '```text',
        '창고 이미지에서 카메라 앞의 바닥 공간이 앞으로 또는 옆으로 이어지는지 판단하세요.',
        '출력은 clear 또는 blocked 중 한 단어만 쓰세요.',
        'clear: 전경에서 앞으로 또는 물체 옆으로 이어지는 연속된 열린 바닥이 보입니다.',
        'blocked: 사람, 운반장비, 적재물, 선반, 작업대 또는 벽 때문에 진행 공간이 끊기거나 끝나며, 옆으로 이어지는 열린 바닥도 보이지 않습니다.',
        '사람이나 장비가 있다는 이유만으로 blocked로 판단하지 마세요. 옆으로 열린 통로가 이어지면 clear입니다.',
        '선반이나 벽을 정면으로 보고 진행 공간이 끝나는 장면은 blocked입니다.',
        '먼 물체나 통로 가장자리의 물체만으로 blocked로 판단하지 마세요.',
        '보이는 바닥의 연결만 평가하고, 보이지 않는 경로, 이동 방향, 거리 또는 실제 통과 폭은 추측하지 마세요.',
        '```','',
        '원래 프롬프트는 영어이며 위 내용은 의미 확인용 한국어 초안이다. 아직 실행·배포하지 않았다.']
    report='\n'.join(lines)+'\n'
    (ROOT/'reports/video_holdout_user_review_2026-10-15.md').write_text(report,encoding='utf-8')
    page='<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>사용자 판정 반영 재채점</title><style>body{font:16px/1.7 Malgun Gothic,sans-serif;background:#f3f6f8;color:#183245;margin:26px}section,article{background:white;padding:20px;border-radius:12px}table{border-collapse:collapse;width:100%}td,th{padding:12px;border-bottom:1px solid #ddd;text-align:left;white-space:nowrap}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:20px}img{width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#175a9e}</style><h1>사용자 장면 판정 반영 결과</h1><section><p><b>새 추론 없이, 기존 응답을 수정한 정답 기준으로 재채점했습니다.</b></p><p>'+html.escape(revised['scope'])+'</p><div style="overflow:auto"><table><thead><tr><th>9번 기준</th><th>설정</th><th>전체 정확도</th><th>차단 검출</th><th>정상 오차단</th></tr></thead><tbody>'+''.join(table)+'</tbody></table></div><p>수정 기준에서는 기존 속도형이 더 정확했습니다. 이진 프롬프트의 성능은 아직 측정하지 않았습니다.</p><a href="comparison.csv">CSV</a> · <a href="summary.json">집계 JSON</a> · <a href="../report.html">초기 임시 판독 평가</a><details><summary>재채점 범위·판단 불가 제거 제안·프롬프트 초안</summary><pre>'+html.escape(report)+'</pre></details></section><h2>전체 45장</h2><div class="grid">'+''.join(cards)+'</div></html>'
    (OUT/'report.html').write_text(page,encoding='utf-8')
    print(json.dumps(summary['scenarios'],ensure_ascii=False,indent=2))
    assert hashlib.sha256((DATA/'annotations.json').read_bytes()).hexdigest()==freeze['annotations_sha256']
    return 0

if __name__=='__main__':
    raise SystemExit(main())
