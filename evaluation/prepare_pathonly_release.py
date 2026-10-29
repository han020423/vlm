"""실측 채택 조건을 통과한 경로 설정만 기본 실행에 반영한다."""
import hashlib,json,shutil
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/pathonly_20261016'
s=json.loads((OUT/'summary.json').read_text(encoding='utf-8'));assert s['adopt']
mode=s['freeze']['profiles']['selected']
launcher=ROOT/'scripts/run_video_fast.sh';old=launcher.read_text(encoding='utf-8')
assert '--path-mode prompt512_equipment_v1' in old
text=old.replace('--path-mode prompt512_equipment_v1','--path-mode '+mode).replace('출력 보정은 사용하지 않는다.','경로에만 검증한 작은 출력 보정을 적용한다.')
launcher.write_text(text,encoding='utf-8',newline='\n')
video=ROOT/'scripts/run_video_vlm.py';text=video.read_text(encoding='utf-8')
text=text.replace('from src.prompt512 import MODES as PROMPT512_MODES','from src.prompt512 import MODES as PROMPT512_MODES\nfrom src.path_selected import PATH_ONLY_MODE')
text=text.replace('(BINARY_MODE, REFINED_MODE, DETAIL_MODE) + PROMPT512_MODES else','(BINARY_MODE, REFINED_MODE, DETAIL_MODE, PATH_ONLY_MODE) + PROMPT512_MODES else')
video.write_text(text,encoding='utf-8')
lines=['# 경로만 개선 — 최신 확정110장','',
    f'현재 속도형 기본값은 `{mode}`. `bash scripts/run_video_fast.sh`로 실행한다. 전 항목512px·같은 프레임 시각 임베딩 공유·3회 질의. 사람·장비 질문과 판정,AWQ 모델 유지.','',
    '경로에만 적용한 고정 출력 보정: `'+json.dumps(s['freeze']['output_biases'])+'`. 모든 사진에 같은 값을 사용하며 사진별 정답·번호에 따른 분기는 없다.','',
    '확정50장과사용자 검토60장만 사용했다.50장의29·33·34번 장비없음·31번 경로차단 수정 반영. 경로 후보 탐색 뒤 선택을 고정하고 새 프로세스로 기존·개선 각2회씩 비교했다. 정확도는 첫 회의 고유사진, 속도는2회 전체 요청이다. 이110장으로 고른 개발용 결과이며 독립 새 영상 검증이 아니다.','',
    '| 자료 | 설정 | 사람 | 장비 | 경로 | 오차단 | 차단 누락 | 전처리+3항목 평균 | P95 | 파일 읽기·디코딩 포함 평균 |',
    '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for d,g in s['datasets'].items():
    for p,v in g.items():
        sc=v['score'];e=v['errors']['path'];t=v['timings']
        lines.append('|'+d+'|'+p+'|'+'|'.join(f"{sc['correct'][f]}/{sc['requests']} ({sc['accuracy'][f]*100:.1f}%)" for f in ('people','equipment','path'))+f"|{len(e['false_positive'])}|{len(e['miss'])}|{t['pipeline_ms']['mean']/1000:.3f}秒|{t['pipeline_ms']['p95']/1000:.3f}초|{t['file_to_output_ms']['mean']/1000:.3f}초|")
for d,g in s['datasets'].items():lines+=['',d+' 경로 수정·새 오답: '+json.dumps(g['selected']['changes']['path'],ensure_ascii=False)]
lines+=['','첫 요청 포함, 모델 로딩·해시검산·채점·저장은 제외. 탐색 시간은 같은 이미지 캐시를 공유했으므로 최종 속도로 쓰지 않았다. 평균0.7초 이하가 매 요청0.7초 이내를 뜻하지는 않는다.','',
    '## 경로 질문','',s['freeze']['queries']['selected'][2][1],'',
    '[전체 비교](../results/pathonly_20261016/report.html) · [50장 이미지](../results/pathonly_20261016/old50/report.html) · [60장 이미지](../results/pathonly_20261016/dev60/report.html). 실제 VLM 원문과 사용자 정답 설명을 구분했다.','',
    '이전 재현: `bash scripts/run_video_fast.sh --path-mode prompt512_equipment_v1`.','']
doc='\n'.join(lines).replace('秒','초');report=ROOT/'reports/pathonly_2026-10-16.md';report.write_text(doc,encoding='utf-8')
readme=ROOT/'README.md';text=readme.read_text(encoding='utf-8');first,rest=text.split('\n',1)
text=first+'\n\n2026-10-16 경로 후속 개선: **현재 기본값은 `'+mode+'`**이다. 전 항목512px·사람/장비 질문 유지. 경로 질문과 작은 고정 출력 보정만 변경했다. [경로 최종 실측](reports/pathonly_2026-10-16.md), [110장 이미지·판정](results/pathonly_20261016/report.html). 아래는 이전 비교·정답 수정 기록이다.\n\n'+rest
text=text.replace('**현재 기본값은 `prompt512_equipment_v1`, 전 항목512px·출력 보정 없음**','**당시 기본값은 `prompt512_equipment_v1`, 전 항목512px·출력 보정 없음**')
readme.write_text(text,encoding='utf-8')
stage=ROOT/'.cache/pathonly_release_20261016';files=['scripts/run_video_fast.sh','scripts/run_video_vlm.py','README.md','reports/pathonly_2026-10-16.md']
for name in files:
    dst=stage/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
release=dict(created_at=datetime.now(timezone.utc).isoformat(),mode=mode,image_edge=512,confirmed_only=True,
    output_biases=s['freeze']['output_biases'],summary_sha256=hashlib.sha256((OUT/'summary.json').read_bytes()).hexdigest(),
    source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files})
(stage/'release.json').write_text(json.dumps(release,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(release,ensure_ascii=False))
