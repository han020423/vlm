"""확정 비교 결과에서 채택 가능한512px 설정과 실행 문서를 준비한다."""
from datetime import datetime,timezone
import hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/prompt512_20261016'
s=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
p=s['recommended_profile'];mode=s['default_mode']
assert p=='equipment', '선택 결과에 맞게 공개 설명을 다시 작성해야 합니다.'
assert s['confirmed_only'] and s['image_edge']==512
for d,g in s['datasets'].items():
    v=g[p]
    assert v['score']['each_field_70_pass'] and not v['score']['failed']
    assert v['timings']['pipeline_ms']['mean']<=700
    assert not any(v['repeat_disagreement'].values())
launcher='''#!/usr/bin/env bash
# 전체 프레임의 긴 변512px를 사람·장비·경로가 공유한다. 출력 보정은 사용하지 않는다.
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$TASK_ROOT/scripts/run_video_vlm.sh" --state-mode separate --path-mode MODE \\
    --preprocess opencv_area --transport shared_memory --image-edge 512 "$@"
'''.replace('MODE',mode)
(ROOT/'scripts/run_video_fast.sh').write_text(launcher,encoding='utf-8',newline='\n')
lines=['# 512px 프롬프트 비교 — 확정110장','',
       f'기본 실행: `bash scripts/run_video_fast.sh` → `{mode}`. 모든 항목 긴 변512px 전체 프레임, 같은 시각 임베딩 공유, 출력 보정 없음.','',
       '장비 질문에 바퀴·운반카트와 작업·거치 구조물을 구분하는 두 문장을 추가한 후보와, 경로 연결을 짧게 명시한 후보를 시험했다. 기존·장비만·경로만·둘 다 네 조건을 집합별 새 프로세스2회씩 실행했다. 두 번째는 순서를 뒤집었다.','',
       '장비 변경만 선택했다. 제안한 경로 변경은50장의 오차단과60장의 차단 누락이 늘어 채택하지 않았다. 경로 질문은 기존 이진형을 유지한다.','',
       '| 자료 | 설정 | 사람 | 장비 | 경로 | 평균 전처리+3항목 추론 | P95 | 파일 읽기·디코딩 포함 평균 |','|---|---|---:|---:|---:|---:|---:|---:|']
for d,g in s['datasets'].items():
    for key in ('baseline','equipment','path','both'):
        v=g[key];score=v['score'];t=v['timings']
        lines.append('|'+d+'|'+key+'|'+'|'.join(f"{score['correct'][f]}/{score['requests']} ({score['accuracy'][f]*100:.1f}%)" for f in ('people','equipment','path'))+
                     f"|{t['pipeline_ms']['mean']/1000:.3f}초|{t['pipeline_ms']['p95']/1000:.3f}초|{t['file_to_output_ms']['mean']/1000:.3f}초|")
lines+=['','| 자료 | 설정 | 항목 | 오탐 | 누락 |','|---|---|---|---:|---:|']
for d,g in s['datasets'].items():
    for key in ('baseline','equipment','path','both'):
        for f in ('equipment','path'):
            e=g[key]['errors'][f];lines.append(f"|{d}|{key}|{f}|{len(e['false_positive'])}|{len(e['miss'])}|")
lines+=['','정확도·오탐·누락은 첫 실행의 고유 사진 기준이다. 시간은2회 전체 요청이며 첫 요청 포함, 모델 로딩·해시 검산·채점·저장 제외. 파일 읽기·디코딩은 따로 표시했다. 새 영상 정확도나 실제 재생 지연을 측정한 결과는 아니다. 이110장으로 비교·선택했으므로 독립 검증 성능이 아니다.','',
        '결과: [110장 비교 화면](../results/prompt512_20261016/report.html), [50장 이미지](../results/prompt512_20261016/old50/report.html), [60장 이미지](../results/prompt512_20261016/dev60/report.html). 실제 VLM 원문은 각 pass 폴더의 responses.jsonl과 predictions.json에 보존했다. 정답 설명은 VLM 설명이 아니다.','',
        '기존512px 재현: `bash scripts/run_video_fast.sh --path-mode path_binary_v1`.',
        '미채택 경로 후보 재현: `bash scripts/run_video_fast.sh --path-mode prompt512_path_v1`.','']
doc='\n'.join(lines);(ROOT/'reports/prompt512_2026-10-16.md').write_text(doc,encoding='utf-8')
readme=ROOT/'README.md';text=readme.read_text(encoding='utf-8')
text=text.replace('현재 속도형 기본값은 **`state_detail_v1`**이다.', '이전 해상도 비교에서 사용한 설정은 **`state_detail_v1`**이었다(아래는 당시 측정 기록).')
intro=f'''\n2026-10-16 후속 비교: **현재 기본값은 `{mode}`, 전 항목512px·출력 보정 없음**이다. 장비 질문만 두 문장 보강했고 경로는 기존 질문을 유지한다. 장비 오탐은 확정50장에서9→8건, 확정60장에서13→11건이며 누락은3건·0건으로 같다. 짧은 경로 질문은 차단 누락/오차단이 늘어 미채택했다. [512px 비교 결과](reports/prompt512_2026-10-16.md), [110장 이미지·판정](results/prompt512_20261016/report.html).\n'''
first,rest=text.split('\n',1);readme.write_text(first+'\n'+intro+'\n'+rest,encoding='utf-8')
stage=ROOT/'.cache/prompt512_release_20261016';files=['scripts/run_video_fast.sh','scripts/run_video_vlm.py','README.md','reports/prompt512_2026-10-16.md']
for name in files:
    dst=stage/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
release=dict(created_at=datetime.now(timezone.utc).isoformat(),mode=mode,image_edge=512,confirmed_only=True,output_biases={},
             source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files})
(stage/'release.json').write_text(json.dumps(release,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(release,ensure_ascii=False))
