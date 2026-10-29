# 정상/차단 이진 경로 구현·검증 — 2026-10-15

기존 속도형의 사람·장비 질문을 그대로 유지하고 경로 질문 하나를 clear/blocked 두 단어로 제한했다. 선반·벽·작업대로 진행 공간이 끝나는 장면도 차단에 포함하며, 옆 연결 통로가 열려 있으면 정상으로 판단한다. 질의는 프레임당 3회이며 보정값·추가 경로 질문·가중치 변경은 없다.
기존 내부 상태값 clear/blocked_suspected는 유지하고 이 모드의 터미널 경로 표시는 정상/차단으로 바꿨다. 사람·장비의 unknown 및 파일 읽기·추론 실패 처리는 유지한다.
사용자가 요청한 이전 45장 중 9번은 별도 수정본에서 차단으로 확정했다. 그 45장은 이번 새 검증에 포함하지 않았다.

## 정확도

| 평가 | 설정 | 사람 | 운반장비 | 경로 |
|---|---|---:|---:|---:|
| 기존 확정50장 | 기존 속도형 | 44/50 (88.0%) | 38/50 (76.0%) | 38/50 (76.0%) |
| 기존 확정50장 | 정상/차단 이진형 | 44/50 (88.0%) | 38/50 (76.0%) | 38/50 (76.0%) |
| 새 영상60장 | 기존 속도형 | 50/60 (83.3%) | 54/60 (90.0%) | 43/60 (71.7%) |
| 새 영상60장 | 정상/차단 이진형 | 50/60 (83.3%) | 54/60 (90.0%) | 42/60 (70.0%) |

새60장 차단 검출은 기존 7/20 → 이진형 18/20, 정상 오차단은 4/40 → 16/40였다. 이진형은 차단 누락을 줄였지만 정상 오차단을 늘렸다. 전체 경로70%라는 최소 목표 충족을 두 오류의 동시 개선으로 해석하면 안 된다.

새60장은 AIHub S_I_050 00:15부터 30초 간격으로 고정 추출했다. 기존 50장의 AIHub 이미지와 이전 45장은 S_I_049/051/052이며 S_I_050과 다르다. 같은 산업시설 계열이므로 독립 새 현장 검증은 아니다.
새60장의 정답은 두 모드 추론 전에 4K 프레임에서 생성한 연락판과 1280px 확대 미리보기로 작성한 도우미 임시 판독이다. 항목별 경계 판독은 medium으로 표시하고 전체 갤러리에 공개했다. 기존50장은 사용자 확정 정답을 그대로 사용했다.
반복 3회는 속도·일치성 확인용이다. 정확도 표는 첫 회 이미지별 1개 응답으로 계산했다. 정답을 프롬프트에 넣거나 새60장 결과를 보고 프롬프트를 수정하지 않았다.

| 평가 | 항목 | 양성 검출 | 음성을 양성으로 오판 |
|---|---|---:|---:|
|old50|사람|21/22|4/27|
|old50|운반장비|26/29|9/21|
|old50|경로|4/7|9/43|
|new60|사람|14/22|2/38|
|new60|운반장비|38/39|5/21|
|new60|경로|18/20|16/40|

양성은 사람·장비의 있음, 경로의 차단이다. 음성은 사람·장비의 미관찰, 경로의 정상이다. unknown 기준/응답은 전체 정확도에 포함하되 양성/음성 표에는 별도 클래스다.

## 전처리 포함 지연

| 입력·범위 | 설정 | 응답 수 | 평균 | P95 | 최대 | 0.7초 초과 |
|---|---|---:|---:|---:|---:|---:|
|old50 디코딩 후 전처리+3항목 추론|기존 속도형|150|0.489초|0.582초|0.646초|0/150|
|old50 파일 읽기·디코딩 포함|기존 속도형|150|0.507초|0.588초|0.660초|0/150|
|old50 디코딩 후 전처리+3항목 추론|정상/차단 이진형|150|0.519초|0.615초|0.678초|0/150|
|old50 파일 읽기·디코딩 포함|정상/차단 이진형|150|0.537초|0.621초|0.692초|0/150|
|new60 디코딩 후 전처리+3항목 추론|기존 속도형|180|0.436초|0.463초|0.665초|0/180|
|new60 파일 읽기·디코딩 포함|기존 속도형|180|0.622초|0.668초|0.834초|3/180|
|new60 디코딩 후 전처리+3항목 추론|정상/차단 이진형|180|0.458초|0.486초|0.701초|1/180|
|new60 파일 읽기·디코딩 포함|정상/차단 이진형|180|0.647초|0.694초|0.871초|9/180|
|실제 영상 전처리+전체 추론|기존 속도형|127|0.456초|0.475초|0.738초|2/127|
|실제 프레임→출력 수신|기존 속도형|127|0.513초|0.543초|1.222초|4/127|
|실제 영상 전처리+전체 추론|정상/차단 이진형|121|0.487초|0.505초|0.775초|2/121|
|실제 프레임→출력 수신|정상/차단 이진형|121|0.534초|0.550초|1.178초|4/121|

pipeline은 디코딩된 전체 프레임을 512px로 축소하고 PNG/base64 인코딩한 뒤 사람·장비·경로를 모두 추론하고 해석할 때까지다. 파일 읽기부터의 시간은 별도 열로 공개했다. 모델 로딩·해시 검증·채점·저장은 제외했고 각 프로세스 첫 응답은 포함했다.
실제 영상은 S_I_050 09:00·16:00부터 각각30초, 설정별 두 구간을 실제 Jetson GUI로 재생했다. 최신 프레임만 분석하고 10fps 재생을 유지한다. 프레임→출력 수신은 UI 프로세스가 결과를 받은 시점까지이며 화면 픽셀 표시 시간을 실측한 것은 아니다.

## 목표 충족 여부

- old50: {'each_field_accuracy70': True, 'mean_pipeline700': True, 'mean_file_to_output700': True}
- new60: {'each_field_accuracy70': True, 'mean_pipeline700': True, 'mean_file_to_output700': True}
- live_mean_pipeline700: True

## 재현 및 실패 사례

- Qwen3-VL-2B-Instruct INT4 AWQ W4A16 group128, Jetson Orin NX16GB 40W, TensorRT Edge-LLM. 모델·해상도·양자화는 기존과 동일.
- T=0, seed=1, KV 문맥 재사용 없음. 동일 이미지의 인코더 임베딩은 해당 프레임 3질의 안에서 재사용.
- 설정별 데이터 집합별 새 프로세스 3회. 실행 순서는 기존→이진, 이진→기존, 기존→이진. 다른 설정 사이에 이미지 인코더 캐시를 공유하지 않음.
- 원본 이미지 해시·모델에 보낸 입력 해시·질의·응답 결합·고정 코드 해시·원본 영상 해시를 검산.
- 기존 정답을 바꾸지 않았고 새60장 기준은 추론 전에 파일 해시로 고정했다.

- old50 이진형 오답 번호: {'people': [6, 14, 16, 24, 26, 38], 'equipment': [17, 26, 27, 29, 31, 33, 34, 35, 36, 40, 43, 44], 'path': [11, 15, 17, 20, 21, 22, 23, 24, 31, 36, 42, 45]}
- old50 항목별 3회 결과 불일치: {'people': [], 'equipment': [], 'path': []}
- new60 이진형 오답 번호: {'people': [1, 2, 4, 5, 6, 7, 24, 26, 31, 33], 'equipment': [10, 42, 44, 51, 54, 60], 'path': [1, 7, 20, 22, 32, 35, 37, 38, 39, 40, 41, 42, 44, 48, 49, 52, 57, 58]}
- new60 항목별 3회 결과 불일치: {'people': [], 'equipment': [], 'path': []}

## 실행

Jetson 프로젝트 폴더에서:
```bash
bash scripts/run_video_fast.sh
```
새 영상으로 재생하려면:
```bash
bash scripts/run_video_fast.sh --video data/videos/S_I_050_Video.mp4
```
기존 속도형 비교 실행은 `--path-mode simple`을 붙인다. 기본값은 `path_binary_v1`이다.

실제 사용 프롬프트와 원문은 각 실행의 predictions.json, 응답은 responses.jsonl, 설치 백업 경로는 deployment.json에 보존했다.

## 실제 경로 프롬프트

```text
Look at the floor and the space ahead in this warehouse image.
Return ONLY clear or blocked.
clear: a connected open floor passage visibly continues from the foreground ahead or beside objects.
blocked: people, transport equipment, cargo, racks, workbenches or a wall interrupt or end the onward space, and no connected open passage is visible beside them.
A view ending at the face of stored goods, a rack, a workbench or a wall is blocked when no onward or side passage is visible.
People or equipment beside an open passage do not block it. A distant vehicle alone does not establish blockage if an open passage continues beside it.
An isolated patch of empty foreground is insufficient for clear. Inspect the visible floor connection.
Use visible evidence only. Do not infer hidden routes, movement, distance, physical clearance or safety. No explanation.
```

원문은 영어이며 실제 출력 허용값은 clear와 blocked 두 개다. 내부 상태와 기존 파서 호환을 위해 blocked는 blocked_suspected로 저장하고 터미널에서는 차단으로 표시한다.
벤치마크 종료 뒤 MOCK 전용 unknown 표시 호환성을 보완하고 실제 기본 실행을 한 번 더 점검했다. 실제 모델의 프롬프트·허용값·전처리·3회 질의에는 변경이 없다. 해당 확인은 post_validation_fix.json에 보존하며 MOCK 결과는 성능 수치에 포함하지 않았다.
