# 2026년 10월 6일 시멘틱 출력과 속도 비교 기록

이 문서는 재설치 전 구조화 출력·25W·프롬프트·해상도 및 상태 출력 비교를 보존한다.
본문의 ‘현재’, ‘기본값’, ‘다음 단계’는 해당 실험 당시 기준이다. 현재 실행법은 [프로젝트 README](../README.md)를 따른다.
원본 응답·실패·채점 한계와 실험별 측정 범위는 삭제하지 않았다.
실험일: 2026-10-06. 문서 정리일: 2026-10-13.

### 2026-10-06 구조화 출력 실측 결과

Jetson Orin NX 16GB, 25W(모드 3), 기존 llama.cpp CUDA 커밋과 F16 가중치로
실행했다. 두 모델에 같은 12장·공통 영어 Prompt·512px 긴 변·문법 제약·생성 상한
512를 적용했다. 모델별 로딩은 한 번이며 결과는 자동 재시도하거나 보수하지 않았다.
추론 중 CUDA 라이브러리 로딩과 `tegrastats` GPU 사용률 99%를 확인했다.

| 항목 | LFM2.5-VL-450M | Qwen3-VL-2B |
|---|---:|---:|
| 추론 응답 수신 성공 | 12/12 | 12/12 |
| JSON·교차 필드 검증 통과 | 8/12 | 8/12 |
| 평균 처리 시간 | 14.246초 | 39.429초 |
| 중앙값 처리 시간 | 14.235초 | 46.734초 |
| 최소~최대 처리 시간 | 13.518~15.741초 | 19.067~50.054초 |
| 평균 생성 토큰 | 321.17 | 302.00 |
| 최초 로딩 시간(처리 시간과 별도) | 1.533초 | 8.071초 |

처리 시간은 12장 모두의 이미지 읽기·추론·검증·이벤트 변환을 포함하며 모델 로딩과
결과 저장은 제외한다. `8/12`는 **정확도나 이벤트 검출 성공률이 아닌 형식·일관성
검증 통과 개수**다. 1초 처리 주기는 달성하지 못했다. PyTorch Qwen2·SmolVLM과
다른 GGUF 후보는 이번 구조화 품질 실측에 포함하지 않았다.

검증 실패는 LFM의 04·08·09·10번 사람 객체/상태 충돌 4건,
Qwen의 02·06·07·12번 미존재·잘못된 관계 객체 ID 4건이다.
문법 제약 없이 Prompt만 사용한 선행 LFM 시험도 보존했다. 생성 상한 384 조건에서
12장 응답 수신, 검증 통과 0장, 잘림 11장·스키마 불일치 1장, 평균 16.555초였다.
문법 시험은 토큰 상한도 변경했으므로 두 결과를 문법 제약만의 인과 비교로 보지 않는다.

내용 검토에서 확인한 중요한 문제:

- 두 모델 모두 05번에서 사람을 잘못 검출했다. Qwen은 08·09·10번에서도 사람 오탐.
- LFM은 03번 사람–상자 관계 외에 사람이 팔레트와 화물까지 들고 있다는 관계를 생성.
- 시야 저하 참고 양성 06·07·11·12번에서 LFM은 4건 모두 시야 저하를 검출하지 못함.
  Qwen은 11번 미검출이며 06·07·12번은 관계 ID 오류로 전체 처리 실패.
- 03번 조건부 이동경로 차단 의심은 두 모델 모두 `unknown`으로 미판정.
  다른 이동경로 23항목은 미주석이므로 이 결과로 경로 정확도·오탐률을 계산하지 않음.
- 어둡거나 흐린 장면의 사람 유무 참고 정답은 `unknown`이다. 모델이 사람을 단정한
  경우를 확정 오탐률로 계산하지 않고 불확실성 처리의 직접 검토 대상으로 남김.

따라서 **평가·검증·이벤트 변환 기능은 구현했지만 이 설정을 AMR 운영에 그대로
적용할 품질·속도는 확보하지 못했다.** 다음 비교에서는 Prompt 예시의 객체 편향,
관계 출력 복잡도와 생성 길이를 먼저 점검하고, 변경 전·후를 별도 결과로 측정해야 한다.
이번 실패 응답을 정답에 맞게 수정하거나 RAG로 해결됐다고 간주하지 않는다.

원본·비교 파일:

```text
results/representative_12_20261006_semantic/
  lfm25_450m/predictions.json, benchmark.csv, review/review.json, review/review.csv
results/representative_12_20261006_semantic_grammar/
  lfm25_450m/predictions.json, benchmark.csv, review/review.json, review/review.csv
  qwen3vl2b/predictions.json, benchmark.csv, review/review.json, review/review.csv
  environment.json, gpu_sample.txt
results/semantic_single_20261006/
  lfm25_450m/predictions.json, benchmark.csv
```

단일 이미지 CLI도 03번으로 실제 실행했다(LFM, 문법 제약, 전방 시야 가정 없음).
응답 수신·검증이 성공하고 이동경로는 `unknown`으로 유지했다. 이는 별도 기능 시험이며
위 12장 평균에 합치지 않았다. 단위 테스트 14건은 PC와 젯슨에서 통과했고,
기존 CLI 기본값(Prompt·128토큰) 유지 및 JSON/CSV 구조화 결과 왕복도 확인했다.


## 2026-10-06 25W 재측정과 속도 실험

Jetson Orin NX 16GB의 25W 모드에서 대표 이미지 12장을 사용했다.
기존 설정 6개 후보 72건, 짧은 Prompt 6개 후보 72건, 해상도 제한 2개 후보의
512px·256px 조건 48건을 합쳐 192건을 실제 실행했고 모두 실행에 성공했다.
이 성공은 응답 정확도나 이벤트 검출 정확도를 뜻하지 않는다.

JetPack·PyTorch·Transformers·llama.cpp 빌드·모델 가중치는 유지했다.
양자화 실험은 아직 하지 않았고 GGUF 가중치도 기존 F16/BF16이다.
모델은 각 Batch에서 한 번 로드했다. 다운로드는 하지 않았으며 캐시를 오프라인으로
사용했다. 모델 로딩은 추론 지연과 별도로 기록하고, 별도 워밍업 없이 첫 이미지의
초기 실행 비용을 포함했다. RAG·영상 시계열·구조화된 AI Event는 실행하지 않았다.

### 기존 Prompt와 짧은 Prompt 비교

아래 값은 이미지 읽기부터 결과 수신까지의 평균 전체 Latency다.
15W는 10월 2일 기록이며 25W는 10월 6일 실측이다. 각 조건은 이미지당 한 번씩
실행했으므로 반복 측정에 따른 변동 폭을 검증한 결과가 아니다.

| 모델 | 15W 기존 Prompt | 25W 기존 Prompt | 25W 짧은 Prompt |
| --- | ---: | ---: | ---: |
| SmolVLM-500M | 9.515초 | 8.777초 | 6.209초 |
| LFM2.5-VL-450M | 10.120초 | 8.131초 | 5.340초 |
| Qwen3.5-0.8B | 19.035초 | 14.813초 | 5.110초 |
| Qwen3-VL-2B | 22.893초 | 20.896초 | 9.038초 |
| Cosmos-Reason2-2B | 21.620초 | 19.651초 | 11.163초 |
| Qwen2-VL-2B | 26.689초 | 23.467초 | 22.068초 |

같은 모델의 기존 조건에서는 이미지 순서·Prompt·생성 설정 일치를 확인했다.
일부 모델의 응답과 생성 Token 수는 달라졌으므로 속도 차이를 전력 변경만의
정확한 효과량으로 해석하지 않는다. 모델 간에는 런타임·전처리도 다르다.

짧은 Prompt는 다음과 같다. 출력 상한은 128토큰 그대로 유지했으며,
25단어는 Prompt 지시이지 강제 잘라내기 규칙이 아니다. 실제로 일부 응답은 초과했다.

```text
Analyze this AMR warehouse image. In one sentence of at most 25 words, describe the main visible objects and their positions or relationships. Do not infer movement, hidden objects, intent, or safety. Say uncertain when unclear.
```

짧은 Prompt에서 GGUF 후보 4개와 SmolVLM은 생성 상한에 도달하지 않았다.
Qwen2-VL은 12장 중 6장이 128토큰 상한에 도달했으며, 장황한 설명과 행동·용도
추측이 남았다. 이 조건을 최종 시멘틱 JSON 출력 성능으로 해석하면 안 된다.

### 전송 이미지 해상도 제한

짧은 Prompt·128토큰 상한·기존 런타임 설정을 유지하고 `--image-max-edge`만
추가했다. 표의 해상도는 전송 이미지의 긴 변 상한이며 내부 비전 인코더 해상도가 아니다.

| 모델 | 원본 평균 | 512px 평균 / 중앙값 | 256px 평균 / 중앙값 |
| --- | ---: | ---: | ---: |
| LFM2.5-VL-450M | 5.340초 | 2.275초 / 2.105초 | 2.104초 / 1.937초 |
| Qwen3.5-0.8B | 5.110초 | 3.944초 / 3.846초 | 3.778초 / 3.674초 |

LFM의 최소~최대는 512px에서 1.735~3.906초, 256px에서 1.616~3.404초였다.
두 축소 조건의 이미지별 실제 입력 Token 수는 동일했다. LFM은 314~322,
Qwen3.5는 318~326이었다. 512px에서 256px으로 줄인다고 내부 입력 토큰이
더 줄지는 않았으며 응답 길이와 측정 변동도 함께 봐야 한다.
LFM의 평균 decode는 512px에서 1.268초, decode 외 구간은 1.007초였다.
decode 외 구간에는 파일 읽기·축소·인코딩·비전 처리·prefill·HTTP 왕복 등이 포함되며
순수 비전 인코더 시간으로 표시하지 않는다.

**현재 조건에서 1초 목표는 달성하지 못했다.** 평균 약 2초의 짧은 설명이 가능해진
것이며 RAG와 시멘틱 JSON을 포함한 시스템의 처리 주기는 아직 측정하지 않았다.
기본 해상도는 자동으로 변경하지 않고 0, 즉 원본 유지로 남겼다.

### 실제 응답 검토와 제한사항

- 03번: SmolVLM의 짧은 응답은 상자를 들고 있는 작업자를 흰 상자를 밀고 있는
  사람으로 설명했다. 실행 성공과 내용 정확도가 다르다는 사례다.
- 07번: 빠른 두 후보는 원본·축소 조건에서 원거리 AMR을 명확하게 언급하지
  않고 일반 창고로 설명했다. 속도 개선만으로 모델을 확정하지 않는다.
- 07번: 짧은 Prompt의 Qwen3-VL과 Cosmos는 AMR을 언급했다. 기존 긴 응답에서
  설명 예산을 소진한 것과 모델의 식별 능력을 혼동하지 않도록 한다.
- 11번: 기존 Prompt의 Cosmos는 이번에도 `There are no objects present.`로
  잘못 답했으나 짧은 Prompt에서는 문·표지판을 설명했다. 조건에 따라 오류가 달라진다.
- 05번: 256px Qwen3.5는 정지 이미지에서 AMR이 이동 중이라고 추측했다.
  입력 축소만으로 환각 문제가 해결되는 것은 아니다.
- 블러·가림 영역은 일관되게 판단 불가로 처리되지 않았다. 일부 응답은
  불명확함을 언급했지만 아직 정량 기준으로 평가하지 않았다.

1초 간격 `tegrastats` 표본 중 이번 실험 전체의 최대 센서 온도는 64.75°C였다.
6개 후보 기존 설정 평가의 전체 RAM 최대 표본은 11,305MB였고 GPU 사용률 최대
표본은 99%였다. 이 RAM 값은 모델별 CUDA 할당량이나 연속 측정 최대치가 아니다.
실제 소비전력(W)은 측정하지 않았고 전력 모드만 확인했다. EMC 상세 조회에는
일반 사용자 권한 오류가 있었지만 전력 모드 이름·번호는 25W·3으로 확인했다.
이 시험은 장기 운영 안정성 또는 열·전원 인증 시험이 아니다.

### 재실행과 원본 결과

다음 예시는 GGUF 후보의 짧은 Prompt와 512px 조건이다. 출력 경로는 재실행마다
새 경로로 지정한다. 기본 조건 비교에는 `--prompt`와 `--image-max-edge`를 생략한다.

```bash
cd /home/hana/Desktop/vlm
compact_prompt='Analyze this AMR warehouse image. In one sentence of at most 25 words, describe the main visible objects and their positions or relationships. Do not infer movement, hidden objects, intent, or safety. Say uncertain when unclear.'
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B evaluation/run_gguf_benchmark.py \
  --model lfm25_450m --dataset data \
  --image-manifest data/representative_images.json \
  --prompt "$compact_prompt" --max-new-tokens 128 --image-max-edge 512 \
  --output-root results/compact_512_repeat
```

Qwen3.5는 `--model qwen35_08b`로 바꾼다. PyTorch 후보는
`evaluation/run_benchmark.py`로 실행하며 `--image-max-edge` 옵션을 지원하지 않는다.
별도 패키지 설치는 필요하지 않고 기존 `.venv`를 사용한다.

원본은 `results/representative_12_20261006_25w` 및 이름 뒤에
`_compact`, `_compact_512`, `_compact_256`이 붙은 각 폴더에 보관했다.
각 폴더의 `environment.json`, `runs.json`, `tegrastats.log`와 모델별 JSON/CSV·로그를
PC와 젯슨에 보관했다. 축소 옵션 추가 전후의 코드 SHA-256도 환경 기록에서 구분한다.
192건의 JSON/CSV 응답·지연 일치, 원본 이미지 불변, PC·젯슨 원본 파일 90개의
SHA-256 일치를 확인했다. 평가 종료 후 직접 시작한 서버와 측정 프로세스는 종료했다.

요약: [summary.json](../results/summary_20261006_25w/summary.json),
[summary.csv](../results/summary_20261006_25w/summary.csv).
이 속도 실험의 후속 과제였던 개발용 객체·이벤트 비교와 내부 출력 형식 검증은
위 2단계 절에서 다룬다. 모델 최종 선정·RAG 포함 지연 측정·IPC 통신은 아직 남아 있다.

## 결과 파일

### 짧은 상태 출력 비교

`--semantic --semantic-profile status`는 객체 ID·위치·관계·장문 요약을 제외하고
사람, 운반장비 종류, 시야, 이동경로, 최대 12단어의 근거만 요청하는 개발용 비교 모드다.
최종 시멘틱 요구사항을 삭제하거나 ACS 인터페이스를 확정한 것이 아니다.
생성하지 않은 객체·관계·요약은 null로 보존하며 Python에서 임의로 채우지 않는다.

영어 공통 Prompt에는 사람이 있다는 긍정 JSON 예시를 넣지 않는다. 운반장비 목록의
빈 배열은 판독 가능한 영역에서 미관찰, `["unknown"]`은 장비 존재 판정 불가를 뜻한다.
시야 저하와 이동경로 확인 불가는 별도로 판단한다. 기본값에서는 이동경로를 unknown으로
제한하며, `--forward-view`를 명시한 개발 시험에서만 경로 상태를 평가한다.

새 패키지 설치 없이 젯슨의 기존 `.venv`와 CUDA llama.cpp를 사용한다.
단일 이미지 테스트 예시:

```bash
cd /home/hana/Desktop/vlm
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B evaluation/run_gguf_benchmark.py \
  --model lfm25_450m --image data/images/03_aihub_person_box_frame_025470.jpg \
  --semantic --semantic-profile status --semantic-grammar \
  --max-new-tokens 128 --image-max-edge 512 \
  --output-root results/status_single_repeat
```

Batch Benchmark와 개발용 주석 비교 예시:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B evaluation/run_gguf_benchmark.py \
  --model lfm25_450m --dataset data/images --image-manifest data/representative_images.json \
  --semantic --semantic-profile status --semantic-grammar --forward-view \
  --max-new-tokens 128 --image-max-edge 512 --warmup \
  --output-root results/status_grammar_repeat
.venv/bin/python -B evaluation/evaluate_results.py \
  --predictions results/status_grammar_repeat/lfm25_450m/predictions.json \
  --include-conditional --output-dir results/status_grammar_repeat/lfm25_450m/review
```

Qwen3-VL-2B는 `--model qwen3vl2b`로 바꾼다. 같은 짧은 Prompt에서 문법 강제의 영향을
비교하려면 `--semantic-grammar`만 빼고 **새 출력 경로**를 지정한다.
기존 긴 출력은 `--semantic-profile full --max-new-tokens 512 --semantic-grammar`로 비교한다.
`--warmup`은 같은 서버에서 첫 이미지를 한 번 준비 추론하고, 원본 준비 응답은
`warmup_result`에 보존하되 본 평가의 12장·평균 지연에는 포함하지 않는다.
모델은 각 실행에서 한 번 로드하고 실행이 끝나면 직접 시작한 서버만 종료한다.

결과는 기존과 같이 `predictions.json`, `benchmark.csv`에 저장한다. 형식 성공률과
내용 일치는 다르다. 개발 주석의 unknown·미주석 경로·조건부 경로를 분리하며,
짧은 모드에서 요청하지 않은 일반 객체는 누락으로 채점하지 않는다.
운반장비의 필수 범주와 5개 이벤트 상태는 비교하되 최종 정확도·안전 성능으로 해석하지 않는다.
`review.json`의 `raw_state_diagnostics`는 파싱 가능한 원본의 개별 상태를 별도로
비교한다. 근거 길이 초과·객체 관계 오류로 전체 검증에 실패한 응답도 개별 상태는
진단할 수 있으나, 이를 정상 출력이나 AI Event로 복구하지 않는다. 정답 unknown은
사람 유무의 이진 일치율에서 제외하고 unknown 유지 여부를 따로 기록한다.

회귀 테스트는 `.venv/bin/python -B -m unittest evaluation.test_semantic -v`로 실행한다.

#### 2026-10-06 실제 비교 결과

Orin NX 16GB·25W·기존 llama.cpp CUDA F16에서 같은 12장을 같은 순서로 평가했다.
전송 이미지 긴 변 512px, 내부 이미지 토큰 256~768, context 4096, threads 4,
temperature 0·seed 1·cache_prompt false를 유지했다. 모델은 조건별로 한 번 로드했다.
각 조건의 준비 추론 1회는 제외했다. 본 평가 72건과 준비 추론 6건을 분리해 보존한다.

| 모델 | 조건 | 평균 / 중앙값 | 평균 생성 토큰 | 전체 형식·일관성 검증 | 원본 사람 상태 일치 | 원본 시야 상태 일치 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LFM2.5-VL-450M | 긴 출력 + 문법 강제 | 14.131 / 14.231초 | 321.167 | 8/12 | 3/8 | 8/12 |
| LFM2.5-VL-450M | 짧은 상태 + 문법 강제 | 4.747 / 4.685초 | 92.083 | 9/12 | 5/8 | 8/12 |
| LFM2.5-VL-450M | 짧은 상태, 문법 강제 없음 | 4.506 / 4.529초 | 88.250 | 0/12 | 0/8 | 8/12 |
| Qwen3-VL-2B | 긴 출력 + 문법 강제 | 39.275 / 46.648초 | 302.000 | 8/12 | 4/8 | 8/12 |
| Qwen3-VL-2B | 짧은 상태 + 문법 강제 | 10.666 / 10.818초 | 64.917 | 9/12 | 8/8 | 11/12 |
| Qwen3-VL-2B | 짧은 상태, 문법 강제 없음 | 10.924 / 11.120초 | 67.250 | 7/12 | 5/8 | 12/12 |

위 일치는 개발용 정답과 파싱 가능한 **허용 상태값**의 일치다. 최종 정확도가 아니다.
원본 상태 일치는 전체 검증 실패 응답의 개별 필드도 포함한다. 잘못된 상태값은 임의로
보정하지 않는다. 따라서 `none` 같은 미허용 값은 사람 미관찰의 정답으로 채점하지 않는다.
사람 유무 정답이 unknown인 06·07·11·12번은 8장의 이진 일치 분모에서 제외했다.
시야는 개발용 정성 기준이 있는 12장 모두를 참고 비교했다. 반복 측정은 조건별 1회뿐이다.

검증을 통과한 결과만 보면, 짧은 문법 강제의 사람 상태 일치는 LFM 4/8·Qwen 6/8,
시야 상태 일치는 LFM 7/12·Qwen 8/12다. 실패·미판정도 이 분모에 남긴다.
이 수치와 원본 상태 일치를 혼동하지 않는다. 모든 72건의 모델 호출은 응답을 반환했고
생성 상한 도달 없이 `finish_reason=stop`이었다. 코드 종료값 1은 일부 구조화 검증 실패다.

확인한 주요 한계:

- 짧은 문법 강제는 긴 출력 대비 평균 지연이 LFM 약 66.4%, Qwen 약 72.8% 줄었다.
  Prompt·출력 정보량·생성 상한도 함께 바뀌었으므로 토큰 감소 하나의 독립 효과로 단정하지 않는다.
- LFM은 짧은 문법 강제에서 모든 이미지에 운반장비 5종을 전부 나열했다. 필수 범주를
  포함했다고 장비 분류가 정확한 것이 아니다. 사람 양성 01·02·03번은 출현 확정이 0/3이었다.
- Qwen은 짧은 문법 강제에서 사람 유무가 확정된 8장의 원본 상태를 모두 맞췄지만,
  정답 unknown인 4장에서는 모두 not_observed로 단정했다. 판단 불가 대응은 해결되지 않았다.
- Qwen은 01·02번 팔레트잭을 포크리프트 등으로 오인했고, 05번에는 AMR도 추가했다.
  사용자 확인 AMR이 있는 06·07번에서는 amr 범주를 출력하지 못했다.
- Qwen의 짧은 문법 강제는 시야 저하 06·07·11·12번을 검출했지만 03번 얼굴 블러도
  장면 시야 저하로 판정했다. 얼굴 블러만으로 시야 저하를 확정하지 않는 개발 기준과 다르다.
- 짧은 문법 강제의 3건씩 검증 실패는 근거 문장의 12단어 제한 초과였다.
  LFM은 02·03·10번, Qwen은 01·04·07번이다. 응답을 잘라 통과시키지 않았다.
- Qwen 03번의 blocked_suspected는 전방 주행 시야로 가정한 조건부 개발 사례에서만
  일치한 것이다. 다른 경로 항목은 미주석이므로 채점하지 않고 실제 이동 불가로 해석하지 않는다.
- 문법은 JSON 형식을 보조하지만 사람·장비·시야 판단의 사실성을 보장하지 않는다.
  출력 이유에 움직임·주행 가능 여부를 추측하는 표현도 남았으므로 상태 일치만으로 승인하지 않는다.

평균 decode는 긴/짧은 문법 강제에서 LFM 13.079/3.751초, Qwen 35.987/7.584초였다.
이는 서버가 기록한 생성 구간이며 전체 Latency와 다르다. **1초 목표는 달성하지 못했다.**
RAG·객체탐지·IPC 영상 입력을 포함한 시스템의 주기나 운영 성능도 측정하지 않았다.

추가 단일 이미지 시험은 Qwen·03번·전방 시야 가정 없음으로 실행했다. 원본은 people=present,
path=unknown이었으나 이유 길이 제한 초과로 전체 검증에 실패했다. 이를 통과 사례로 표시하지 않는다.
CLI 종료값 1이더라도 `predictions.json`과 오류 기록을 먼저 확인한다.

배치 GPU 표본 1,160개에서 사용률 최대 99%, 전체 RAM 최대 9,360MB, 센서 온도 최대
64.093°C를 기록했다. CUDA0: Orin 장치와 실행 중 서버의 CUDA·cuBLAS·ggml-cuda 라이브러리도
확인했다. 이 값은 모델별 VRAM 또는 장기 운영 안정성·실제 소비전력 측정이 아니다.

결과는 PC와 젯슨의 `results/status_comparison_20261006_1535/`에 보관한다.
`full_grammar`, `status_grammar`, `status_prompt` 아래에 모델별 원본과 개발용 검토가 있으며,
`single_no_forward`는 배치 집계와 별도의 단일 시험이다. `environment.json`은 측정 조건,
`source_used.tar`·`source_sha256.txt`는 추론 당시 코드, `source_before`는 수정 전 복구용 코드다.
사후 개별 상태 진단은 추론 결과를 변경하지 않고 별도의 검토·요약 파일을 다시 만든다.

요약은 아래처럼 다시 생성한다. 사람·시야의 검증된 일치와 원본 상태 일치는 별도 필드로 저장한다.

```bash
.venv/bin/python -B evaluation/summarize_benchmark.py \
  --input-root results/status_comparison_20261006_1535/full_grammar \
  --input-root results/status_comparison_20261006_1535/status_grammar \
  --input-root results/status_comparison_20261006_1535/status_prompt \
  --output-dir results/status_comparison_20261006_1535/summary
```

### 여러 실험의 결과 요약

`evaluation/summarize_benchmark.py`는 Python 표준 라이브러리만 사용하며,
원본 `predictions.json`을 변경하지 않고 `summary.json`과 `summary.csv`를 만든다.
전체 Latency 평균·중앙값·P95·최소·최대, 실행 성공·실패, 생성 상한 도달,
빈 응답을 집계한다. 정확도나 환각률은 계산하지 않는다.

젯슨에서 다음과 같이 실행한다. 해당 실험이 완료되어 결과 폴더가 있을 때 사용한다.

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python evaluation/summarize_benchmark.py \
  --input-root results/representative_12_20261002 \
  --input-root results/representative_12_20261002_gguf \
  --input-root results/representative_12_20261006_25w \
  --input-root results/representative_12_20261006_25w_compact \
  --input-root results/representative_12_20261006_25w_compact_512 \
  --input-root results/representative_12_20261006_25w_compact_256 \
  --output-dir results/summary_20261006_25w
```

`--input-root`는 여러 번 지정할 수 있다. 입력 폴더에 `environment.json`의
`power_mode`가 있으면 요약에 기록하고, 없으면 임의로 추정하지 않고 null로 남긴다.
기존 10월 2일 결과의 15W 조건은 이 문서와 당시 실행 기록에서 확인한다.
P95는 nearest-rank 방식이며 12장에서는 최대값이므로 장시간 운영의 P95를
대신하지 않는다. 생성 상한 도달과 답변이 실제로 잘렸는지도 구분해야 한다.

### 이미지별 원본 결과

```text
results/
├── qwen/
│   ├── predictions.json
│   └── benchmark.csv
└── smolvlm/
    ├── predictions.json
    └── benchmark.csv
```

이미지별 공통 필드:

```text
image                     입력 이미지 경로
model                     모델 별칭
model_id                  실제 Hugging Face 모델 ID
prompt                    추론에 사용한 Prompt
response                  모델 원본 응답
success                   추론 성공 여부
error_type                내부 평가용 오류 유형
error                     오류 내용
load_latency_ms           모델 로딩 시간
latency_ms                이미지 로딩부터 응답 반환까지의 전체 시간
inference_latency_ms      model.generate 실행 시간
generated_tokens          생성된 Token 수
peak_cuda_memory_gib      추론 중 PyTorch 최대 CUDA 메모리
```

이 결과 형식은 Phase 1 내부 평가용이며 최종 AI Event Schema가 아니다.

## 나머지 후보의 상태 출력 비교 실행 방법

2026-10-06 추가 비교는 Qwen3.5-0.8B, Cosmos-Reason2-2B,
SmolVLM-500M, Qwen2-VL-2B를 대상으로 기존 `status` 프로필을 유지한다.
앞서 제안한 설명 없는 네 상태 프로필로 바꾼 실험은 아니다.
동일한 대표 이미지 12장·영어 Prompt·출력 상한 128토큰·긴 변 512px를 사용하고,
각 조건에서 모델을 한 번 로드한 뒤 첫 이미지를 준비 추론한다.
준비 추론의 원본 응답은 `warmup_result`에 보존하며 본 평가 개수·지연에서는 제외한다.

GGUF 후보는 다음 명령에서 모델 별칭을 `qwen35_08b` 또는 `cosmos2_2b`로 바꾼다.
문법 강제 없는 비교는 `--semantic-grammar`를 빼고 별도 출력 경로를 지정한다.
기존 결과 경로를 재사용하면 덮어쓰므로 아래 예시 경로도 실행마다 변경한다.

```bash
cd /home/hana/Desktop/vlm
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python evaluation/run_gguf_benchmark.py \
  --model cosmos2_2b --dataset data/ --image-manifest data/representative_images.json \
  --semantic --semantic-profile status --forward-view --semantic-grammar \
  --image-max-edge 512 --max-new-tokens 128 --warmup \
  --output-root results/status_remaining_retest_grammar
```

PyTorch 후보는 `smolvlm500m` 또는 `qwen`을 지정한다.
`--image-max-edge`와 `--warmup`은 비교 조건을 맞추기 위해 기존 Batch 실행 파일에
추가한 선택 옵션이며 기본값은 원본 크기·준비 실행 없음으로 유지한다.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python evaluation/run_benchmark.py \
  --model smolvlm500m --dataset data/ --image-manifest data/representative_images.json \
  --semantic --semantic-profile status --forward-view \
  --image-max-edge 512 --max-new-tokens 128 --warmup \
  --output-root results/status_remaining_retest_prompt
```

PyTorch는 greedy 생성만 사용하며 JSON 문법 강제를 적용하지 않는다.
따라서 GGUF의 문법 강제 없는 결과를 함께 비교하고, 서로 다른 런타임·가중치 정밀도·
내부 이미지 전처리·시각 토큰 수의 영향을 모델 자체의 차이로 단정하지 않는다.
`--forward-view`는 기존 개발용 가정일 뿐 실제 주행 카메라나 경로 영역 검증이 아니다.

전체 추론 성공, 스키마 검증 성공, 원본 필드 판단 일치를 분리한다.
HTTP/런타임 오류는 인식 오답으로 표현하지 않으며, 실패한 응답은 복구하거나 잘라내지 않는다.
이 시험에서는 RAG·YOLO·IPC 영상·ACS 통신·주행 제어·모델 양자화를 추가하지 않는다.

### 2026-10-06 나머지 후보 실측 결과

기본 추가 시험은 16:46:46~17:01:11(KST)에 수행했다.
GGUF 두 후보의 문법 강제 켜기/끄기와 PyTorch 두 후보의 문법 없는 조건,
총 6개 조건에서 72건을 요청했다. Qwen3.5의 기본 문법 강제 12건은
샘플러 초기화 단계에서 실패했으며, 나머지 60건은 응답을 받았다.
Qwen3.5의 별도 호환성 진단 2개 조건도 각 12건씩 수행해 본 평가 요청 기록은
총 96건이다. 준비 요청 8건은 이 개수와 지연 집계에서 제외한다.
응답 반환 72건과 추론 전 실패 24건을 구분하며, 실패 조건의 지연은 0이 아닌
`null`이다. 젯슨 패키지·전력·가중치·Prompt·스키마 변경은 하지 않았다.

아래 문법 없는 표는 이번 네 후보와 같은 설정의 앞선 두 후보 결과를 함께 보여준다.
별도 시간대의 배치이며 모델별 런타임·내부 이미지 전처리가 달라 순수 모델 성능의
완전한 통제 실험은 아니다. 공통 외부 입력은 512px·영어 상태 Prompt·128토큰이다.

| 모델 | 런타임 | 평균 / 중앙값 | 추론 응답 | 전체 스키마 통과 |
| --- | --- | ---: | ---: | ---: |
| LFM2.5-VL-450M (앞선 배치) | llama.cpp | 4.506 / 4.529초 | 12/12 | 0/12 |
| SmolVLM-500M | PyTorch | 8.574 / 6.935초 | 12/12 | 0/12 |
| Qwen3.5-0.8B | llama.cpp | 9.043 / 8.693초 | 12/12 | 0/12 |
| Qwen3-VL-2B (앞선 배치) | llama.cpp | 10.924 / 11.120초 | 12/12 | 7/12 |
| Cosmos-Reason2-2B | llama.cpp | 13.229 / 12.217초 | 12/12 | 0/12 |
| Qwen2-VL-2B | PyTorch | 14.940 / 14.894초 | 12/12 | 0/12 |

문법 강제 조건은 따로 비교한다. 사람 상태 참고는 확정 8장이고 불확실 4장은
이진 일치에서 제외한다. 원본 필드 일치는 전체 검증 실패 응답도 포함하므로
실서비스 정확도나 정상 AI Event 성공률이 아니다.

| 모델 | 평균 / 중앙값 | 전체 스키마 통과 | 원본 사람 상태 일치 | 원본 시야 상태 일치 |
| --- | ---: | ---: | ---: | ---: |
| LFM2.5-VL-450M (앞선 배치) | 4.747 / 4.685초 | 9/12 | 5/8 | 8/12 |
| Qwen3-VL-2B (앞선 배치) | 10.666 / 10.818초 | 9/12 | 8/8 | 11/12 |
| Cosmos-Reason2-2B | 12.714 / 12.875초 | 3/12 | 8/8 | 5/12 |
| Qwen3.5-0.8B | 미측정 | 평가 불가 | 평가 불가 | 평가 불가 |

Qwen3.5의 마지막 행은 현재 GGUF/런타임 조합에서 모델 로딩 뒤 HTTP 400
`Failed to initialize samplers`가 발생한 경우다. 이를 인식 오답으로 산정하지 않는다.
PyTorch 두 후보에는 현재 JSON 문법 강제 구현이 없다.

추가 관찰은 다음과 같다.

- Cosmos 문법 강제는 확정 8장의 사람 상태 원본을 맞췄지만, 불확실 4장에는
  모두 `not_observed`를 출력했다. 시야 상태는 5/12 일치이며 10번 외의 모든
  이미지를 `limited`로 출력했다. 근거 문장 길이 초과가 9건이며 04·05·09번만
  전체 검증을 통과했다. 그 3장의 시야 상태도 개발용 참고 기준과 불일치한다.
- Cosmos는 06·07번에 `amr`을 포함했지만 여러 다른 장면에도 장비 종류를
  폭넓게 나열했다. 포함 여부만으로 세부 객체 식별이 정확하다고 판단하지 않는다.
  11/12에서 `blocked_suspected`를 출력했으나 대부분의 경로 정답은 미주석이라
  경로 정확도로 집계하지 않는다. 정지 이미지에서 이동을 추측한 근거도 있다.
- SmolVLM은 Prompt 문장을 반복하거나 일반 텍스트로 답했다. JSON 형식 오류
  11건과 출력 상한 종료 1건이다. Qwen2는 장문 장면 설명을 반환해 JSON 형식
  오류 9건과 출력 상한 종료 3건이다. 두 후보의 전체 검증 0/12는 시각 인식
  정확도가 0%라는 의미가 아니라 현재 출력 계약을 충족하지 못했다는 뜻이다.
- 두 PyTorch 후보의 Processor만 사후 로드하여 실제 렌더링된 입력에 동일한
  Prompt가 포함되는지 확인했다. `rendered_prompts.json`에 입력 템플릿을 보존했다.
- Qwen3.5는 문법 없이 `people`에 배열·불리언을 넣고 `clear`의 따옴표를 생략하는
  등 형식 오류가 있었다. 파싱·스키마 오류 12건이며 응답을 임의로 고치지 않았다.

Qwen3.5 호환성 진단은 원본 실패를 덮어쓰지 않고 별도 조건에 보존했다.
`--skip-chat-parsing`으로 HTTP 오류는 피했지만 현재 런타임의 순수 content
분기(`common/chat.cpp`)는 `response_format`의 문법 제약을 넘기지 않았다.
이 조건은 평균 9.041초·전체 검증 0/12이며 정상 문법 강제 결과로 취급하지 않는다.
동일 스키마를 서버의 `json_schema` 필드로 직접 전달하는 경로도 시험했으나,
12건 모두 동일한 샘플러 초기화 오류로 추론 전에 실패했다. 근본 원인은 미확정이다.
사용하지 않을 진단 옵션과 분기는 정식 `run_gguf_benchmark.py`에서 제거하여
이전 파일 해시와 동일하게 복원했다. 진단 당시 코드는 결과 폴더의
`source_parser_retry.tar`·`source_direct_schema.tar`에 보존했다.
이 폴더의 `finalize.py`는 진단 재현 기록이며 진단 모드 실행에는 해당 코드 스냅샷이
필요하다. 현재 정식 CLI에는 `--skip-chat-parsing`을 추가하지 않는다.

최종 결과는 `results/status_remaining_20261006_1645/`에 저장한다.
`status_grammar`·`status_prompt`는 기본 비교, `status_grammar_content_parser`·
`status_grammar_direct_schema`는 Qwen3.5 별도 진단이다.
`combined_summary/summary.json`·`summary.csv`는 앞선 두 후보와 합친 비교표다.
JSON/CSV 96건의 응답·지연·구조화 결과와 이미지 순서·Prompt·설정 일치를 대조했다.
PC 전송 시 파일별 SHA256도 확인한다. 이미지 원본 해시는 개발용 주석과 동일하다.
최종 코드·문서는 `source_final.tar`와 해시 파일로 남긴다.

CUDA0 Orin 장치, PyTorch CUDA 할당량, 실행 중 GGUF 서버의 CUDA·cuBLAS·
ggml-cuda 라이브러리 적재를 확인했다. 기본 배치 853개 GPU 표본에서
사용률 최대 99%·전체 RAM 최대 12,041MB·센서 온도 최대 64.156°C였다.
PyTorch allocator의 최대 할당량은 Qwen2 4.499GiB·SmolVLM 2.861GiB이며
전체 RAM이나 GGUF 메모리와 직접 비교하지 않는다. 실제 소비전력·장기 안정성은 미측정이다.
회귀 테스트는 젯슨에서 23개 통과했고 PC에서는 PyTorch가 없는 2개가 명시적으로
제외되어 21개 통과했다. 1초 목표는 달성하지 못했다.

다음 판단은 모델 확정이 아니라 최소 상태 출력·불확실 처리 개선과 별도 이미지
검증이 필요한 상태라는 것이다. Cosmos의 특화 reasoning Prompt·영상 추론,
Qwen3.5의 다른 런타임, SmolVLM2·Penguin-VL·Gemma 3n은 이 비교에 포함하지 않았다.
