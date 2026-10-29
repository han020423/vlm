# 2026년 10월 7일 공통 조건과 주석 검토 기록

이 문서는 최소 상태 출력·실행 조건 통일·호환성 수정·개발용 정답 검토 기록을 보존한다.
당시 환경과 주석의 승인 범위는 본문을 따른다. 최종 현장 정확도나 안전성 검증으로 확대 해석하지 않는다.
현재 실행법은 [프로젝트 README](../README.md)를 따른다.
실험일: 2026-10-07. 문서 정리일: 2026-10-13.

## 최소 4상태 출력 비교 (`minimal`, 2026-10-07)

기존 `full`·`status` 모드는 유지한다. `minimal`은 모델이 사람·운반장비 존재,
시야, 이동경로의 네 문자열만 생성하는 개발용 비교 모드다. 장비 종류 배열과
근거 문장을 생략하여 지연·형식 준수·개별 상태 판단을 비교한다.
최종 시멘틱/AI Event 인터페이스를 축소하거나 확정한 것은 아니다.

허용 값은 다음과 같다.

| 필드 | 허용 값 |
| --- | --- |
| people | present / not_observed / unknown |
| equipment | present / not_observed / unknown |
| visibility | clear / limited / unknown |
| path | clear / blocked_suspected / unavailable / unknown |

`not_observed`는 판독 가능한 영역에서 관찰되지 않았다는 뜻이지 절대 부재가 아니다.
`--forward-view`가 없으면 `path`는 `unknown`만 허용한다. 전방 시야 옵션을 켜도
실제 이동 가능 여부·안전·제어 명령으로 사용하지 않는다.
이 모드의 이벤트는 `evidence: null`, `evidence_source: state_only_no_text_evidence`로
기록하여 모델이 생성하지 않은 근거를 만들어 넣지 않는다. 잘린 응답·형식 오류·추론
실패는 `analysis_status: failed`, `ai_events: null`로 보존한다.

### 설치와 단일 이미지 실행

새 패키지는 필요하지 않다. 기존 Jetson 가상환경, 캐시된 모델 및 CUDA llama.cpp
설치를 사용한다. 비교 중 JetPack·PyTorch·전력 설정·가중치는 바꾸지 않는다.

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python evaluation/test_semantic.py
.venv/bin/python evaluation/run_gguf_benchmark.py \
  --model lfm25_450m --image data/images/1.jpeg \
  --semantic --semantic-profile minimal --forward-view --semantic-grammar \
  --max-new-tokens 128 --image-max-edge 512 \
  --output-root results/minimal_single_manual
```

이미지 경로는 실제 파일로 바꾼다. PyTorch 후보는 기존 단일 이미지 실행 파일에서
같은 프로필을 선택할 수 있다. 이 실행 파일의 전처리는 기존 원본 크기 방식이다.

```bash
.venv/bin/python scripts/run_vlm.py --model smolvlm500m \
  --image data/images/1.jpeg --semantic --semantic-profile minimal --forward-view \
  --max-new-tokens 128 --output results/minimal_single_manual/smolvlm500m.json
```

### Batch Benchmark

아래 예시는 새 결과 경로로 실행한다. 비교할 때 GGUF의 문법 강제 조건과 문법을
끄는 조건은 분리한다. PyTorch 후보는 현재 문법 강제가 없으므로 문법 없는 GGUF
결과와 같이 보고한다. 문법은 내용 정확도를 보장하지 않는다.

```bash
.venv/bin/python evaluation/run_gguf_benchmark.py \
  --model qwen3vl2b --dataset data/ --image-manifest data/representative_images.json \
  --semantic --semantic-profile minimal --forward-view --semantic-grammar \
  --max-new-tokens 128 --image-max-edge 512 --warmup \
  --output-root results/minimal_manual/grammar
.venv/bin/python evaluation/run_benchmark.py \
  --model smolvlm500m --dataset data/ --image-manifest data/representative_images.json \
  --semantic --semantic-profile minimal --forward-view \
  --max-new-tokens 128 --image-max-edge 512 --warmup \
  --output-root results/minimal_manual/prompt
.venv/bin/python evaluation/evaluate_results.py \
  --predictions results/minimal_manual/grammar/qwen3vl2b/predictions.json \
  --output-dir results/minimal_manual/grammar/qwen3vl2b/review
.venv/bin/python evaluation/summarize_benchmark.py \
  --input-root results/minimal_manual/grammar --input-root results/minimal_manual/prompt \
  --output-dir results/minimal_manual/summary
```

モデル은 조건별로 한 번 로드한다. 준비 추론은 `warmup_result`로 따로 저장하며
본 평가 개수·지연 평균에 넣지 않는다. 각 조건의 원본 `predictions.json`·
`benchmark.csv`, 개발용 `review/review.json`·CSV, 통합 `summary/summary.json`·CSV를
보존한다. 전체 출력 검증과 원본 개별 필드 일치는 구분하여 해석한다.

장비 종류·객체 위치·관계는 이 모드에서 요청하지 않으므로 누락 오류로 채점하지 않는다.
운반장비 존재 진단은 기존 비포괄 주석에서 확인된 양성만 비교한다. 주석에 장비가
없다고 해서 음성 정답으로 자동 생성하지 않는다. 이동경로의 미주석 항목도 채점하지 않는다.

추가 미사용 이미지 12장은 `data/minimal_additional_20261007/`에 별도로 보존한다.
`manifest.json`은 출처와 원본 해시, `annotations.json`은 원본 육안 검토로 작성한
사용자 미검수 잠정 주석이다. 기존 데이터와 촬영 환경을 공유하므로 독립 현장 시험셋이
아니다. 추론 전에 이미지·주석을 고정하며 내용과 선정 메모는 모델 입력에 넣지 않는다.

### 2026-10-07 기존 12장 실측

기본 비교는 11:02:15~11:19:38(KST), 10개 조건·본 평가 120건으로 수행했다.
문법 강제 Qwen3.5의 12건은 추론 전 실패이며, 응답을 받은 108건과 구분한다.
조건별 준비 요청 10건은 본 평가 개수와 지연에서 제외한다. 기존 12장·영어 공통
Prompt·512px·128토큰·25W 조건을 사용했고 원본·이전 시험 결과는 변경하지 않았다.

| 모델 | 문법 없는 평균 / 중앙값 | 전체 출력 검증 |
| --- | ---: | ---: |
| LFM2.5-VL-450M | 3.009 / 3.084초 | 0/12 |
| Qwen3.5-0.8B | 5.815 / 5.832초 | 9/12 |
| Qwen3-VL-2B | 7.412 / 7.476초 | 12/12 |
| SmolVLM-500M | 9.328 / 7.496초 | 0/12 |
| Cosmos-Reason2-2B | 10.772 / 9.925초 | 1/12 |
| Qwen2-VL-2B | 14.608 / 15.208초 | 0/12 |

| 모델 | 문법 강제 평균 / 중앙값 | 전체 출력 검증 | 사람 상태 일치 | 시야 상태 일치 | 확인된 장비 존재 일치 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LFM2.5-VL-450M | 2.701 / 2.674초 | 12/12 | 8/8 | 10/12 | 2/6 |
| Qwen3-VL-2B | 7.378 / 7.437초 | 12/12 | 8/8 | 10/12 | 4/6 |
| Cosmos-Reason2-2B | 7.741 / 7.823초 | 12/12 | 8/8 | 4/12 | 1/6 |
| Qwen3.5-0.8B | 미측정(추론 전 실패) | 평가 불가 | 평가 불가 | 평가 불가 | 평가 불가 |

사람 정답이 불확실한 4장은 8장의 이진 일치 분모에서 제외했다. 세 모델 모두 이
4장에서는 `unknown`을 유지하지 못했다. 장비 존재는 확인된 양성 6장만 비교하며,
나머지 6장은 비포괄 주석 때문에 음성 정답으로 계산하지 않는다. 전체 정확도가 아니다.

- LFM: 기존 `status` 문법 강제 4.747초에서 최소 출력 2.701초로 줄었고, 사람
  양성 3장을 모두 출현으로 판단했다. 그러나 04·05·06·07번 운반장비를 놓쳤다.
  06·07번 시야 제한도 놓쳤으며, 조건부 03번 경로에는 `clear`로 답했다.
- Qwen3-VL: 기존 10.666초에서 7.378초로 줄었다. 06·07번 장비 누락,
  03·04번 시야 제한 오탐이 남았다. 문법 유무 두 조건의 상태 출력은 동일했다.
- Cosmos: 기존 12.714초에서 7.741초로 줄었다. 그러나 12장 모두 시야 제한으로
  답했고, 확인된 장비 존재 6장 중 1장만 `present`로 출력했다.
- Qwen3.5 문법 없음: 허용되지 않은 값으로 전체 검증 실패 3건. 원본 사람 상태
  일치 6/8, 시야 4/12이며 전체 검증까지 통과한 일치는 각각 5/8·3/12다.
- SmolVLM: JSON 오류 9건·생성 상한 종료 3건. Qwen2: JSON 오류 10건·
  생성 상한 종료 2건. `0/12`는 시각 인식 정확도 0%가 아니라 출력 계약 실패다.

이전 `status`와는 장비 종류·근거의 생략 및 Prompt 표현이 함께 바뀌었다. 지연이나
판단 변화의 원인을 출력 길이 하나로만 확정하지 않는다. 최소 출력에서도 1초 목표는
미달성이며, RAG 포함 지연·장기 안정성·현장 영상·안전 성능은 아직 측정하지 않았다.

기본 결과는 `results/minimal_comparison_20261007_1100/minimal_grammar/`·
`minimal_prompt/`, 통합 실측 비교표는 같은 폴더의 `summary/`에 저장한다.
추가 12장과 호환성 진단은 기본 비교에 섞지 않고 별도 조건으로 보존한다.

### 추가 12장 확인 및 Qwen3.5 호환성 진단

추가 이미지는 기존 시험 이미지와 파일 해시가 다른 12장이다. 아래 일치 수는
사용자가 아직 검수하지 않은 잠정 주석 기준이며 최종 정확도나 독립 현장 성능이 아니다.
두 후보 모두 같은 `minimal` Prompt·512px·128토큰·25W·문법 강제를 사용했다.

| 모델 | 평균 / 중앙값 | 파싱·검증 | 사람 상태 일치 | 시야 상태 일치 | 확인된 장비 존재 일치 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LFM2.5-VL-450M | 2.763 / 2.802초 | 12/12 | 4/5 | 7/12 | 2/9 |
| Qwen3-VL-2B | 7.354 / 7.318초 | 12/12 | 5/5 | 7/12 | 4/9 |

- LFM은 `extra_05_addverb.jpg` 오른쪽에 일부 보이는 사람을 놓쳤다.
  확인된 운반장비 9장 중 7장을 놓쳤다.
- Qwen3-VL은 확정 가능한 사람 상태 5장은 일치했으나, 장비 9장 중 5장을 놓쳤다.
  두 모델 모두 사람이 있는지 불확실한 7장에서 `unknown` 대신 확정 값을 출력했다.
- 두 모델 모두 시야 제한 8장 중 4장을 놓쳤고, 정상 시야 4장 중 1장을 제한으로
  판단했다. 추가 이미지의 이동경로는 주석하지 않았으므로 경로 성능은 채점하지 않는다.

추가 결과는 `results/minimal_comparison_20261007_1100/additional/summary/`,
각 이미지 원본 응답은 `additional/minimal_grammar/`에 보존한다.
`results/minimal_comparison_20261007_1100/additional_contact.jpg`와
`data/minimal_additional_20261007/annotations.json`을 함께 보고 주석을 검수할 수 있다.

Qwen3.5 기본 `response_format` 방식은 생성 프리필을 문법 sampler에 적용하는
단계에서 실패했다. 서버 로그의 생성 프리필에는 빈 `<think>` 태그가 포함되어 있다.
동일한 네 상태 제약을 서버의 사용자 GBNF 방식으로 전달한 별도 진단에서는 다음과
같이 추론에 성공했다. 기본 실패 조건을 이 결과로 덮어쓰지 않았다.

| 별도 진단 | 평균 / 중앙값 | 파싱·검증 | 사람 상태 일치 | 시야 상태 일치 | 확인된 장비 존재 일치 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B, explicit_user_gbnf | 5.314 / 5.296초 | 12/12 | 7/8 | 4/12 | 4/6 |

원본 응답에는 빈 `<think>…</think>` 접두부가 남았으며, 기존 파서는 이 빈 접두부를
제거한 뒤 JSON을 검증한다. 따라서 12/12는 원문 전체가 순수 JSON이었다는 뜻이 아니다.
내용은 12장 모두 `visibility: limited`, `path: unavailable`로 치우쳤고,
05번에서 사람을 오탐했다. 형식 호환성 해결과 인식 정확도 개선은 별개의 문제다.

진단 기록은 `results/minimal_comparison_20261007_1100/minimal_user_grammar/qwen35_08b/`,
집계는 `diagnostic_summary/`다. `qwen35_diagnostic.py`는 이 시험 전용 재현 기록이며
이 진단 단계에서는 정식 CLI의 문법 전달 방식을 변경하지 않았다. 아래 후속 작업에서
정식 실행에 반영했다. `request_records.json`·
`user_grammar.gbnf`에 실제 제약과 요청 방식도 남겼다. 진단 재실행은 기존 결과
덮어쓰기를 거부하므로 새 기록 경로를 먼저 지정해야 한다.

전체 시험은 본 평가 156건(기본 120·추가 24·진단 12), 조건별 준비 요청 13건이다.
본 평가 중 응답 수신 144건, 추론 전 실패 12건이며, 응답 수신과 시멘틱 검증 성공은
구분한다. 지연은 이미지 읽기·전처리·모델 응답·시멘틱 후처리를 포함하고,
모델 로딩·준비 요청·RAG·영상 수신은 제외한다.

최종 검증은 `verification.json`·`tests_final.log`·`source_final_sha256.json`·
`sha256.json`에 기록한다. 다음 단계는 LFM의 속도 우선 가능성과 Qwen3-VL의 인식
우선 가능성을 비교하면서, 장비 누락·시야 판정·불확실 처리부터 개선하는 것이다.
이 결과만으로 배포 모델을 확정하거나 AMR 안전 제어에 직접 연결하지 않는다.

### Qwen3.5 추론 전 문법 오류 수정 (2026-10-07 후속 작업)

앞선 표와 진단 설명은 수정 전 기록이다. 후속 작업에서는 확인된 사용자 GBNF 방식을
정식 `evaluation/run_gguf_benchmark.py`에 반영한다. 패키지·가중치·서버 빌드를
교체하지 않으며, 오류 시 문법을 끄거나 재시도로 실패를 숨기지 않는다.

`--semantic-grammar --grammar-transport auto`가 기본 문법 선택이다. Qwen3.5에서는
`minimal`·`status`·`full` 모두 `user_gbnf`, 다른 GGUF 후보에서는 기존
`response_format`을 사용한다. `auto`는 생략해도 된다. 사용자 GBNF는 기존 스키마의
필수 키·열거값·문자열 길이·배열 개수 제한을 사용하고, 원본 응답의 빈 `<think>`
접두부 처리 및 교차 필드 검증은 기존 파서에 남긴다. 시각 판단의 정확도를 보장하지 않는다.

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python evaluation/test_semantic.py
# 단일 이미지: 실제 시험에 사용한 03번 이미지
.venv/bin/python evaluation/run_gguf_benchmark.py \
  --model qwen35_08b --image data/images/03_aihub_person_box_frame_025470.jpg \
  --semantic --semantic-profile minimal --semantic-grammar --forward-view \
  --image-max-edge 512 --max-new-tokens 128 \
  --output-root results/qwen35_fixed_single_manual
# 기존 12장 Batch: 비교 이력을 덮어쓰지 않는 새 결과 경로 사용
.venv/bin/python evaluation/run_gguf_benchmark.py \
  --model qwen35_08b --dataset data/ --image-manifest data/representative_images.json \
  --semantic --semantic-profile minimal --semantic-grammar --forward-view \
  --image-max-edge 512 --max-new-tokens 128 --warmup \
  --output-root results/qwen35_fixed_batch_manual
```

다른 GGUF 후보에도 동일한 방식으로 비교하려면 `--grammar-transport user-gbnf`를
명시한다. 이전 오류 재현은 `--grammar-transport response-format`으로 선택한다.
두 명시 옵션은 `--semantic-grammar`와 함께 사용한다. 실제 선택된
`grammar_transport`·요청 옵션·문법 SHA256은 `predictions.json`에 기록하고,
사용한 문법은 `user_grammar.gbnf`로 저장한다. 요약 JSON/CSV에도 전달 방식을 남긴다.

수정 후 실측은 `results/qwen35_grammar_fix_20261007/`에 별도로 저장한다.
기존 12건의 추론 전 실패와 별도 진단 결과는 수정하거나 삭제하지 않는다.

수정된 정식 CLI로 11:40:18~11:42:46(KST)에 다음 항목을 확인했다. 환경은
기존 Orin NX 16GB·25W·CUDA 런타임과 동일하며 새 패키지나 가중치는 설치하지 않았다.

| 확인 항목 | 추론 성공 | 시멘틱 파싱·검증 |
| --- | ---: | ---: |
| Qwen3.5 minimal, 기존 12장 Batch | 12/12 | 12/12 |
| Qwen3.5 minimal, 전방 시야 미지정 단일 이미지 | 1/1 | 1/1 (`path: unknown`) |
| Qwen3.5 status, 단일 이미지 | 1/1 | 0/1 (근거 12단어 제한 초과) |
| Qwen3.5 full, 단일 이미지 | 1/1 | 1/1 |
| LFM minimal, 기존 response_format 단일 회귀 확인 | 1/1 | 1/1 |

Qwen3.5 minimal Batch 평균은 **5.328초**, 중앙값 **5.347초**,
최소~최대 **4.976~5.612초**다. 로딩·준비 요청은 제외했다. 사람 상태 일치 7/8,
시야 상태 일치 4/12, 확인된 운반장비 양성 일치 4/6으로 별도 진단과 같은 판단이었다.
12장 모두 시야 제한·경로 확인 불가로 답하는 편향은 그대로다. 추론 전 문법 오류는
해결됐지만 내용 정확도 개선이나 1초 목표 달성을 뜻하지 않는다.

본 평가 요청 16건은 모두 응답을 받았다. `status` 1건의 근거 단어 수 위반은
검증 실패 및 `ai_events: null`로 보존한다. 근거를 잘라 성공으로 만들거나 검증 규칙을
완화하지 않았다. 준비 요청 1건은 별도 저장했다. 젯슨 회귀 테스트 **31개 통과**,
JSON/CSV·문법 SHA256·입력 원본 해시 대조, 이전 시험 자료 132개 해시 및 시험 후
서버 종료를 확인했다. Windows의 회귀 테스트는 PyTorch 없는 5개를 제외해 26개가 통과했다.
Batch 원본은 `minimal_batch/qwen35_08b/`, 집계는 `summary/`,
전체 검증 기록은 `verification.json`에 있다.

## 6개 후보 공통 실행 조건 비교 (2026-10-07 후속 작업)

이전 PyTorch/GGUF 혼합 표와 문법 유무 혼합 표는 과거 실행 구성의 기록이다.
새 비교는 기존 `evaluation/run_gguf_benchmark.py`에 Qwen2·SmolVLM의 GGUF 경로를
추가하고 `evaluation/run_comparison.py`에서 공통 옵션을 명시해 실행한다.
기존 PyTorch CLI·가중치·결과 파일은 보존한다.

공통 조건은 Orin NX 16GB·25W, 같은 llama.cpp CUDA 커밋/서버 바이너리,
F16 본체·F16 projector, 기존 12장·같은 영어 minimal Prompt·전방 시야 가정,
cuBLAS 연산 설정 `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32`,
외부 입력 긴 변 512px, 사용자 GBNF 문법 강제, 생성 상한 128토큰,
temperature 0·seed 1·Prompt 캐시 끄기·context 4096·CPU threads 4·병렬 슬롯 1,
Flash Attention 끄기·GPU layers all, 이미지 토큰 옵션 최소 256/최대 768이다.
모델별 한 번 로드하고 준비 추론 한 번을 본 평가에서 제외한다.

초기 `auto` cuBLAS 조건에서 SmolVLM은 준비 추론 중 `CUBLAS_STATUS_NOT_SUPPORTED`
오류로 종료됐다. 원본 실패는 `benchmark/`에 보존한다. 공통 비교에서는 특정 모델만
CPU로 돌리지 않고 6개 모두 같은 GPU cuBLAS F32 연산 설정을 사용한다.
F16은 가중치 저장 형식이고 F32는 해당 cuBLAS 연산 경로의 설정이며, 전체 모델이
모든 연산에서 FP32만 사용한다는 뜻은 아니다. JetPack·CUDA·서버 소스는 교체하지 않는다.

모델 고유 채팅 템플릿·토크나이저·이미지 인코더와 내부 이미지 분할/토큰 수는
같게 만들지 않는다. 공통 토큰 옵션이 실제 내부 이미지 토큰 수까지 동일하게
보장하는 것은 아니다. Qwen3.5의 non-thinking 템플릿 설정도 유지한다.
이미지·장면 설명·정답 주석을 Prompt에 추가하지 않는다.

Qwen2·SmolVLM은 llama.cpp 유지보수자 배포의 고정 리비전 F16 변환본이다.
출처는 [Qwen2 GGUF](https://huggingface.co/ggml-org/Qwen2-VL-2B-Instruct-GGUF),
[SmolVLM-500M GGUF](https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF)다.
정식 원본과 수치 일치까지 검증한 것은 아니다. Qwen3.5 BF16 원본은 변경하지 않고
`--weight-format f16`에서 별도 F16 변환본과 출처·전후 해시·변환 로그를 보존한다.
이는 4/8비트 양자화나 학습이 아니라 부동소수점 형식 변환이다.

### 준비와 실행

새 Python 패키지는 필요하지 않다. 같은 런타임 checkout에서 변환 도구만 추가로
빌드한다. 공개 가중치 다운로드는 평가·모델 로딩 시간에서 제외한다.

```bash
cd /home/hana/Desktop/vlm
.venv-runtime/bin/cmake --build models/runtime/llama.cpp/build --target llama-quantize -j4
.venv/bin/python evaluation/run_gguf_benchmark.py --model qwen --download-only --weight-format f16
.venv/bin/python evaluation/run_gguf_benchmark.py --model smolvlm500m --download-only --weight-format f16
.venv/bin/python evaluation/run_gguf_benchmark.py --model qwen35_08b --download-only --weight-format f16
.venv/bin/python evaluation/test_semantic.py
.venv/bin/python evaluation/run_comparison.py --output-root results/unified_manual_01
```

`run_comparison.py`는 기존 결과 폴더를 덮어쓰지 않는다. 새 `--output-root`를
지정한다. 단일 이미지도 동일한 옵션으로 확인할 수 있다.

```bash
.venv/bin/python evaluation/run_gguf_benchmark.py \
  --model smolvlm500m --image data/images/03_aihub_person_box_frame_025470.jpg \
  --semantic --semantic-profile minimal --forward-view --semantic-grammar \
  --grammar-transport user-gbnf --weight-format f16 --image-max-edge 512 \
  --cublas-compute-type f32 \
  --max-new-tokens 128 --context-size 4096 --threads 4 \
  --image-min-tokens 256 --image-max-tokens 768 \
  --output-root results/unified_single_manual_01
```

새 비교 실측은 `results/unified_gguf_20261007/benchmark_f32/`에 저장한다.
`models/<모델>/predictions.json`·`benchmark.csv`는 원본 결과,
`review/`는 기존 개발용 주석 비교, `summary/`는 통합 JSON/CSV다.
`environment.json`은 실제 비교 조건과 명령을 보존하며, 완전히 대조된 경우에만
`conditions_verified: true`로 기록한다. 실제 서버·문법 SHA256, 입력 원본과
전송 이미지 바이트 해시, Prompt·시드·생성 상한을 대조한다. 파싱·검증 성공은
인식 정확도가 아니며, 시야·장비·사람의 불확실/미주석 항목은 기존 기준으로 구분한다.

### 동일 조건 재측정 결과

본 평가 12장 × 6개 모델 = **72건**이며 준비 추론 6건은 아래 집계에서 제외했다.
72건 모두 응답·시멘틱 검증에 성공했고 빈 응답·생성 상한 종료는 없었다.
표의 Latency는 이미지 읽기·크기 조정·Base64 변환부터 로컬 HTTP 응답 수신까지의
`vlm_latency_ms`에 JSON 파싱·시멘틱/이벤트 후처리 검증 시간을 더한
`pipeline_latency_ms`다. 모델 로딩·다운로드는 제외하고 후처리 시간도 별도 필드에 저장한다.

| 모델 | 평균(초) | 중앙값(초) | 출력 검증 | 사람 상태 일치 | 시야 상태 일치 | 장비 존재 일치(양성만) |
|---|---:|---:|---:|---:|---:|---:|
| LFM2.5-VL-450M | 2.766100 | 2.746988 | 12/12 | 8/8 | 9/12 | 3/6 |
| SmolVLM-500M | 5.912576 | 6.133451 | 12/12 | 3/8 | 4/12 | 6/6 |
| Qwen3.5-0.8B | 5.628822 | 5.640199 | 12/12 | 7/8 | 4/12 | 4/6 |
| Qwen2-VL-2B | 8.508361 | 8.370805 | 12/12 | 1/8 | 0/12 | 0/6 |
| Qwen3-VL-2B | 8.034004 | 8.142354 | 12/12 | 8/8 | 10/12 | 4/6 |
| Cosmos-Reason2-2B | 8.351764 | 8.415050 | 12/12 | 8/8 | 4/12 | 2/6 |

이 수치는 개발용 `draft-0.3` 주석과 비교한 일치 건수이며 최종 정확도가 아니다.
사람은 판정 가능한 8장만 비교하고 불확실한 4장은 제외했다. 제외한 4장에서
Qwen2만 모두 `unknown`을 출력했고 다른 후보는 모두 확정 상태를 출력했다.
Qwen2의 사람 1/8은 나머지 7장의 `unknown`을 오탐으로 바꾸지 않고 미판정으로
보존한 결과다. 시야 0/12도 12장 모두 `unknown`이므로 12건의 오탐이라는 뜻은 아니다.
장비는 존재가 확인된 양성 6장만 비교하며 나머지 6장은 미평가다.
장비 부재 오탐률·전체 장비 정확도·이동경로 정확도는 이 자료로 계산하지 않는다.

- LFM은 가장 빠르지만 포크리프트와 원거리/저조도 AMR이 포함된 04·06·07번에서
  장비를 `not_observed`로 출력했다. 단독 안전 판단 모델로 확정하지 않는다.
- Qwen3-VL은 사람·시야 비교가 가장 고르게 나왔지만 장비 06·07번을 놓쳤고
  시야 04·06번을 `limited`로 과도하게 판단했다. 현재 설정에서는 평균 약 8초다.
- SmolVLM은 모든 이미지에서 같은 네 상태(`present`, `present`, `limited`,
  `blocked_suspected`)를 출력했다. 장비 6/6도 모든 장면을 양성으로 답한 결과이므로
  다른 후보보다 장비 판정이 우수하다는 근거가 아니다.
- Qwen3.5는 시야를 모두 `limited`, 이동경로를 모두 `unavailable`로 출력했고,
  Cosmos는 모두 `limited`·`blocked_suspected`로 출력했다.
- Qwen3.5 원본 응답에는 non-thinking 설정에서도 빈 `<think>` 블록이 남았다.
  원문은 그대로 보존하고 기존 공통 파서가 빈 블록만 처리해 JSON 상태를 검증한다.
- Qwen 계열 서버는 grounding 작업에 최소 1024 이미지 토큰을 권고하는 경고를
  남겼다. 이번 256/768 옵션은 속도 비교용 공통 조건이지 각 모델의 최적 품질
  설정은 아니다. 좌표/grounding 품질이나 고해상도 세부 객체 인식을 보장하지 않는다.

현재 조건에서 **1초 주기는 달성하지 못했다.** 속도 후보는 LFM, 비교 기준 후보는
Qwen3-VL로 볼 수 있지만 양자화·해상도·출력 최적화 및 더 많은 검증 이미지가 필요하다.
이번 결과와 이전 `auto` cuBLAS 결과의 차이를 모델 자체 성능 개선/하락으로 해석하지 않는다.

재실행은 위 `run_comparison.py` 한 명령으로 수행한다. 실제 F16/F32 텐서 구성,
6개 후보의 CUDA 라이브러리 적재·배치 GPU 사용 표본, JSON/CSV 대조, 회귀 테스트,
이전 결과 보존 검증은 `results/unified_gguf_20261007/verification.json`에 기록한다.
GPU 표본은 모델별 최대 메모리·실제 소비전력·현장 장기 안정성 측정이 아니다.

## 실제 입력 검토 후 주석 교정·재채점 (2026-10-07)

기존 6개 모델에 전달한 긴 변 512px 이미지와 동일한 바이트를 재현해 검토했다.
사용자가 확인한 내용만 `data/representative_annotations.json`의 `draft-0.5`에 반영했다.

- 09번: 컨테이너·적재물은 운반장비로 세지 않는다. 운반장비 `not_observed`를 명시했다.
- 11번: 사람·운반장비 `not_observed`, 시야 `limited`로 확정했다. 판독 가능한 영역의
  미관찰이며 암부·가림 뒤에 절대 없다는 뜻은 아니다. 시야 저하와 존재 판단 불가를 구분한다.
- 12번: 사용자 현장에는 인위적 블러 처리가 없으므로 `stress`로 분리했다. 원본 이미지와
  추론 기록을 삭제하지 않았으며 자연스러운 흔들림·저조도까지 없다고 가정한 것은 아니다.
- 03·08·10번 장비 미관찰도 사용자 확인 후 명시 정답으로 반영했다. 06·07번의
  사람 `unknown`·시야 `limited`는 유지했다. 기존 비포괄 객체 주석의 미기재만으로
  음성을 자동 생성하지 않으며 사용자 확인 출처를 남긴다.

위의 12장 `draft-0.3` 결과 표는 당시 기록으로 보존한다. 이번 재채점은 **동일한 기존
응답**을 대표 11장과 스트레스 1장으로 나눈 것으로 모델 개선이나 새 추론 시험이 아니다.
대표 집계는 사람 9건·장비 11건·시야 11건의 **상태 판정 31건**을 비교한다. 사람의 불확실
정답은 제외하며 모델의 `unknown`은 오류·정답과 별도로 기록한다.
이 합계를 이미지 전체 정확도·현장 안전 성능으로 해석하지 않는다.

저장된 응답만 다시 비교하는 예시는 다음과 같다. 출력 폴더는 새 이름을 사용한다.

```bash
.venv/bin/python evaluation/evaluate_results.py \
  --predictions results/unified_gguf_20261007/benchmark_f32/models/qwen3vl2b/predictions.json \
  --annotations data/representative_annotations.json \
  --evaluation-scope representative \
  --output-dir results/manual_review_01/qwen3vl2b
```

`--evaluation-scope stress`는 12번만 비교한다. 옵션 생략 또는 `all`은 기존처럼 12장을
모두 비교한다. 이동경로를 버리지 않았으며 `--include-conditional`로 03번의
**전방 주행 영상이라고 가정한 이동경로 차단 의심**만 따로 비교할 수 있다. 나머지
미주석 이동경로는 채점하지 않는다. 조건부 결과를 실제 주행 가능성이나 제어 명령으로
바꾸지 않으며 대표 상태 31건 합계에도 넣지 않는다.

최신 6개 모델 재채점 기록은 `results/label_review_20261007/rescore_confirmed/`에 저장한다.
앞선 `draft-0.4`의 28건 비교는 `rescore/`에 당시 기록으로 보존한다.
`summary.json`·`summary.csv`에는 그룹별 상태 판정과 기존 지연시간의 그룹별 평균,
모델별 `representative`·`stress`·`conditional_path` 폴더에는 상세 JSON/CSV가 들어간다.
`verification.json`과 `tests.log`에서 회귀 테스트, 기존 결과 144개·원본 이미지·검토 입력
보존 여부를 확인할 수 있다. 변경 전 소스는 같은 상위 폴더의 TAR로 보관했다.
정답은 평가기에만 전달하며 모델 Prompt·이벤트 생성에는 사용하지 않는다.

주석 확정 후 저장된 6개 모델 응답을 다시 비교하는 기록용 명령은 다음과 같다.
이 명령은 모델을 실행하거나 새 성능 수치를 측정하지 않는다.

```bash
.venv/bin/python results/label_review_20261007/rescore.py run \
  --output-dir results/label_review_20261007/rescore_confirmed
```

이미 결과가 있으면 덮어쓰지 않고 중단한다. 재채점 시 새 하위 폴더 이름을 지정한다.
