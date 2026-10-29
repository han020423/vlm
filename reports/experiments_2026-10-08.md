# 2026년 10월 8일 프롬프트와 양자화 비교 기록

이 문서는 재설치 전 llama.cpp의 출력 축약·Flash Attention·GGUF 양자화·판정 정의·시야 생략 실험을 보존한다.
이날의 Q4_K_M은 INT4 AWQ가 아니며, TensorRT-LLM 전제조건 점검은 실제 TensorRT 추론 결과가 아니다.
본문의 보류·기본값·다음 단계는 당시 결정이다. 이후 Edge-LLM AWQ 실험은 [10월 12일 기록](experiments_2026-10-12.md)에 있다.
현재 실행법은 [프로젝트 README](../README.md)를 따른다.
실험일: 2026-10-08. 문서 정리일: 2026-10-13.

## Qwen3-VL 출력·Prompt 속도 실험 (2026-10-08)

기존 최소 JSON의 네 상태를 유지하면서 **출력 인코딩만** 바꾸는 조건과 **지시문도
축약하는** 조건을 따로 측정한다. 모델은 조건당 한 번 로드하고 12장을 5회 반복한다.
대표 11장과 인위적 블러 12번은 별도로 집계한다. 새로운 모델·패키지 설치는 필요 없으며
기존 Jetson의 `.venv`와 CUDA llama.cpp를 사용한다. JetPack·전력·클럭은 바꾸지 않는다.

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python evaluation/run_speed_experiment.py \
  --output-dir results/speed_manual_01 --repeats 5
```

출력 폴더가 이미 있으면 중단한다. `--conditions json_auto codes_auto codes_short_auto`로
조건을 지정한다. 모두 Qwen3-VL-2B F16·cuBLAS auto·긴 변 512px·같은 이미지 바이트·
사용자 GBNF·temperature 0·seed 1·생성 상한 128·Flash Attention off를 사용한다.
상한을 줄여 답을 자르는 실험이 아니며 실제 생성 토큰 수를 비교한다. 워밍업·모델 로딩·
파일 저장은 지연에 포함하지 않고 이미지 읽기·전송·추론·상태 검증·AI Event 변환은 포함한다.
RAG·IPC 영상 수신·ACS 전송 시간은 아직 포함하지 않는다.

단일 이미지의 코드 출력 테스트는 다음과 같다. `--short-prompt`를 추가하면 별도 축약 조건이다.

```bash
.venv/bin/python evaluation/run_gguf_benchmark.py \
  --model qwen3vl2b --image data/images/03_aihub_person_box_frame_025470.jpg \
  --semantic --semantic-profile minimal --forward-view --semantic-grammar \
  --minimal-encoding codes --grammar-transport user-gbnf \
  --weight-format f16 --cublas-compute-type auto --image-max-edge 512 \
  --warmup --output-root results/compact_single_01
```

コード 순서는 사람·운반장비·시야·이동경로다. 사람/장비는 `P=present, N=not_observed,
U=unknown`, 시야는 `C=clear, L=limited, U=unknown`, 이동경로는 `C=clear,
B=blocked_suspected, X=unavailable, U=unknown`이다. 예를 들어 `PNCB`는 사람 관찰,
장비 미관찰, 시야 양호, 이동경로 차단 의심으로 해독한다. **설명용 예시이지 실측 응답이 아니다.**
외부 출력은 기존 `structured_result` JSON과 AI Event 구조를 유지하고, 모델의 네 글자
원본은 `response`에 보존한다. 추가 문장·잘못된 코드·잘린 응답은 실패이며 보수하지 않는다.
문법 강제는 형식을 제한할 뿐 이미지 판단의 정확도를 보장하지 않는다.

- `src/semantic.py`: 코드 해독·검증, 기존 상태/이벤트 변환 재사용.
- `evaluation/run_gguf_benchmark.py`: 인코딩 옵션·단일 서버 반복·입력/생성/후처리 실측 저장.
- `evaluation/evaluate_results.py`: 원본 코드 응답도 선언된 인코딩으로만 평가.
- `evaluation/run_speed_experiment.py`: 세 조건 실행, 반복별 기존 평가기 호출, 지연/상태 일치 집계.
- `evaluation/test_semantic.py`: 코드 108조합·잘못된 출력·반복/워밍업 회귀 테스트.

결과에는 조건별 원본 `models/qwen3vl2b/predictions.json`·기존 CSV, `evaluation/requests.csv`
(원본·해독 상태·세부 지연), 반복별 평가 JSON/CSV, 최상위 `summary.json/csv`·
`verification.json`·환경/tegrastats 기록이 포함된다. 동일 11장 반복의 판정 합계를 독립 이미지
정확도로 해석하지 않는다. 이동경로는 제외하지 않고 유지하며 03번 조건부 판정만 별도 평가한다.
정답은 추론 Prompt에 전달하지 않는다. 이미지 인코더 단독 시간은 분리 측정하지 않았으며
서버 입력 평가 외의 잔여 시간을 시각 인코더 시간이라고 주장하지 않는다.

네 글자 코드의 인식 저하를 분리 확인하기 위한 추가 대조 조건은 `values_auto`다.
기존 상태 단어와 판정 정의를 그대로 유지하고 JSON 키·괄호만 생략한다. 예를 들면
`present not_observed clear unknown`을 기존 네 상태 JSON으로 해독한다. 이 문장은
설명용 예시이며 정답 유도 예시를 추론 Prompt에 넣지 않는다. 원본도 그대로 저장한다.
기본 세 조건은 변경하지 않았다. 단일 이미지 CLI에서는 `--minimal-encoding values`,
Batch에서는 아래처럼 추가 조건만 별도 새 폴더에 실행할 수 있다.

```bash
.venv/bin/python evaluation/run_speed_experiment.py \
  --conditions values_auto --output-dir results/speed_values_manual_01 --repeats 5
```

처음 세 조건과 추가 단어 조건은 소스 버전을 각각 TAR·해시로 기록한다. 추가 조건에서도
모델·이미지 바이트·전력·런타임·가중치·상태 정의는 바꾸지 않는다.

마지막 형식 보존 대조 조건 `json_minified_auto`는 **기존 JSON Prompt·키·상태 값**을
유지하고 GBNF의 키/값 바깥 공백·줄바꿈만 제거한다. 예측 상태를 바꾸는 후처리나
생성 후 문자열 압축이 아니다. 단일 이미지에서는 `--minified-json`을 사용한다.
`codes`/`values`와 동시에 지정할 수 없다.

```bash
.venv/bin/python evaluation/run_speed_experiment.py \
  --conditions json_minified_auto --output-dir results/speed_minified_manual_01 --repeats 5
```

실측 결과는 아래와 같다. 조건당 12장×5회=60회, 전체 300회이며 모델은 조건당 한 번
로드했다. 대표 지연은 11장×5회=55개 표본으로 집계하고 12번 스트레스 5회는 분리했다.
표의 상태 점수는 사람 9·장비 11·시야 11의 **31건/회**다. 다섯 반복의 상태 점수는
각 조건 안에서 동일했다. 155번 판정을 독립 이미지 155개의 정확도로 해석하지 않는다.

| 조건 | 대표 평균 지연 | 대표 p95 | 일치/오류/미판정(31건) | 평균 생성 토큰 |
| --- | ---: | ---: | ---: | ---: |
| 기존 최소 JSON + auto | 7.193초 | 7.785초 | 27 / 4 / 0 | 34.82 |
| 네 글자 코드, 기존 판정 정의 + auto | 3.790초 | 4.047초 | 19 / 4 / 8 | 4.00 |
| 네 글자 코드, 지시문도 축약 + auto | 3.631초 | 3.907초 | 16 / 15 / 0 | 4.00 |
| 키 없이 기존 상태 단어 네 개 + auto | 4.094초 | 4.414초 | 20 / 8 / 3 | 8.09 |
| 기존 JSON·Prompt 유지, 출력 공백 제거 + auto | 6.099초 | 6.740초 | 27 / 4 / 0 | 24.45 |

공백 제거 JSON은 이번 auto 기준보다 평균 지연 **약 15.2% 감소**, 평균 생성 토큰은
약 29.8% 감소했다. 이전 F32 조건의 약 7.98초와 직접 비교해 공백 제거 효과라고
해석하지 않는다. 이번 기준은 같은 모델의 auto 재측정 7.193초다.
세 인코딩 축약 조건은 속도는 빨라졌지만 인식·미판정이 악화되어 적용 후보에서 제외한다.
공백 제거 JSON도 **일치 건수만 같을 뿐 판정이 모두 같지는 않다**. 기본값은 바꾸지 않았다.

- 기존 JSON 오류: 06·07번 장비 미관찰, 03·04번 시야 저하 오탐.
- 공백 제거 JSON 오류: 06·07번 장비 미관찰, 03번 시야 저하 오탐, **07번 시야 저하 누락**.
- 04번은 시야 `limited → clear`로 개선됐지만 07번은 같은 변화가 누락 오류가 됐다.
  04·07번 이동경로도 `blocked_suspected → clear`, 06번은 `clear → unknown`으로 바뀌었다.
  이 이동경로 항목은 정답 미확정이어서 좋고 나쁨을 확정하지 않는다.
- 03번 조건부 이동경로 차단 의심은 두 JSON 조건 모두 5회 일치했다. 나머지 미주석 경로에
  대해 정확도를 주장하지 않으며 이 조건부 점수도 위 31건에 넣지 않는다.
- 06·07번 사람 정답은 `unknown`으로 합계에서 제외했다. 모델의 확정 음성 출력을
  정답으로 인정한 것이 아니며 unknown 정답 대응은 상세 보고서에 별도 기록한다.

공백 제거 JSON의 대표 평균 단계는 서버 입력 평가 **2.030초**, 답 생성 **2.876초**,
미분리 잔여 **1.191초**, 상태 검증·AI Event 변환 **0.00077초**다. 잔여에는 이미지 읽기·
축소/인코딩(실측 평균 0.170초), 서버 시각 처리·통신 등이 섞여 있다. 시각 인코더 단독
시간은 미측정이다. Python 이벤트 변환만 개선해 1초에 도달할 수 있다는 근거는 없다.
현재 실험에서는 **1초 목표를 달성하지 못했다**. Q4 양자화·Flash Attention·TensorRT
전환은 이번에 수행하지 않았으며 별도 실측이 필요하다. JetPack은 변경하지 않았다.

실제 01번 공백 제거 JSON 원본 응답은 다음과 같다.

```json
{"people":"present","equipment":"present","visibility":"clear","path":"clear"}
```

기존 변환기는 이 응답에서 `person_presence`, `person_equipment_coexistence` AI Event를
만든다. 근거 문장은 요청하지 않았으므로 `evidence: null`과
`evidence_source: state_only_no_text_evidence`를 기록하고 객체 종류·좌표·이동 의도를
추가하지 않는다. 실패·미판정은 정상 이벤트가 없는 장면으로 바꾸지 않는다.

공백 제거 JSON 단일 이미지 테스트 명령은 다음과 같다.

```bash
.venv/bin/python evaluation/run_gguf_benchmark.py \
  --model qwen3vl2b --image data/images/03_aihub_person_box_frame_025470.jpg \
  --semantic --semantic-profile minimal --forward-view --semantic-grammar \
  --grammar-transport user-gbnf --minified-json --max-new-tokens 128 \
  --weight-format f16 --cublas-compute-type auto --image-max-edge 512 \
  --warmup --output-root results/minified_single_01
```

이번 결과 저장 위치는 `results/speed_20261008/`이다. 기본 세 조건은 `benchmark/`,
상태 단어는 `values_benchmark/`, 공백 제거 JSON은 `minified_benchmark/`에 각각
`summary.json/csv`·조건별 원본/상세 평가·검증 기록을 저장했다. 테스트는
`tests_remote.log`(48개), `tests_values_remote.log`(50개),
`tests_minified_remote.log`(51개)에 기록했으며 **Jetson 최종 51개 모두 통과**했다.
PC는 PyTorch가 없어 관련 13개를 건너뛰므로 전체 GPU 검증이라고 표현하지 않는다.
300개 본 평가 입력의 원본·전송 해시를 기존 입력과 대조했고, 이전 추론 144개·이전
재채점 40개·최신 재채점 40개 파일을 변경하지 않았음을 각 `verification.json`에서 확인했다.
선택 전력 모드는 기존 25W를 유지했다. `nvpmodel`의 일부 EMC 읽기 권한 경고와
tegrastats 기록은 환경 파일에 보존했으며 실제 소비전력·최대 GPU 메모리를 측정했다고
주장하지 않는다. 이전 소스와 실험 단계별 소스는 TAR로 보관했다.

## 논문 방향에 맞춘 실행·양자화 구성 (2026-10-08)

기존 폴더와 최소 시멘틱/AI Event 변환을 유지하면서, 다음 비교용 프리셋을 추가했다.
**논문 전체 재현이 아니라 현재 JetPack에서 가능한 실행 조건 정렬**이다. 이전 출력
실험의 기본값은 보존하고 새 `paper-aligned` 프리셋만 공백 없는 JSON을 기준으로 한다.

| 항목 | 논문 | 이번 구성 |
| --- | --- | --- |
| 하드웨어/전력 모드 | Orin NX 16GB, 25W | 같은 모델·선택 모드, 소비전력 일치 주장 아님 |
| 모델/입력 | Qwen3-VL-2B, 단일 프레임 | Qwen3-VL-2B-Instruct 공식 고정 GGUF, 단일 이미지 |
| 추론 | CoT 없는 제한 출력 | reasoning-format none, 설명 없이 네 상태 JSON |
| 양자화 | INT4 AWQ | Q4_K_M 비교. AWQ와 동일하지 않음; Q8_0 중간 비교 추가 |
| 런타임 | TensorRT-LLM C++ | 기존 llama.cpp CUDA C++ 서버, Python은 입출력/평가 담당 |
| 출력 | 정상/이상 단일 분류 토큰 | 사람·장비·시야·이동경로를 유지한 공백 없는 JSON |
| Prompt 최적화 | 8B 모델의 오프라인 자동 최적화 | 기존 판정 정의를 유지. 자동 최적화는 미구현 |

근거: [논문](https://www.mdpi.com/2079-9292/15/15/3305),
[공식 Qwen GGUF](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF).
현재 Jetson은 Python 3.8·CUDA 11.4·TensorRT 시스템 패키지 8.5.2이며 TensorRT-LLM은
가상환경에 없다. NVIDIA의 별도 제품 TensorRT Edge-LLM 공식 지원표는 Orin 대상으로
JetPack 7.2·CUDA 13.2를 명시한다. **Edge-LLM은 논문의 TensorRT-LLM과 다른 제품이며,
논문이 JetPack 7.2를 요구한다는 의미가 아니다.** 현재 환경에 논문용 엔진을 안전하게
설치할 호환 조합은 확인하지 못했다. JetPack·CUDA·기존 Python 패키지는 바꾸지 않는다.
[공식 지원표](https://nvidia.github.io/TensorRT-Edge-LLM/user_guide/getting_started/support-matrix.html)

설치는 추가 Python 패키지 없이 기존 `.venv`를 사용한다. 공식 고정 리비전
`52d6c8ffea26cc873ac5ad116f8631268d7eb503`에서 Q8/Q4 **본체**를 추가 다운로드한다.
시각 인코더/mmproj는 모든 조건에서 동일한 F16 파일을 유지한다. 기존 F16 원본은
삭제·변환하지 않는다. Q4_K_M은 GGUF 혼합 정밀도 양자화이며 INT4 AWQ로 표기하지 않는다.
추가 비교 후 선정한 **Q8_0 + FA on** 단일 이미지 실행 예시는 다음과 같다.
아래에서 설명하는 별도 FA 활성화 빌드는 이번 Jetson에서 이미 완료했다.

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python evaluation/run_gguf_benchmark.py \
  --model qwen3vl2b --image data/images/03_aihub_person_box_frame_025470.jpg \
  --semantic --semantic-profile minimal --forward-view --semantic-grammar \
  --grammar-transport user-gbnf --minified-json --max-new-tokens 128 \
  --weight-format q8_0 --flash-attention on --cublas-compute-type auto \
  --server models/runtime/llama.cpp/build-flash-20261008/bin/llama-server \
  --image-max-edge 512 --warmup --output-root results/paper_single_01
```

Flash Attention의 `on` 지원 실패는 오류로 남기며 자동으로 `off`로 재실행하지 않는다.
서버가 CPU 대체 실행 경고를 내면 해당 조건을 `FlashAttentionUnsupportedError`로 기록하고
추가 반복 추론을 생략한다. 준비 실행의 원본 응답은 남기지만 GPU 평가 점수에는 넣지 않는다.
생략한 입력은 `inference_not_run: true`이며 실제 추론 횟수로 세지 않는다.
`predictions.json`의 `attention_runtime_evidence`와 `server.log`를 확인해야 한다.
CLI 옵션 존재만으로 실제 활성화·속도 개선을 주장하지 않는다.

Batch는 아래 명령으로 가중치 준비 후 **각 조건 한 번 로드, 12장 3회 반복**한다.
다운로드·워밍업·모델 로딩은 추론 지연에 넣지 않는다. 기존 5회 출력 실험과 반복 수가
다르므로 표본 수를 명시하고 이번 F16 기준과 비교한다.

```bash
.venv/bin/python evaluation/run_speed_experiment.py \
  --preset paper-aligned --prepare-weights --repeats 3 \
  --output-dir results/paper_manual_01
```

현재 프리셋 조건은 F16/off, F16/auto, Q8_0/off, Q8_0/auto, Q4_K_M/off다.
처음의 F16/on·Q4_K_M/on은 시각 Attention의 CPU 대체 실행이 확인되어 기본 비교에서
제외했다. 필요하면 `json_minified_f16_flash`, `json_minified_q4_flash`를 명시해 미지원
검출을 재확인할 수 있다. `auto`는 지원하는 Attention만 사용하며 실제 본체/시각 인코더
활성 여부를 서버 로그로 구분한다. **auto와 본체·시각 인코더 모두 on은 같은 조건이 아니다.**
모두 동일한 공백 없는
JSON·Prompt·GBNF·이미지 긴 변 512px·생성 상한 128·temperature 0·seed 1을 사용한다.
원본 응답·추론/파싱 성공 여부·전체/세부 지연·반복별 상태 점수를 JSON/CSV로 저장한다.
장비 06/07, 시야 03/07/11, 조건부 이동경로 03을 포함한 기존 채점 기준을 유지한다.
대표 11장과 12번 스트레스는 분리하며 unknown 정답과 미주석 경로를 정확도 합계에 넣지 않는다.
`verification.json`에는 같은 런타임·F16 시각 인코더·Prompt/문법·입력 해시를 확인하고,
본체 가중치는 의도적으로 다르다고 기록한다. `paper_pipeline_reproduced`는 false다.
지연 단축 수치와 1초 달성 여부는 실제 실행 결과로만 보고한다.
미지원 조건이 포함되면 전체 명령은 종료 코드 1을 반환하지만 다른 조건의 실행·저장은
계속한다. 지원 조건만 재평가하려면 `--conditions json_minified_auto json_minified_q8
json_minified_q4`를 명시한다. 기존 환경의 Flash Attention 첫 시도에서 CPU 대체 실행이
확인되어 `benchmark/` 기록은 중단된 진단용이며 GPU 성능 비교로 사용하지 않는다.
경고 검출을 보완한 새 측정은 별도 폴더에 저장해 이전 원본을 보존한다.

### 기존 FA-OFF 빌드에서의 실측 대조

`results/paper_alignment_20261008/benchmark_guarded/`의 각 정상 조건은 12장×3회이며,
대표 지연은 11장×3회=33회다. 상태 점수는 31건/회이며 세 반복 모두 동일했다.

| 조건 | 대표 평균 | 대표 p95 | 일치/오류/미판정 |
| --- | ---: | ---: | ---: |
| F16 + FA off | 6.019초 | 6.756초 | 27 / 4 / 0 |
| Q8_0 + FA off | 4.934초 | 5.540초 | 27 / 4 / 0 |
| Q4_K_M + FA off | 4.649초 | 5.030초 | 14 / 5 / 12 |
| F16 / Q4 + FA on | GPU 비교 불가 | GPU 비교 불가 | 준비 추론 후 미지원 검출 |

이때 런타임의 `GGML_CUDA_FA=OFF`가 근본 원인이었다. 하드웨어 자체가 FA를
지원하지 않는다고 결론 내리지 않는다. `auto`도 본체/시각 FA를 모두 끄는 로그가
확인되어 `benchmark_auto/` 시도를 중단했고 완성된 성능 표본으로 사용하지 않는다.
Q4_K_M의 인식 저하는 이번 구성의 결과이며 논문 AWQ도 같은 결과라는 뜻이 아니다.

### 기존 실행 파일을 보존한 FA 활성화 빌드

별도 빌드 폴더에 동일한 소스 커밋으로 FA 커널을 활성화한다. Flash Attention
Python 패키지 설치가 아니라 **llama.cpp CUDA 커널 빌드 옵션**이다. CUDA Graph,
VMM, 전력 모드는 기존 설정을 유지한다. 기존 `build/`는 덮어쓰지 않는다.

```bash
cd /home/hana/Desktop/vlm
.venv-runtime/bin/cmake -S models/runtime/llama.cpp \
  -B models/runtime/llama.cpp/build-flash-20261008 -G Ninja \
  -DCMAKE_MAKE_PROGRAM=/home/hana/Desktop/vlm/.venv-runtime/bin/ninja \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_GRAPHS=OFF \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=OFF -DGGML_CUDA_FA_QUANTS=f16-f16 \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_CCACHE=OFF -DCMAKE_BUILD_TYPE=Release
.venv-runtime/bin/cmake --build models/runtime/llama.cpp/build-flash-20261008 \
  --target llama-server -j4
```

F16 KV 캐시는 유지한다. 실행 파일·CUDA 공유 라이브러리 해시와 CMake 설정을
추론 결과에 기록한다. 새 실행 파일은 단일 이미지 CLI와 Batch 모두 `--server`로
명시한다. FA on의 CPU 대체 실행이나 미지원 경고는 정상 GPU 결과로 인정하지 않는다.
빌드·활성화 성공과 속도는 로그 및 실제 추론으로 검증한 결과만 보고한다.

이번 별도 빌드는 CUDA 11.4에서 성공했고, F16 단일 이미지 준비/추론에서 본체
`flash_attn = enabled`와 시각 인코더 `flash attention is enabled`, CUDA0 실행을
확인했다. CPU 대체 경고는 없다. `flash_pilot/`은 활성화 확인용으로 성능 비교에 섞지 않는다.
공정한 새 런타임 비교는 아래처럼 여섯 조건을 같은 반복 수로 실행한다.

```bash
.venv/bin/python evaluation/run_speed_experiment.py \
  --conditions json_minified_auto json_minified_f16_flash \
    json_minified_q8 json_minified_q8_flash json_minified_q4 json_minified_q4_flash \
  --server models/runtime/llama.cpp/build-flash-20261008/bin/llama-server \
  --repeats 1 --output-dir results/paper_flash_matrix_manual_01
```

여기서 `json_minified_auto`의 auto는 기존 이름의 cuBLAS auto이며 **FA는 off**다.
`_flash` 조건은 FA on이다. 모두 같은 새 런타임·F16 시각 인코더·이미지/Prompt/문법을
사용한다. 초기 비교는 조건당 12장 1회이며, 적용 후보를 추가 반복으로 검증한다.
1회 비교 표와 후보 반복 표를 합치거나 서로 다른 표본 수를 숨기지 않는다.

### FA 활성화 런타임의 여섯 조건 실측

`results/paper_alignment_20261008/flash_matrix/`에서 조건당 12장×1회, 총 72회
본 평가를 완료했다. 아래 지연은 대표 11장 기준이며 12번 인공 블러 스트레스는 분리했다.
본체 F16/Q8_0/Q4_K_M과 FA off/on만 변경했다. 나머지 실행 파일·공유 라이브러리·
시각 인코더·Prompt·GBNF·원본/전송 이미지 해시가 같음을 검증했다.

| 조건 | 대표 평균 | 대표 p95 | 일치/오류/미판정(31건) |
| --- | ---: | ---: | ---: |
| F16 + FA off | 5.653초 | 6.221초 | 27 / 4 / 0 |
| F16 + FA on | 4.417초 | 4.880초 | 27 / 4 / 0 |
| Q8_0 + FA off | 4.577초 | 5.044초 | 27 / 4 / 0 |
| Q8_0 + FA on | 3.350초 | 3.675초 | 28 / 3 / 0 |
| Q4_K_M + FA off | 4.263초 | 4.497초 | 14 / 5 / 12 |
| Q4_K_M + FA on | 2.995초 | 3.066초 | 13 / 5 / 13 |

모든 조건에서 12/12 추론·시멘틱 검증을 통과했지만 **형식 성공과 내용 정답은 다르다**.
FA on 조건은 본체·시각 인코더 활성화와 CUDA 실행을 서버 로그로 확인했으며 CPU
대체 경고가 없다. Q4는 빠르지만 사람·운반장비 미판정이 많아 현재 적용 후보에서 제외한다.
이는 이번 GGUF 구성의 관찰이며 INT4 AWQ의 성능을 평가한 결과가 아니다.

### 적용 후보의 3회 반복 확인 및 권장 실행 구성

`results/paper_alignment_20261008/confirmation/`에서 같은 새 런타임으로 F16/off와
Q8_0/on 각각 12장×3회=36회를 재측정했다. 조건별 대표 지연은 11장×3회=33개 표본이며,
상태 점수는 아래처럼 **31건/회**다. 세 반복의 점수와 이미지별 원본 응답은 각각 동일했다.
앞의 여섯 조건 1회 표와 이번 3회 표는 별도 실험이므로 섞어 집계하지 않는다.

| 조건 | 대표 평균 | 대표 p95 | 일치/오류/미판정(31건/회) | 본 평가·시멘틱 성공 |
| --- | ---: | ---: | ---: | ---: |
| F16 + FA off 기준 | 6.018초 | 6.739초 | 27 / 4 / 0 | 36 / 36 |
| Q8_0 + FA on 후보 | 3.375초 | 3.703초 | 28 / 3 / 0 | 36 / 36 |

이번 반복 비교의 평균 지연 감소는 **43.9%**다. 동일 11장을 반복한 개발용 결과이며,
독립 검증 이미지 33장의 정확도나 현장 최악 지연 보장이 아니다. 조건은 순차 실행했고
전력 모드는 25W를 유지했다. 강제 고정 클록·JetPack 변경·CUDA 업그레이드는 하지 않았다.
사람 정답이 unknown인 06/07과 미주석 이동경로는 31건 합계에서 제외했다.

Q8_0/on에 남은 세 오류는 **03번 시야 저하 오탐, 06·07번 운반장비 누락**이다.
F16/off에서 누락했던 07번 시야 저하는 Q8_0/on에서 limited로 출력했다. 이는 이번
표본의 개선이며 FA나 양자화가 일반적으로 정확도를 높인다는 뜻은 아니다.
03번 조건부 이동경로 차단 의심은 두 조건 모두 3/3 일치했다. 실제 주행 가능 여부나
ACS 제어 명령의 정답으로 해석하지 않는다. Q8_0/on의 03번 실제 응답은 다음과 같다.

```json
{"people":"present","equipment":"not_observed","visibility":"limited","path":"blocked_suspected"}
```

이 응답은 기존 변환기를 통해 시멘틱 데이터와 AI Event가 된다. 근거 문장은 생성하지
않으므로 evidence는 null이며, 객체 종류·좌표·이동 의도는 추가하지 않는다.
GBNF는 형식을 제한할 뿐 정답이나 특정 상태를 강제하지 않는다. 입력은 원본 이미지에서
RGB 변환·긴 변 512px 축소·PNG/base64 인코딩한 이미지와 동일한 영어 판정 Prompt다.
시각 토큰 범위 256–768, 생성 상한 128, temperature 0, seed 1, F16 KV 캐시를 유지했다.

권장 Batch 실행은 아래와 같다. **Q8 모델 서버를 한 번 로드하고 전체 이미지를 반복**한다.
이미 다운로드한 가중치를 사용하므로 추가 설치는 필요 없다. 출력 폴더는 매 실행 새
이름을 지정해야 하며 기존 결과는 덮어쓰지 않는다. 비교 기준까지 재측정하려면
`--conditions json_minified_auto json_minified_q8_flash`를 사용한다.

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python evaluation/run_speed_experiment.py \
  --conditions json_minified_q8_flash \
  --server models/runtime/llama.cpp/build-flash-20261008/bin/llama-server \
  --repeats 3 --output-dir results/paper_q8_flash_manual_01
```

기존 CLI/기본 출력 실험의 실행 파일과 기본값은 보존했다. 새 후보는 위처럼 실행 파일과
조건을 명시해 사용한다. 기존 `paper-aligned` 프리셋의 auto 진단 조건과 권장 FA on 조건을
혼동하지 않는다. 이전 FA-OFF 빌드에 on만 지정하는 것은 이번 권장 구성이 아니다.

측정 지연에는 이미지 확인·전처리·서버 요청/VLM 추론·JSON 검증·AI Event 변환을 포함한다.
가중치 다운로드·모델 로딩·워밍업·결과 파일 저장·RAG·IPC 영상 수신·ACS 통신은 제외한다.
Q8_0/on 대표 평균은 서버 입력 평가 1.416초, 생성 1.676초, 미분리 잔여 0.283초,
검증·이벤트 변환 0.00073초다. 잔여에는 이미지 전처리(평균 0.170초)와 서버 시각 처리·
통신 등이 포함되므로 시각 인코더 단독 시간으로 부르지 않는다. **1초 목표는 미달성**이다.
논문과 같은 INT4 AWQ + TensorRT-LLM, 정상/이상 단일 토큰 출력, 8B 오프라인 Prompt
최적화는 아직 적용하지 않았다. 기존 네 상태/AI Event 요구를 유지한 실행 최적화다.

이번 수정 파일의 역할은 다음과 같다. 폴더나 공통 추상화·요구사항 외 기능은 추가하지 않았다.

- `evaluation/run_gguf_benchmark.py`: 공식 고정 Q8/Q4 가중치 선택, FA 실행 옵션,
  CPU 대체 실행 차단, 실제 런타임/가중치/FA 로그·원본 응답 기록.
- `evaluation/run_speed_experiment.py`: 동일 입력·Prompt·문법으로 조건별 한 번 로드,
  반복 평가·단계별 지연·JSON/CSV·비교 무결성 검증.
- `evaluation/test_semantic.py`: 양자화 선택·FA 전달·CPU 대체 실행 차단과 기존
  시멘틱/이벤트 회귀 테스트. Jetson 최종 58개 모두 통과했다.
- `README.md`: 설치/별도 빌드·단일 이미지·Batch 명령·실측 결과와 제한사항.

PC 테스트도 58개 실행했으나 PyTorch 부재로 17개를 건너뛰었다. GPU 검증은 Jetson 결과를
기준으로 한다. `flash_matrix/`와 `confirmation/`의 `verification.json`에서 입력 해시,
같은 런타임/공유 라이브러리·시각 인코더·Prompt/문법, 측정 중 소스 보존을 확인했다.
기존 추론 144개와 이전/최신 재채점 각 40개도 변경하지 않았다. 원격 결과는 PC의 동일
`results/paper_alignment_20261008/` 위치로 수집하고 각 파일의 SHA256을 확인했다.
최초 `benchmark/`와 중단된 `benchmark_auto/`는 진단 자료이며 완성된 GPU 성능표에
섞지 않는다. `benchmark_guarded/`의 생략 행도 실제 추론으로 세지 않는다.

## INT4 AWQ + TensorRT-LLM 실행 전제조건 점검 (2026-10-08)

요청한 조합을 실행하기 전에 실제 Jetson과 공식 설치 경로를 점검했다. 결과는
**설치 사전 검증 단계에서 중단**이다. AWQ 양자화·엔진 생성·이미지 추론은 수행하지
않았고 Latency/정확도는 미측정이다. 이번 점검을 성공한 모델 테스트로 집계하지 않는다.

| 항목 | 실제 Jetson | 공식 TensorRT-LLM Jetson 브랜치 안내 |
| --- | --- | --- |
| JetPack | 5.1.3-b29 / L4T 35.5.0 | JetPack 6.1 |
| CUDA | Toolkit 11.4, 드라이버 API 11040 | CUDA 12.6 안내 |
| TensorRT | 8.5.2-1+cuda11.4 | 10.3 계열 안내 |
| Python/PyTorch | Python 3.8 / NVIDIA Torch 2.1 | cp310 NVIDIA Torch 2.5 wheel 지정 |
| Qwen3-VL | 현재 llama.cpp에서 실행 가능 | 해당 브랜치 MODEL_MAP에 Qwen3-VL 등록 없음 |

공식 `v0.12.0-jetson` 브랜치는 조회 당시 커밋
`9d38cb7d1e77473ba27d5ee3b099e2e8eeacffe4`로 고정해 README·의존성·모델 등록과
소스 트리를 확인했다. Qwen2 텍스트 모델 지원이나 기존 Qwen-VL 예제를 Qwen3-VL 지원으로
간주하지 않는다. 이 브랜치의 안내만으로 현재 Qwen3-VL을 실행할 수 있다고 주장하지 않는다.
[Jetson 설치 안내](https://github.com/NVIDIA/TensorRT-LLM/blob/9d38cb7d1e77473ba27d5ee3b099e2e8eeacffe4/README4Jetson.md),
[의존성](https://github.com/NVIDIA/TensorRT-LLM/blob/9d38cb7d1e77473ba27d5ee3b099e2e8eeacffe4/requirements-jetson.txt),
[모델 등록](https://github.com/NVIDIA/TensorRT-LLM/blob/9d38cb7d1e77473ba27d5ee3b099e2e8eeacffe4/tensorrt_llm/models/__init__.py)

기존 가상환경에서는 `pip install --dry-run --ignore-installed --no-deps --no-cache-dir`
방식으로만 적합성을 확인했다. 지정한 NVIDIA 인덱스의 `tensorrt-llm==0.12.0` 배포 wheel은
`No matching distribution found`로 실패했다. 이것은 wheel 조회 결과이지 소스 빌드가
원천적으로 불가능하다는 증명은 아니다. 공식 Jetson Torch cp310 파일도
`is not a supported wheel on this platform`으로 거부됐다. 패키지는 실제 설치하지 않았다.

Docker 클라이언트는 설치돼 있지만 hana의 소켓 접근은 permission denied였고,
`sudo -n docker version`도 비밀번호를 요구했다. Docker 그룹이나 소켓 권한은 변경하지
않았다. 컨테이너 이미지 pull/run도 수행하지 않았다. 이 권한 문제만 해결하면 CUDA/L4T와
모델 지원 문제까지 해결된다고 가정하지 않는다.

최신 TensorRT-LLM 공식 문서는 TensorRT 엔진 백엔드와 `trtllm-build` 제거를 안내하며,
Qwen3-VL 지원표는 PyTorch 백엔드에 있다. 따라서 최신 패키지 설치를 논문의
TensorRT-LLM C++ 엔진 재현이라고 표현할 수 없다.
[백엔드 변경 안내](https://nvidia.github.io/TensorRT-LLM/latest/legacy/tensorrt-backend-removal.html),
[현재 모델 지원표](https://nvidia.github.io/TensorRT-LLM/latest/models/supported-models.html)

다음 진행에는 **JetPack/OS 변경 허용 여부와 실제 Qwen3-VL 엔진 경로 확정**이 필요하다.
J4012 캐리어보드용 제조사 BSP 지원·부팅 저장장치·전체 환경 백업/복구를 먼저 확인해야
한다. 일반 Orin 지원표를 보고 제조사 이미지에 바로 업그레이드하지 않는다.
TensorRT Edge-LLM은 별도 제품이며 현재 공식 Orin 지원표는 JetPack 7.2/CUDA 13.2를
명시한다. 과거 0.6.0 문서는 JetPack 6.2.x의 실험적 호환 경로도 안내하지만, 이것도
논문 조합 재현이나 J4012에서의 성공 보장은 아니다. 대체 런타임 사용은 별도 확인을 받는다.
[현재 Edge-LLM 지원표](https://nvidia.github.io/TensorRT-Edge-LLM/user_guide/getting_started/support-matrix.html),
[0.6.0 플랫폼 안내](https://nvidia.github.io/TensorRT-Edge-LLM/0.6.0/developer_guide/getting-started/overview.html)

점검 기록은 `results/awq_trtllm_20261008/compatibility.json`에 명령·실제 오류·공식 소스
커밋/해시·패키지/소스 보존 검증과 함께 저장했고 PC와 Jetson의 파일 해시를 확인했다.
`probe.py`는 이번 점검의 재현 기록이며 추론 백엔드가 아니다. 기존 런타임과 requirements는
변경하지 않았다. 점검 전후 Python 패키지 목록과 기존 소스 해시가 동일함을 확인했다.
README의 이번 설명 추가는 점검 종료 후 반영했다. 새 엔진이 준비될 때까지 검증된
Q8_0 + FA on 실행 구성을 유지한다.

## 상태 단어 출력의 양자화·FA 비교 (2026-10-08)

기존 `values_auto`의 상태 단어 네 개 출력을 유지하고 본체 F16/Q8_0/Q4_K_M 및
FA off/on 비교 조건만 추가했다. 기존 출력 실험과 논문 정렬 프리셋의 기본값은 변경하지
않았다. INT4 AWQ + TensorRT-LLM 작업은 보류 상태이며 이 실험은 llama.cpp GGUF 비교다.

모델의 출력 순서는 people·equipment·visibility·path다. 아래는 형식 설명용 예시이고
정답 예시를 추론 Prompt에 추가하지 않는다.

```text
present not_observed clear unknown
```

기존 `build_values_prompt`·GBNF·단어 해독기·AI Event 변환을 재사용한다. 시각 인코더와
KV 캐시는 F16을 유지하고 이미 준비된 공식 고정 가중치와 별도 FA 활성화 런타임을 사용한다.
실행 파일·라이브러리·Prompt/문법·원본/전송 이미지 해시는 검증 기록으로 비교한다.
`values_auto`의 auto는 cuBLAS auto이며 **FA off**다. `_flash`는 FA on을 뜻한다.

단일 이미지 Q8_0 + FA on 테스트는 다음과 같다. 기존 결과를 덮어쓰지 않도록 매번
새 출력 폴더명을 지정한다.

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python evaluation/run_gguf_benchmark.py \
  --model qwen3vl2b --image data/images/03_aihub_person_box_frame_025470.jpg \
  --semantic --semantic-profile minimal --forward-view --semantic-grammar \
  --minimal-encoding values --grammar-transport user-gbnf --max-new-tokens 128 \
  --weight-format q8_0 --flash-attention on --cublas-compute-type auto \
  --server models/runtime/llama.cpp/build-flash-20261008/bin/llama-server \
  --image-max-edge 512 --warmup --output-root results/values_q8_single_manual_01
```

Batch 초기 비교는 여섯 조건 모두 12장×1회로 실행한다. 각 조건에서 모델을 한 번 로드하고
이미지들을 연속 처리한다. 대표 지연은 11장, 12번 인공 블러는 별도 집계하며 사람 9·
장비 11·시야 11=31건/회의 채점 기준을 유지한다. 조건부 03번 이동경로도 따로 저장한다.

```bash
.venv/bin/python evaluation/run_speed_experiment.py \
  --conditions values_auto values_f16_flash values_q8 values_q8_flash values_q4 values_q4_flash \
  --server models/runtime/llama.cpp/build-flash-20261008/bin/llama-server \
  --repeats 1 --output-dir results/values_quant_matrix_manual_01
```

추가 반복에서는 같은 명령의 conditions를 확인할 후보로 제한하고 `--repeats 3`과
새 출력 폴더를 지정한다. 1회 전체 비교와 추가 반복 결과는 서로 다른 표본 수를 명시해
분리 보고한다. 실측 결과는 `results/values_quantization_20261008/`에 원본 응답·JSON/CSV·
서버 로그·환경·비교 해시와 함께 저장한다. 아직 실행하지 않은 조건의 수치를 만들지 않는다.

### 실제 측정 결과

전체 조건 초기 비교는 12장×1회/조건으로 실행했다. 아래 평균은 대표 11장 기준이며
12번 인공 블러는 제외했다. 점수는 **일치 / 오류 / 미판정** 순서다. 미판정은 모델의
`unknown` 출력이며 실행 실패가 아니다. 사람 정답이 unknown인 06·07번은 사람 채점에서
제외하므로 사람 9건+장비 11건+시야 11건=31건이다. 이동경로는 이 합계에 넣지 않는다.

| 본체 정밀도 | FA | 대표 평균 | 사람 | 운반장비 | 시야 | 합계 |
| --- | --- | --- | --- | --- | --- | --- |
| F16 | off | 3.682초 | 9 / 0 / 0 | 5 / 6 / 0 | 6 / 2 / 3 | 20 / 8 / 3 |
| F16 | on | 2.497초 | 9 / 0 / 0 | 5 / 6 / 0 | 6 / 2 / 3 | 20 / 8 / 3 |
| Q8_0 | off | 3.379초 | 9 / 0 / 0 | 5 / 6 / 0 | 6 / 2 / 3 | 20 / 8 / 3 |
| Q8_0 | on | 2.202초 | 9 / 0 / 0 | 5 / 6 / 0 | 6 / 2 / 3 | 20 / 8 / 3 |
| Q4_K_M | off | 3.421초 | 6 / 2 / 1 | 4 / 7 / 0 | 0 / 0 / 11 | 10 / 9 / 12 |
| Q4_K_M | on | 2.220초 | 7 / 0 / 2 | 5 / 5 / 1 | 0 / 0 / 11 | 12 / 5 / 14 |

Q8_0+FA on을 골라 상태 단어와 공백 없는 JSON을 각각 12장×3회 추가 비교했다.
아래 지연은 대표 11장×3회=33요청 기준이며, 점수는 각 회차 31건 기준이다.
두 형식 모두 3회에서 같은 응답과 점수가 반복됐다. 반복은 독립된 새 이미지가 아니다.

| 출력 형식 (모두 Q8_0+FA on) | 대표 평균 | p95 | 사람 | 운반장비 | 시야 | 회차별 합계 |
| --- | --- | --- | --- | --- | --- | --- |
| 상태 단어 네 개 | 2.227초 | 2.350초 | 9 / 0 / 0 | 5 / 6 / 0 | 6 / 2 / 3 | 20 / 8 / 3 |
| 공백 없는 JSON | 3.379초 | 3.702초 | 9 / 0 / 0 | 9 / 2 / 0 | 10 / 1 / 0 | 28 / 3 / 0 |

상태 단어는 JSON보다 평균 지연이 34.1% 낮지만, 판정 품질은 더 나빴다. 단어 방식의
운반장비 오류는 01·03·04·05·06·07번이다. 시야는 06·07번을 clear로 판정했고
01·02·03번은 unknown이다. Q4는 시야 11장을 모두 unknown으로 출력해 Q8보다 좋은
후보로 볼 근거가 없다. F16/Q8의 합계가 같더라도 이동경로까지 동일한 것은 아니다.

03번은 전방 카메라라는 **조건부 개발 가정** 아래 경로 차단 의심을 별도 확인했다.
Q8+FA 단어 출력은 3회 모두 `present present unknown unknown`으로 경로가 unknown이다.
같은 설정의 JSON은 아래처럼 3회 모두 경로 차단 의심을 출력했다. 다만 장비와 경로가
개발 기준에 맞아도 시야 limited는 이 이미지의 기준 clear와 달라 오류다.

```json
{"people":"present","equipment":"not_observed","visibility":"limited","path":"blocked_suspected"}
```

이 결과는 경로의 실제 이동 가능 여부나 ACS 제어 명령을 검증한 것이 아니다.
단어 방식에서 unknown을 정상 상태로 바꾸지 않으며, 단어 해독 후 내부 JSON과 AI Event는
기존 변환기로 생성한다. 객체 좌표나 설명 근거가 생기는 것은 아니다.

대표 평균 시간 구성은 단어/JSON 순서로 서버 입력 평가 1.414/1.416초, 생성
0.537/1.679초, 나머지 VLM 구간 0.276/0.284초, JSON·이벤트 후처리 0.00075/0.00072초다.
이미지 전처리 약 0.170초는 나머지 VLM 구간에 포함되므로 다시 더하지 않는다.
서버 입력 평가를 시각 인코더 단독 시간으로 해석하지 않는다. 총 지연은 이미지 읽기·
크기 조정·요청·GPU 추론·파싱·AI Event 변환까지 포함하며 모델 로딩·워밍업·파일 저장·
RAG·IPC 영상 전송·ACS 통신은 제외한다. **1초 목표는 아직 달성하지 못했다.**

실험 144요청(초기 72+추가 72) 모두 추론·형식 검증과 입력 해시 확인에 성공했다.
이는 내용 정답 144건이라는 뜻이 아니다. 초기 여섯 조건의 Prompt/GBNF는 원래 단어
실험과 같고 실행 파일·라이브러리·F16 시각 인코더도 고정했다. 형식 간 추가 비교에서는
출력 지시와 문법만 달라 전체 Prompt/문법 해시는 다르지만 상태 판정 정의와 전송 이미지,
Q8 본체·실행 파일·시각 인코더는 동일함을 확인했다. 두 비교 모두 소스·이전 평가 기록을
보존했다. README의 결과 추가는 측정 종료 후 수행했다.

Jetson 단위 테스트 60개가 통과했다(`tests_remote.log`). PC 테스트도 통과했으며 Torch가
없어 17개를 건너뛰었으므로 실제 GPU 검증은 Jetson 결과를 기준으로 한다.
코드 수정은 `evaluation/run_speed_experiment.py`의 여섯 조건/검증 분기와
`evaluation/test_semantic.py`의 조건 매핑·기존 기본값 보존 테스트뿐이다.
새 설치나 JetPack·전력 모드 변경은 없으며 기본 실행 설정도 변경하지 않았다.

현재 개발용 11장 기준에서는 **Q8_0+FA on의 공백 없는 JSON 유지**가 더 적절하다.
상태 단어는 속도 비교 후보로 남기되 인식 품질 개선 없이 기본 출력으로 전환하지 않는다.
전체 수치는 `matrix/summary.json`, 추가 반복은 `confirmation/summary.json`, 각 검증은
해당 폴더의 `verification.json`에 저장돼 있다. 주석은 최종 현장 정확도용으로 승인된
정답 세트가 아니므로 현장 성능이나 안전성을 보장하는 수치로 사용하지 않는다.

## 정의 문구 Prompt 후보 비교 (2026-10-08)

`evaluation/run_prompt_experiment.py`는 기존 Qwen3-VL-2B Q8_0+FA on, 공백 없는 네 상태
JSON·GBNF·파서·AI Event 변환을 고정하고 people/equipment/visibility 정의 문구만 비교한다.
역할·출력 지시와 조건부 이동경로 정의는 원래 Prompt 그대로다. 기본 Prompt는 자동 변경하지
않는다. 시각 토큰·해상도·양자화는 이 실험에서 변경하지 않는다.

젯슨에는 8B 최적화 모델이 없으므로 이 실험은 **Codex가 제안한 정의 후보의 오프라인 비교**다.
논문의 Qwen3-VL-8B 자동 최적화·16회 반복·UCF-Crime AUC 재현이라고 표현하지 않는다.
새 모델·패키지 설치 없이 기존 실행/평가기를 재사용한다. 후보와 선택 규칙은 결과 전에
동결하고 정답·파일명·이미지별 정답 예시는 추론 Prompt에 넣지 않는다.

개발용 원래 12장 중 대표 11장을 선택 점수로 쓰고 인공 블러 12번은 별도 기록한다.
추가 12장은 원본 해시가 겹치지 않는 분리 검증용으로만 사용하며 후보 선택에는 쓰지 않는다.
추가 이미지는 이전 실험에 사용했고 같은 원천 촬영 환경을 공유하며 주석도 사용자 미검수다.
따라서 완전히 미사용인 독립 현장 테스트셋이나 최종 정확도 검증으로 보고하지 않는다.
unknown 정답의 단정 출력과 장비 부재 미주석도 별도 집계한다.

개발 선택은 필드별 일치·오류·미판정·unknown 정답의 단정 및 조건부 경로가 기본값보다
퇴행하지 않는 후보를 우선한다. 그 안에서 일치가 많고 오류·미판정·평균 지연이 작은 순으로
한 후보를 고른다. 비퇴행 후보가 없으면 비교용 최상 후보만 분리 검증하고 개발 기준 탈락을
명시한다. 검증 결과를 보고 다른 후보로 바꾸거나 검증 이미지 정답으로 문구를 다시 고치지 않는다.

개발 비교(후보별 1회)는 다음과 같다. 출력 폴더는 매번 새 이름을 지정한다.

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python evaluation/run_prompt_experiment.py --phase develop \
  --candidates results/prompt_optimization_20261008/candidates.json \
  --dataset data --image-manifest data/representative_images.json \
  --annotations data/representative_annotations.json --repeats 1 \
  --server models/runtime/llama.cpp/build-flash-20261008/bin/llama-server \
  --output-dir results/prompt_develop_manual_01
```

선택한 후보와 기본값의 분리 검증(각 3회):

```bash
.venv/bin/python evaluation/run_prompt_experiment.py --phase validate \
  --candidates results/prompt_optimization_20261008/candidates.json \
  --dataset data/minimal_additional_20261007 \
  --image-manifest data/minimal_additional_20261007/manifest.json \
  --annotations data/minimal_additional_20261007/annotations.json \
  --development-summary results/prompt_develop_manual_01/summary.json --repeats 3 \
  --server models/runtime/llama.cpp/build-flash-20261008/bin/llama-server \
  --output-dir results/prompt_validate_manual_01
```

원래 개발 이미지 재확인은
`--phase confirm`과 첫 명령의 dataset/manifest/annotations, 개발 결과 경로 및
`--repeats 3`을 지정한다. 순서·정답 기준·입력 해시가 다른 실행은 구분해서 기록한다.
각 후보의 원본 응답/JSON/CSV/실행 명령/서버 로그, 회차별 채점, Prompt 동결 파일,
원본·전송 이미지 해시, 소스/런타임/가중치/문법 보존 검증은 해당 출력 폴더에 저장한다.
`results/prompt_optimization_20261008/`는 이번 실험 기록이며 핵심 추론·이벤트 모듈은 수정하지 않는다.

### Prompt 후보 실측 결과와 채택 판단

실제 GPU 추론 192요청(개발 48+분리 검증 72+개발 재확인 72)을 수행했다.
워밍업 8회는 요청/지연/점수에서 제외했다. 192요청 모두 추론·시멘틱 형식 검증에
성공했다. 내용 정답 192건이라는 뜻은 아니다. Jetson 단위 테스트 64개도 통과했다.
PC는 64개 중 Torch 의존 17개를 건너뛰었다. 테스트 기록은 `tests_remote.log`다.

초기 개발 비교는 후보별 원래 12장×1회다. 아래 지연은 대표 11장 기준이며
합계 31건(사람 9+장비 11+시야 11), 점수는 일치/오류/미판정 순서다.
이동경로는 31건과 별도로 조건부 03번을 평가했다.

| 후보 | 문구 변경 내용 | 대표 평균 | 합계 | 03번 경로 |
| --- | --- | --- | --- | --- |
| baseline | 기존 정의 유지 | 3.363초 | 28 / 3 / 0 | blocked_suspected |
| recognizable_evidence | 인식 가능한 부분·원거리 장비의 근거 강조 | 3.498초 | 28 / 3 / 0 | clear |
| independent_states | 각 상태를 독립적으로 판단하도록 설명 | 3.555초 | 21 / 6 / 4 | unknown |
| concise_definitions | 간결 표현과 정지·부분 노출 장비 조건 보강 | 3.428초 | 29 / 2 / 0 | unavailable |

모든 후보가 03번 경로의 비퇴행 기준에 탈락했다. 전체 일치가 가장 많은
`concise_definitions`만 비교용으로 추가 검증했다. 검증으로 다른 후보를 재선택하거나
문구를 다시 고치지 않았다. 기본 Prompt·정답·출력 문법은 자동 변경하지 않았다.

선택 후보/기본값을 각 이미지 세트에서 각각 3회 반복한 실제 결과는 다음과 같다.
점수는 회차별이며, 각 세트에서 세 회차의 응답·점수는 같았다.

| 세트 | Prompt | 평균 지연 | p95 | 회차별 일치/오류/미판정 |
| --- | --- | --- | --- | --- |
| 원래 대표 11장, 31판정/회 | 기본값 | 3.375초 | 3.700초 | 28 / 3 / 0 |
| 원래 대표 11장, 31판정/회 | concise_definitions | 3.460초 | 3.716초 | 29 / 2 / 0 |
| 추가 12장, 26판정/회 | 기본값 | 3.379초 | 3.830초 | 14 / 12 / 0 |
| 추가 12장, 26판정/회 | concise_definitions | 3.447초 | 3.856초 | 21 / 5 / 0 |

원래 세트의 지연 표본은 11장×3회=33개, 추가 세트는 12장×3회=36개다.
원래 인공 블러 12번은 계속 별도 기록했고 대표 지연·31판정에 넣지 않았다.
추가 세트는 사람 정답이 확정된 5장+장비 존재 정답 9장+시야 12장=26판정/회다.
장비 부재 정답이 확정된 이미지는 없어서 추가 세트만으로 장비 오탐률을 검증할 수 없다.
또 두 Prompt 모두 추가 세트의 사람 정답 unknown인 7장을 매회 단정 출력했다.
이 7건은 26판정 합계에서 제외되지만 `unknown_reference_definite_predictions`로
보존했으며, 미판정 0이라는 숫자를 불확실성 처리 성공으로 해석하지 않는다.

선택 후보는 원래 06·07번의 운반장비 존재를 `present`로 바꾸어 두 누락을 줄였지만,
09번 고정 설비를 `equipment: present`로 오인하는 새 오류를 만들었다. 03번 시야는
두 Prompt 모두 `limited`라 개발 기준 clear와 불일치했다. 장비 점수는 기본값
9/2/0→후보 10/1/0, 사람 9/0/0·시야 10/1/0은 같았다.

03번의 원본 응답(두 조건 모두 세 회차에서 동일):

```text
기본값: {"people":"present","equipment":"not_observed","visibility":"limited","path":"blocked_suspected"}
후보:   {"people":"present","equipment":"not_observed","visibility":"limited","path":"unavailable"}
```

이동경로 정의 문구를 고정했어도 다른 필드 정의 변경 뒤 경로 판정이 달라졌다.
조건부 경로 차단 의심을 기본값은 3/3회 표시했으나 후보는 0/3회이고 unavailable이다.
실제 주행 가능성이나 ACS 제어를 확인한 결과는 아니다.

후보 이름은 간결 정의지만 **실제 입력 토큰은 줄지 않았다.** 원래 세트 재확인의
평균 서버 입력 토큰은 기본값 507.09→후보 534.09개(이미지/템플릿 포함),
입력 평가 시간은 1.416→1.481초, 출력 토큰은 24.36→24.00개, 생성 시간은
1.674→1.672초였다. 일부 표현을 줄여도 조건 보강으로 입력은 늘었고 출력도 거의
줄지 않아 속도 개선이 확인되지 않았다. 1초 목표는 여전히 미달이다.

세 단계 모두 소스·입력 해시·기존 평가 기록 보존을 검증했고, 단계 사이에서도
실행 파일/라이브러리/가중치/F16 시각 인코더/GBNF와 고정 실행 설정이 동일했다.
개발/추가 세트의 원본 해시는 중복이 없으며 개발/재확인 전송 이미지도 같았다.
PC에 결과를 가져오면서 전송 파일 해시를 확인했다. 결과 문서 추가는 모든 측정 종료 후
수행했으며 소스 동결 검증의 README 해시는 그 이전 측정 시점의 해시다.

최종 판단은 **기존 Q8_0+FA on·공백 없는 JSON·기본 Prompt 유지**다. 후보는 참고용으로
남기지만 기본값에 적용하지 않았다. `decision.json`에 미채택 이유와 교차 검증을,
`develop/summary.json`·`validate/summary.json`·`confirm/summary.json`에 각 실측 결과를
저장했다. `candidates.json`은 후보 문구 기록이며 추론 코드나 최종 정답이 아니다.
이번 결과를 논문 자동 최적화의 성공/실패, 독립 현장 정확도나 안전 성능으로 일반화하지 않는다.

## 시야 항목 제거 비교 (2026-10-08)

`visibility` 판정 정의와 출력 키를 함께 제거하는 **선택 실험**이다. 기존 기본값은
4항목 그대로 유지하며 `--omit-visibility`를 지정한 minimal JSON만 3항목을 사용한다.
사람·운반장비의 정의와 unknown, 이동경로 정의와 unavailable/unknown은 변경하지 않는다.
따라서 가림·블러·어둠으로 이동경로를 확인할 수 없는 조건은 경로 정의에 남아 있다.

3항목의 전송 형식 예시(실측 응답이 아닌 형식 설명):

```json
{"people":"present","equipment":"not_observed","path":"blocked_suspected"}
```

`src/semantic.py`는 선택 Prompt·스키마·파서·이벤트 변환을 담당한다. 생략한 시야는
정상/clear로 채우지 않고 결과와 시야 이벤트 평가에서 제외한다. 기존 상태/코드 출력은
유지하며 시야 생략과 함께 사용할 수 없다. `evaluation/run_gguf_benchmark.py`의
`--omit-visibility`가 선택 기능을 연결한다. `evaluation/evaluate_results.py`는 시야를
`omitted_by_profile`로 분리해 실패·미판정·정답에 합치지 않는다.
`evaluation/run_prompt_experiment.py --visibility-ablation`은 기존 4항목/새 3항목을
같은 입력·모델 설정으로 각각 반복 평가한다. `evaluation/test_semantic.py`는
정의 보존·엄격 파싱·생략 이벤트·출력 문법의 회귀 테스트를 포함한다.
새 패키지나 모델 설치는 필요 없다.

단일 이미지 테스트(이미지 경로는 실제 파일로 교체):

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python evaluation/run_gguf_benchmark.py --model qwen3vl2b \
  --image data/images/01_loco_person_vehicle_task05_000201_loco_004870_004870_2744456_6488.jpg \
  --semantic --semantic-profile minimal --forward-view --omit-visibility \
  --semantic-grammar --grammar-transport user-gbnf --minified-json \
  --weight-format q8_0 --flash-attention on --image-max-edge 512 \
  --server models/runtime/llama.cpp/build-flash-20261008/bin/llama-server \
  --output-root results/no_visibility_single_manual_01
```

비교용 Batch 실행은:

```bash
.venv/bin/python evaluation/run_prompt_experiment.py --phase develop --visibility-ablation \
  --dataset data --image-manifest data/representative_images.json \
  --annotations data/representative_annotations.json --repeats 3 \
  --server models/runtime/llama.cpp/build-flash-20261008/bin/llama-server \
  --output-dir results/visibility_ablation_manual_01
```

추가 세트 비교는 `--phase validate`, dataset/manifest/annotations를
`data/minimal_additional_20261007`와 그 안의 `manifest.json`/`annotations.json`으로 바꾸고
`--development-summary results/visibility_ablation_manual_01/summary.json`을 추가한다.
출력 폴더는 매번 새 이름으로 지정한다. 각 조건에서 모델은 한 번 로드하고 반복 입력한다.

공통 정확도 합계는 사람·운반장비 **20판정/회(대표 11장)** 또는 **14판정/회(추가 12장)**다.
이동경로는 조건부 03번만 별도 채점하고 미주석 경로는 정답으로 단정하지 않는다.
인공 블러 12번은 스트레스 결과로 분리하며 unknown 정답의 단정도 별도 기록한다.
지연은 이미지 읽기·전송·응답·파싱/내부 이벤트 변환을 포함하고,
모델 로딩·워밍업·파일 저장·RAG·IPC·ACS는 제외한다. 모델/가중치/시각 인코더와
실행 조건은 고정하되 3/4항목에 맞는 문법만 각각 다르며 예상 문법 해시를 확인한다.
원본 응답, JSON/CSV, Prompt, 입력 해시, 회차별 평가와 검증을 결과 폴더에 보존한다.
추가 세트는 기존 사용 데이터·미검수 주석이므로 독립 현장 정확도 검증이 아니다.

### 시야 제거 실측 결과와 판단

`results/visibility_ablation_20261008/`에 원본 응답·JSON/CSV·Prompt·채점·검증을 저장했다.
Qwen3-VL-2B Q8_0+FA on, F16 시각 인코더/KV, 긴 변 512px, 시각 토큰 256~768,
context 4096, threads 4, temperature 0, seed 1, cache off, 최대 생성 128토큰을 고정했다.
모델·실행 파일·라이브러리·이미지는 같고 시야 포함 여부에 맞는 출력 문법만 달랐다.
실제 요청은 144회(두 세트×두 조건×12장×3회)이며 워밍업 4회는 제외했다.
144회 모두 추론·시멘틱 형식 검증 성공이다. 내용 정답 144건이라는 뜻은 아니다.
Jetson 단위 테스트 69개 통과, PC는 69개 중 Torch 의존 18개를 건너뛰었다.

아래 점수는 **사람·운반장비 공통 항목**의 회차별 일치/오류/미판정이다.
기존 31/26판정 합계와 직접 비교하지 않는다. 각 조건의 원본 응답과 점수는 3회 모두 같았다.

| 세트 | 조건 | 평균 지연 | p95 | 공통 점수/회 |
| --- | --- | --- | --- | --- |
| 대표 11장, 20판정/회 | 기존 4항목 | 3.376초 | 3.702초 | 18 / 2 / 0 |
| 대표 11장, 20판정/회 | 시야 제거 3항목 | 3.007초 | 3.317초 | 17 / 3 / 0 |
| 추가 12장, 14판정/회 | 기존 4항목 | 3.375초 | 3.827초 | 8 / 6 / 0 |
| 추가 12장, 14판정/회 | 시야 제거 3항목 | 3.001초 | 3.269초 | 8 / 6 / 0 |

대표 지연 표본은 11장×3회=33개/조건, 추가는 12장×3회=36개/조건이다.
대표 인공 블러 12번은 대표 지연·점수에서 제외하고 스트레스로 별도 보존했다.
평균 지연 감소는 대표 10.95%, 추가 11.09%다. 1초 목표는 아직 달성하지 못했다.
조건을 순차 실행한 소규모 측정이며 장기 주기·최악 지연·현장 정확도를 보장하지 않는다.

대표 세트의 사람은 두 조건 모두 9/0/0, 장비는 9/2/0→8/3/0이었다.
기존에 놓친 06/07번 장비는 여전히 놓쳤고 **05번 장비를 새로 놓쳤다.**
09번 고정 설비는 두 조건 모두 운반장비로 출력하지 않았다.
추가 세트는 사람 5/0/0, 장비 3/6/0으로 두 조건이 같았다.
사람 정답 unknown인 대표 2장·추가 7장에서는 두 조건 모두 단정 상태를 출력했다.
이 항목들은 공통 점수 합계에서 제외하며 불확실성 처리 문제가 해결된 것으로 보고하지 않는다.
추가 장비 정답 9건은 모두 양성이므로 해당 세트로 장비 오탐률을 검증할 수 없다.

05번 실제 응답(3회 동일):

```text
기존: {"people":"not_observed","equipment":"present","visibility":"clear","path":"clear"}
제거: {"people":"not_observed","equipment":"not_observed","path":"clear"}
```

조건부 03번 이동경로는 두 조건 모두 `blocked_suspected`로 3/3회 일치했다.
3항목의 실제 응답은 다음과 같다.

```json
{"people":"present","equipment":"not_observed","path":"blocked_suspected"}
```

그 외 대표 06번 경로 unavailable→clear, 07번 blocked_suspected→clear,
스트레스 12번 blocked_suspected→clear, 추가 02번 blocked_suspected→clear 변화도 있었다.
이 경로들은 미주석이므로 개선/퇴행 정답 점수를 붙이지 않고 원본 변화를 기록했다.
시야 제거가 장비·경로의 응답에 영향을 주지 않는다고 가정할 수 없다.

대표 평균 서버 입력 토큰(이미지·템플릿 포함)은 507.09→485.09개,
출력 토큰은 24.36→19.64개였다. 입력 평가 시간은 1.416→1.389초,
출력 생성 시간은 1.678→1.343초로 줄었다. 지연 감소의 주된 측정 변화는 출력 생성이다.
서버 입력 평가 시간을 시각 인코더 단독 시간으로 해석하지 않는다.

입력·소스·기존 기록과 런타임/가중치의 보존, 각 조건의 예상 문법 해시를 검증했다.
단계 간에도 런타임/가중치는 동일했고 두 세트의 원본 이미지 해시는 중복이 없었다.
기존 기본 Prompt가 이전 실험 기록과 같은 것도 확인했다. 결과 문서 추가는 모든 측정 이후다.
**기본 4항목은 유지하고 3항목은 `--omit-visibility` 선택 옵션으로만 남긴다.**
속도는 개선됐지만 대표 장비 판정의 비퇴행 기준에 탈락했으므로 자동 채택하지 않았다.
`decision.json`에 실제 점수·상태 변화·검증·미채택 근거를 저장했다.
