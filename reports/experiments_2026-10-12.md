# 2026년 10월 12일 입력 축소와 TensorRT 비교 기록

같은 날 재설치 전 GGUF 실험과 재설치 후 TensorRT Edge-LLM 실험이 있으므로 아래에서 분리했다.
각 절의 하드웨어·전력·정밀도·이미지 처리·측정 범위를 함께 확인한다. 서로 다른 환경의 수치를 단일 조건 비교로 합치지 않는다.
최신 비교는 Qwen3-VL-2B-Instruct의 FP16/AWQ 및 JSON/keyed 출력이다. AWQ keyed 평균 0.995초이나 p95 1.321초,
18/33건이 1초를 초과했다. RAG·실제 이동경로 판단·IPC/ACS는 제외돼 전체 1초 요구사항은 미달이다.
본문의 이전 ‘현재’, ‘기본값’, ‘다음 단계’는 각 실험 당시를 뜻한다. 현재 실행법은 [프로젝트 README](../README.md)를 따른다.
실험일: 2026-10-12. 문서 정리일: 2026-10-13. 새 성능 측정은 수행하지 않았다.

## 재설치 전 JetPack 5 GGUF 실험

## 신규 소형 후보 실행 (2026-10-12)

요청한 추천 순서의 네 모델은 FastVLM-0.5B, SmolVLM2-500M,
InternVL3.5-1B, FastVLM-1.5B다. 기존 SmolVLM-500M과 SmolVLM2는 구분한다.
Qwen3-VL-2B는 비교 기준선이며 기존 기본 모델과 Prompt는 자동 교체하지 않는다.

| 별칭 | 원본 모델 | 실행 방식 |
| --- | --- | --- |
| `fastvlm05b` | `apple/FastVLM-0.5B` | 공식 고정 리비전, NVIDIA PyTorch CUDA |
| `smolvlm2_500m` | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | ggml-org 변환 GGUF, llama.cpp CUDA |
| `internvl35_1b` | `OpenGVLab/InternVL3_5-1B` | bartowski 변환 GGUF, llama.cpp CUDA |
| `fastvlm15b` | `apple/FastVLM-1.5B` | 공식 고정 리비전, NVIDIA PyTorch CUDA |

FastVLM의 현재 llama.cpp 미지원은 FastViTHD 이미지 인코더에 관한 것이다.
텍스트 GGUF 파일이 있다는 이유만으로 이미지 추론 지원으로 간주하지 않는다.
FastVLM 이름의 0.5B/1.5B는 언어 모델 크기이며 전체 비전 모델의 크기와 다르다.
원본 모델·리비전·실제 실행 경로·가중치 해시는 결과 JSON에 기록한다.

### 파일 역할과 기존 구조 유지

- `evaluation/run_gguf_benchmark.py`: 기존 평가기에 SmolVLM2·InternVL3.5 별칭과
  공개 Q8_0 본체 선택을 추가했다. F16 시각 인코더는 별도로 유지한다.
- `evaluation/run_fastvlm_benchmark.py`: 공식 FastVLM의 이미지 토큰 입력,
  단일 로딩, 준비 추론, 반복 실행, CUDA 확인과 유한 JSON 출력 제약을 담당한다.
  파싱·개발용 이벤트 변환·JSON/CSV 저장은 기존 모듈을 재사용한다.
- `evaluation/test_semantic.py`: 기존 회귀 테스트와 새 모델·출력 토큰 제약 검증.
- `results/new_candidates_20261012/run_suite.py`: 이번 실험의 순차 실행 명령과
  입력 바이트·Prompt·과거 결과 보존 확인 및 반복별 개발용 채점을 재현한다.
- 같은 결과 폴더의 `transport.py`: SSH 백업·전송 해시 확인 기록이며 모델 추론 코드가 아니다.

별도 Backend/Factory 폴더, Fine-tuning, RAG 또는 ACS 제어 코드는 추가하지 않는다.

### 설치와 모델 준비

Jetson의 `/home/hana/Desktop/vlm`에서 실행한다. JetPack·CUDA·기존 NVIDIA Torch를
업그레이드하지 않는다. FastVLM 추가 의존성은 별도 디렉터리에만 최초 설치한다.

```bash
cd /home/hana/Desktop/vlm
# 기존 디렉터리가 있으면 재설치하지 않고 설치 로그·버전을 먼저 확인한다.
test -d models/runtime/fastvlm-deps || .venv/bin/python -m pip install --no-deps \
  --target models/runtime/fastvlm-deps timm==1.0.15 torchvision==0.16.2

.venv/bin/python results/new_candidates_20261012/run_suite.py download
.venv/bin/python -m unittest evaluation.test_semantic
```

FastVLM 실행 파일은 해당 프로세스 안에서만 추가 의존성 경로를 사용한다.
PyTorch 2.1.0 NVIDIA 빌드는 Transformers SDPA의 2.1.1 요구를 충족하지 않으므로
FastVLM 언어 모델은 GPU eager로 실행한다. SDPA 실패를 CPU 성공으로 처리하지 않는다.
Torchvision 이미지 확장 ABI 경고가 있지만 여기서는 그 확장을 호출하지 않고 PIL로
이미지를 읽는다. 이 설치본의 `torchvision.io`·검출용 네이티브 연산 지원을 보장하지 않는다.
FastVLM 공식 custom code는 고정 리비전을 사용하고 실제 코드 해시도 보존한다.
배포·상업적 사용 전에는 원본 모델의 Apple 라이선스 조건을 별도로 검토해야 한다.

### 단일 이미지 테스트

아래 이미지 경로는 기존 대표 이미지 03번이다. FastVLM 크기는
`--model fastvlm15b`로 바꾸면 된다. 모델 로딩 시간과 실제 추론 시간은 구분한다.

```bash
.venv/bin/python evaluation/run_fastvlm_benchmark.py \
  --model fastvlm05b --image data/images/03_aihub_person_box_frame_025470.jpg \
  --forward-view --warmup --repeats 1 --image-max-edge 512 \
  --output-root results/fastvlm_single

.venv/bin/python evaluation/run_gguf_benchmark.py \
  --model smolvlm2_500m --weight-format q8_0 \
  --image data/images/03_aihub_person_box_frame_025470.jpg \
  --server models/runtime/llama.cpp/build-flash-20261008/bin/llama-server \
  --semantic --semantic-profile minimal --forward-view --semantic-grammar \
  --grammar-transport user-gbnf --minified-json --flash-attention on \
  --cublas-compute-type f32 --image-max-edge 512 --warmup \
  --output-root results/new_gguf_single
```

InternVL3.5는 `--model internvl35_1b`에 해당하며 다른 비교 옵션은 유지한다.

### Batch Benchmark와 비교 조건

```bash
# 이름이 이미 존재하면 덮어쓰지 않는다. 재실행 시 새로운 --name을 사용한다.
.venv/bin/python results/new_candidates_20261012/run_suite.py benchmark \
  --name reproduced_01 --repeats 3 --cublas-compute-type f32
```

기존 대표 이미지 12장만 사용하며 인공 블러 12번은 스트레스로 별도 채점한다.
모델별 첫 이미지 준비 실행은 지연·정답 집계에서 제외한다. 본 평가에는 한 번
로드한 모델에 12장을 3회 전달한다. 정답 주석은 추론 종료 후 평가기에만 사용한다.
각 모델의 `models/<별칭>/predictions.json`·`benchmark.csv`에 원문·오류·지연,
`<별칭>_evaluation/`에 반복별 비교, `summary.json/csv`에 실측 요약을 저장한다.

FastVLM 공식 모델 설정 `image_aspect_ratio=pad`에 맞춰 전체 장면을 정사각형 캔버스에
보존한 뒤 내부 1024×1024 입력으로 변환한다. Hugging Face 간단 예시의 중앙 crop 경로는
`--vision-aspect-ratio model-card`로만 남긴다. 초기 crop 결과는 최종 주 비교에서 제외한다.
FastVLM-1.5B는 F16 변환에서 NaN이 발생해 공식 원본 정밀도인 BF16을 사용한다.
두 FastVLM 모두 BF16/eager를 기본으로 하며 `--dtype float16/float32`는 별도 실험 옵션이다.

공통 조건은 긴 변 512px 입력 바이트, 기존 영어 minimal Prompt, 사람·장비·시야·경로
4개 상태, minified JSON, 최대 출력 128토큰, threads 4, greedy 및 모델 상주다.
GGUF 후보끼리는 Q8_0 본체/F16 시각 인코더/KV, FA on, 동일 CUDA 서버·GBNF를 사용한다.
FastVLM은 BF16/PyTorch eager와 토큰 trie 제약이므로 완전 동일 런타임 비교가 아니다.
같은 입력 이미지라도 모델 고유 전처리·내부 해상도·시각 토큰 수는 다를 수 있다.
GGUF의 이미지 토큰 256~768 옵션이 모든 모델에서 실제로 같은 토큰 수를 만든다고 가정하지 않는다.
FastVLM은 실제 비전 입력 텐서 크기와 Processor 설정을 결과에 기록한다.

Latency에는 입력 처리·추론·원문 디코딩·엄격한 파싱·내부 이벤트 후처리를 포함한다.
모델 로딩·다운로드·워밍업·결과 파일 저장·RAG·IPC·ACS 통신은 제외한다.
형식 검증 성공은 내용 정답이 아니며, unknown 정답·미주석 경로를 음성으로 바꾸지 않는다.
1초 충족 여부는 정상 실측에 대해서만 판단한다. 실행 전 오류에는 지연이나 정확도를 채워 넣지 않는다.

### 신규 후보 실측 결과와 판단

주 비교 원본은 `results/new_candidates_20261012/comparison_f32/`의 GGUF 세 모델과
`comparison_pad/`의 FastVLM 두 모델이다. `final_summary.json/csv`, `all_responses.csv`에
최종 종합을 저장했다. 각 모델 12장×3회=36회, 총 180회 정상 추론·파싱을 확인했다.
각 모델 워밍업 1회는 제외한다. 인공 블러 12번을 제외한 대표 지연 표본은
모델당 11장×3회=33개이며, 모든 모델에서 원문 응답은 3회 동일했다.

다음 점수는 **사람·운반장비·시야의 개발용 상태 판정**이며 이미지 정답 개수가 아니다.
사람 정답 unknown 2장은 제외해 각 회차 31판정이다. 이동경로는 이 합계에 넣지 않는다.
개발용 작은 이미지 집합을 반복한 것이므로 독립 현장 정확도·안전 성능으로 해석하지 않는다.

| 모델 | 평균 지연 | p95 | 일치 / 오류 / 미판정 (각 회차 31판정) |
| --- | --- | --- | --- |
| FastVLM-0.5B | 3.282초 | 3.354초 | 12 / 19 / 0 |
| SmolVLM2-500M | 3.089초 | 3.337초 | 12 / 19 / 0 |
| InternVL3.5-1B | 5.128초 | 6.360초 | 24 / 6 / 1 |
| FastVLM-1.5B | 3.900초 | 4.138초 | 7 / 3 / 21 |
| Qwen3-VL-2B 기준선 | 3.754초 | 4.111초 | 27 / 4 / 0 |

GGUF 세 모델은 Q8_0 본체/F16 시각 인코더·KV, 동일 FA CUDA 빌드,
cuBLAS F32, 같은 사용자 GBNF로 실행했다. FastVLM 두 모델은 공식 BF16/eager와
토큰 trie, 전체 장면 보존 pad를 사용했다. 런타임·정밀도·내부 해상도는 완전 동일하지 않다.
FastVLM의 실제 비전 입력은 1×3×1024×1024, 비전 특징은 1×256×3072다.
PyTorch allocator 최대 할당은 FastVLM-0.5B 1.482GiB, 1.5B 3.476GiB였으며
이 값은 전체 RAM이나 GGUF 서버의 GPU 메모리와 같은 측정 범위가 아니다.

필드별 회차 점수:

| 모델 | 사람 (9판정) | 장비 (11판정) | 시야 (11판정) |
| --- | --- | --- | --- |
| FastVLM-0.5B | 3 / 6 / 0 | 6 / 5 / 0 | 3 / 8 / 0 |
| SmolVLM2-500M | 3 / 6 / 0 | 6 / 5 / 0 | 3 / 8 / 0 |
| InternVL3.5-1B | 9 / 0 / 0 | 7 / 4 / 0 | 8 / 2 / 1 |
| FastVLM-1.5B | 3 / 0 / 6 | 1 / 3 / 7 | 3 / 0 / 8 |
| Qwen3-VL-2B 기준선 | 9 / 0 / 0 | 9 / 2 / 0 | 9 / 2 / 0 |

- FastVLM-0.5B는 모든 이미지에 아래 동일한 네 상태를 출력했다. 36회 형식 성공이
  장면 구분 성공은 아니다. 장비 6/11도 모두 장비가 있다고 답한 결과다.
- SmolVLM2는 사람·시야·경로를 모든 이미지에서 동일하게 출력했고 장비는 05번만
  `present`, 나머지는 `not_observed`였다. FastVLM-0.5B와 합계가 같아도 오류 종류는 다르다.
- InternVL3.5는 사람 9/9는 맞췄으나 장비 02·05·06·07번을 놓쳤고 지연이 더 컸다.
- FastVLM-1.5B는 05~12번의 모든 상태가 `unknown`이었다. 오류가 적어 보이는
  7/3/21을 높은 정확도로 해석하지 않는다. 주석 unknown인 사람 06·07번과는 일치했으나
  판독 가능한 장면에서도 미판정이 많았다.
- Qwen 기준선은 장비 06·07번을 놓쳤다. 이번 cuBLAS F32 조건의 27/4/0은 이전
  auto 조건 28/3/0과 같지 않으므로 기존 기본 실행 조건을 F32로 자동 변경하지 않는다.
- 조건부 03번 이동경로는 Qwen·InternVL·SmolVLM2·FastVLM-0.5B가 3/3회
  `blocked_suspected`, FastVLM-1.5B는 3/3회 미판정이었다. 나머지 미주석 경로에는
  정답 점수를 붙이지 않으며, 한 사례 일치로 전체 경로 판단 성능을 보장하지 않는다.
- 사람 정답 unknown인 06·07번에서 FastVLM-1.5B만 unknown을 유지했고 다른 네 모델은
  확정 상태를 출력했다. 이 항목은 점수 합계와 별도로 보존한다.

FastVLM-0.5B의 실제 응답(모든 12장·3회 동일):

```json
{"people":"present","equipment":"present","visibility":"limited","path":"blocked_suspected"}
```

FastVLM-1.5B의 01번 실제 응답:

```json
{"people":"present","equipment":"not_observed","visibility":"clear","path":"unavailable"}
```

호환성 진단도 삭제하지 않았다. 초기 InternVL의 cuBLAS auto는
`CUBLAS_STATUS_NOT_SUPPORTED`로 서버가 종료됐고, GPU F32 연산 지정으로 복구했다.
FastVLM의 HF SDPA는 Torch 버전 요구로 거절돼 eager를 사용했다. 공식 generation_config에
EOS가 없어 종료 토큰을 명시했고, HF 4.46의 빈 입력 ID reshape 오류는 동일 JSON trie의
logits 마스크로 우회했다. FastVLM-1.5B의 F16 실행은 비정상 logits로 실패했으므로
공식 BF16 정밀도에서 재측정했다. 초기 오류·F16/crop 측정은 주 비교에서 제외한다.
BF16 전환과 pad 적용이 함께 바뀐 초기/최종 차이를 padding 단독 효과로 주장하지 않는다.

입력·Prompt 일치와 기존 기록 보존, GGUF 후보의 동일 CUDA 라이브러리 해시를 확인했고
최종 자료의 로컬 전송 해시를 검증했다. Jetson 회귀 테스트는 74개 모두 통과했다.
전체 프레임을 분석하는 정상 대표 표본 165개 중 **1초 이하가 나온 표본은 0개**였다.
RAG·IPC·ACS까지 포함한 1초 요구를 충족한 것으로 보고하지 않는다.
현재 기본 모델·Prompt·25W 전력 설정은 유지하며, 새 후보의 자동 채택은 하지 않는다.
이 결과는 이번 구조화 상태 요청·실행 경로에 대한 결과이며 각 모델의 일반 VQA 능력 전체를
평가하거나 원래 연구의 속도 개선 배수를 Jetson에 적용한 결과가 아니다.

## 이미지 입력 토큰 축소 실험 (2026-10-12)

Qwen3-VL-2B Q8_0+FA on의 전송 이미지·Prompt·4항목 공백 없는 JSON은 유지하고,
llama.cpp 내부 시각 토큰 제한만 줄였다. **1초 목표는 미달이며 기본 설정은 변경하지 않는다.**
핵심 추론·파서·평가기 코드는 수정하지 않았고 추가 패키지 설치도 없다.

### 측정 조건과 실제 토큰

동일한 대표 이미지 12장×3회×4조건=144회 GPU 추론과 별도 워밍업 4회를 수행했다.
조건별 모델은 한 번 로드하여 36개 요청을 순차 처리했다. 원본·전송 PNG 해시,
가중치·CUDA 실행 파일·라이브러리·Prompt·출력 문법 해시의 동일성을 확인했다.
F16 시각 인코더/KV, cuBLAS auto, 긴 변 512px, context 4096, threads 4,
temperature 0, seed 1, cache_prompt false, 최대 생성 128토큰을 고정했다.
새 후보 비교의 cuBLAS f32 기준선 3.75초와 혼합하지 않고 이번 auto 기준선을 새로 측정했다.

기존 최소 토큰을 유지하면 작은 이미지를 다시 확대하므로 축소 조건의 최소값은 1로 낮췄다.
최대값만 128/64/32로 바꾸었다는 뜻이 아니라 **최소·최대 시각 토큰 제한 두 인자만** 바꾼 비교다.
종횡비와 32px 단위 정렬 때문에 설정 상한과 실제 시각 토큰 수는 다르다.
각 요청의 `n_tokens_batch`를 서버 로그에서 확인했고 워밍업과 본 평가를 구분했다.

아래 지연은 대표 11장×3회=33표본/조건이며 인공 블러 12번은 스트레스로 별도 저장했다.
점수는 대표 사람 9·장비 11·시야 11=31판정의 **회차별 일치/오류/미판정**이다.
모든 조건에서 같은 이미지의 응답은 3회 동일했으며 반복은 독립 검증 이미지가 아니다.

| 조건 | 최소/최대 설정 | 실제 시각 토큰 | 평균 지연 | p95 | 일치 / 오류 / 미판정 |
| --- | --- | --- | --- | --- | --- |
| 기존 기준선 | 256 / 768 | 256~264 | 3.521초 | 3.890초 | 28 / 3 / 0 |
| 128 제한 | 1 / 128 | 120~121 | 2.901초 | 3.104초 | 25 / 6 / 0 |
| 64 제한 | 1 / 64 | 60~64 | 2.647초 | 2.885초 | 27 / 3 / 1 |
| 32 제한 | 1 / 32 | 25~28 | 2.515초 | 2.768초 | 24 / 7 / 0 |

지연 감소는 각각 17.61%, 24.84%, 28.58%다. 대표 표본 132개 중 1초 이하인 정상 결과는 0개다.
과거 auto 기준선 약 3.38초와 이번 3.52초는 다른 시점의 측정이므로 이번 조건 간 감소율은
이번 기준선으로 계산한다. 장기 발열·부하·최악 지연을 보장하는 결과가 아니다.

### 어떤 판단이 달라졌는가

- 128 제한: 05번 사람 없음→있음 오탐, 06·07번 제한된 시야→clear 오류가 추가됐다.
  장비는 기존처럼 06·07번을 놓쳤으며 개선되지 않았다.
- 64 제한: 05번 사람 없음→unknown 미판정, 03번 조건부 이동경로 차단 의심→unknown.
  시야는 03번이 개선되고 07번이 악화되어 총점만 보면 변화를 놓칠 수 있다.
- 32 제한: 02번 팔레트잭을 추가 누락했고, 05·09번 사람 오탐이 발생했다.
  03번 조건부 이동경로 차단 의심을 clear로 출력했다.
- 06·07번 사람 정답은 unknown이므로 31판정 합계에서 제외한다. 모든 조건이 두 이미지에
  definite 상태를 출력했고, 32 제한은 07번에 present를 출력했다. 이 변화에 정답 점수를 붙이지 않는다.
- 03번 경로는 기존/128에서 blocked_suspected 3/3, 64에서 unknown 3/3,
  32에서 clear 3/3이다. 다른 경로는 미주석이므로 경로 정확도를 주장하지 않는다.

03번 실제 응답은 다음과 같다. 시야와 경로를 별도로 채점하며 응답 전체를 정답이라고 단정하지 않는다.

```text
기존/128: {"people":"present","equipment":"not_observed","visibility":"limited","path":"blocked_suspected"}
64:       {"people":"present","equipment":"not_observed","visibility":"clear","path":"unknown"}
32:       {"people":"present","equipment":"not_observed","visibility":"clear","path":"clear"}
```

대표 평균 서버 입력 평가 시간은 1.461→0.901→0.710→0.606초로 감소했지만,
출력 생성 시간은 1.740→1.720→1.672→1.655초였다. 입력 토큰은 이미지·템플릿 포함
평균 507.09→366.36→307.45→272.91개이며 이미지 외 부분은 246개로 유지됐다.
입력 평가 시간은 시각 인코더 단독 시간이 아니다. 전체 지연의 잔여 시간에는 전처리·
시각 인코더·통신 등이 섞이며 입력 평가 시간과 이미지 전처리 시간을 중복 합산하지 않는다.
전체 지연은 이미지 읽기·전송·응답·파싱/내부 이벤트 변환을 포함하고,
모델 로딩·워밍업·파일 저장·RAG·IPC·ACS는 제외한다.

**판단:** 입력 축소의 가속 효과는 확인했으나 인식·경로 판단의 퇴행이 있어 자동 채택하지 않는다.
4항목 JSON의 출력 생성만 평균 1.65초가 남으므로 이 방식만으로 1초를 달성하지 못했다.
현재 기본 256~768 설정을 유지한다. AWQ/TensorRT 작업은 보류 상태이며 재개하지 않았다.
런타임은 좌표 grounding 작업에 1024개 이상 시각 토큰을 권장한다. 이번 상태 분류 결과를
좌표 grounding이나 실제 이동 가능 여부의 안전성 검증으로 확대 해석하지 않는다.

### 재현 명령과 기록

Jetson `/home/hana/Desktop/vlm`에서 단일 이미지의 64 제한 예시는 다음과 같다.
다른 이미지로 확인하려면 이미지 경로를 바꾸고 결과 폴더는 실행마다 새 이름을 사용한다.
이 예시는 테스트 옵션이며 운영 기본값 변경이 아니다.

```bash
.venv/bin/python evaluation/run_gguf_benchmark.py \
  --model qwen3vl2b --image data/images/03_aihub_person_box_frame_025470.jpg \
  --semantic --semantic-profile minimal --forward-view --semantic-grammar \
  --grammar-transport user-gbnf --minified-json \
  --weight-format q8_0 --flash-attention on --cublas-compute-type auto \
  --server models/runtime/llama.cpp/build-flash-20261008/bin/llama-server \
  --image-max-edge 512 --image-min-tokens 1 --image-max-tokens 64 \
  --context-size 4096 --threads 4 --max-new-tokens 128 --warmup \
  --output-root results/image_tokens_single_manual_01
```

같은 대표 12장을 3회 실행하는 Batch 명령은 다음과 같다.
128/32 비교는 `--image-max-tokens`만, 기준선은 최소/최대를 함께 256/768로 바꾼다.

```bash
.venv/bin/python evaluation/run_gguf_benchmark.py \
  --model qwen3vl2b --dataset data --image-manifest data/representative_images.json \
  --semantic --semantic-profile minimal --forward-view --semantic-grammar \
  --grammar-transport user-gbnf --minified-json \
  --weight-format q8_0 --flash-attention on --cublas-compute-type auto \
  --server models/runtime/llama.cpp/build-flash-20261008/bin/llama-server \
  --image-max-edge 512 --image-min-tokens 1 --image-max-tokens 64 \
  --context-size 4096 --threads 4 --max-new-tokens 128 --warmup --repeats 3 \
  --output-root results/image_tokens_batch_manual_01
```

실제 실행·집계 스크립트는 `results/image_tokens_20261012/experiment.py`,
원격 전송·해시 검증 기록은 같은 폴더의 `transport.py`다. 기존 결과가 있으면 덮어쓰지 않는다.
이번 결과는 `results/image_tokens_20261012/comparison/`에 저장했다.

- `summary.json`/`summary.csv`: 지연 분해, 정확도, 1초 이하 건수, 조건 동일성·소스 보존 검증
- `all_responses.csv`/`response_changes.json`: 144개 원본 응답과 기준선 대비 변화
- 각 조건의 `image_tokens.json`: 요청별 실제 이미지/전체 입력 토큰과 픽셀 제한 근거
- 각 조건의 `evaluation/`: 회차별 대표·스트레스·조건부 경로 평가
- 각 조건의 `models/qwen3vl2b/`: 원본 predictions/benchmark, 서버 로그·문법·실행 옵션
- `tegrastats.log`·환경 기록: 실행 중 상태, 전력 설정은 변경하지 않음

Jetson 기존 단위 테스트 74개 통과, 실행 종료 후 소유한 서버·측정 프로세스가 남지 않은 것을 확인했다.


## 재설치 후 JetPack 7.2 TensorRT Edge-LLM 실험

## J4012 VLM Baseline 평가 환경

Jetson Orin NX 16GB에서 VLM 후보를 동일한 이미지와 Prompt로 실행하고
응답 및 Latency를 비교하기 위한 Phase 1 개발환경이다.

2026-10-12 JetPack 7.2 재설치 후 코드·시험 자료를 복원했다. 기존 JetPack 5용
가상환경과 모델 캐시는 재설치로 없어졌으며, 아래 과거 실행 명령이 새 환경에서
모두 검증된 것은 아니다. 과거 15W·25W 결과와 새 기본 40W 결과를 구분한다.

## JetPack 7.2 TensorRT 환경 확인 (2026-10-12)

젯슨 작업 경로는 `/home/hana/Desktop/vlm`이다. 기존 소스 구조와
`requirements.txt`는 보존하고 `.venv-edgellm`을 따로 만든다.
이 경로는 **TensorRT Edge-LLM**이며, 과거 보류한 INT4 AWQ + TensorRT-LLM
실험과 동일하지 않다. 현재는 Qwen3-VL-2B의 FP16 실행과 별도 INT4 AWQ 비교를 확인했다.
기본 실행은 FP16이며 AWQ 결과를 기본값으로 적용하지 않는다.

실제 확인한 환경:

- Jetson Orin NX 16GB / GPU Orin SM 8.7
- Ubuntu 24.04.4 / L4T 39.2.0 / JetPack 7.2-b187
- Python 3.12.3 / CUDA Toolkit 13.2.1 / cuDNN 9.20.0.46
- 시스템 TensorRT 10.16.2.10 / Edge-LLM 0.11.0
- 전력 프로필: 재설치 기본 40W, 모드 4. 프로필 이름이며 실제 상시 소비전력을 뜻하지 않는다.
- CUDA 초기화·작은 TensorRT GPU 연산·Edge-LLM 네이티브 런타임 로딩 통과
- `pip check` 통과. 시멘틱 회귀 테스트 55개 통과, PyTorch 의존 19개 생략

### 설치와 런타임 확인

```bash
cd /home/hana/Desktop/vlm
sudo apt update
sudo apt install -y python3.12-venv
python3 -m venv --system-site-packages .venv-edgellm
.venv-edgellm/bin/python -m pip install --upgrade pip
.venv-edgellm/bin/python -m pip install -r requirements-edgellm.txt
.venv-edgellm/bin/python -m pip check
.venv-edgellm/bin/python -c 'import tensorrt; from tensorrt_edgellm import runtime; runtime.load(); print(tensorrt.__version__)'
```

`--system-site-packages`는 JetPack이 설치한 TensorRT 바인딩을 사용하기 위해 필요하다.
TensorRT를 pip로 추가 설치하거나 구형 `requirements.txt`를 이 환경에 설치하지 않는다.
NumPy 2.2.6과 시스템 구형 SciPy의 충돌은 가상환경 안의 SciPy 1.15.3으로 해결한다.
시스템 SciPy·NumPy 자체는 변경하지 않는다. 이 추론 경로에는 PyTorch가 필요하지 않다.

### 단일 이미지 반복 테스트

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python scripts/test_edgellm.py \
  --image data/images/01_loco_person_vehicle_task05_000201_loco_004870_004870_2744456_6488.jpg \
  --repeat 3 \
  --constrain-json --minified-json \
  --output-dir results/edgellm_my_test
```

`--image`만 다른 사진으로 변경할 수 있다. 결과를 보호하기 위해 매번 새로운
`--output-dir`을 사용한다. 모델은 프로세스당 한 번 로드하고 반복 실행한다.
첫 실행은 공식 `Qwen/Qwen3-VL-2B-Instruct` 리비전
`89644892e4d85e24eaac8bacfd4f463576704203`을 내려받고 언어·이미지 엔진을 생성한다.
이 준비 시간은 `load_latency_seconds`로 별도 기록한다. 후속 실행은 동일한
체크포인트와 빌드 옵션이면 엔진 캐시를 사용한다.

입력은 원본 이미지의 data URL과 `src/semantic.py`의 기존 최소 4상태 영어 프롬프트다.
공백 없는 JSON 지시를 덧붙이며, 정답 주석은 입력하지 않는다. 이미지 토큰 상한은
768, 생성 상한은 128, temperature 0, batch 1, context reuse 비활성이다.
`--forward-view` 없이 실행하면 이동경로는 항상 `unknown`이어야 한다.

`--constrain-json`은 기존 스키마의 허용 상태값만 생성하게 한다. 여기에
`--minified-json`을 함께 지정하면 같은 스키마에서 정규식 제약을 만들어 키 순서와
공백·줄바꿈도 제한한다. 정답값을 넣는 것이 아니며 내용 정확도를 보장하지 않는다.
제약 없는 첫 시험은 `people:"2"` 같은 숫자 응답으로 시멘틱 검증에 실패했다.

### 선정 이미지 Batch Benchmark

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python scripts/test_edgellm.py \
  --image-manifest data/representative_images.json \
  --constrain-json --minified-json \
  --output-dir results/edgellm_my_batch
.venv-edgellm/bin/python evaluation/evaluate_results.py \
  --predictions results/edgellm_my_batch/predictions.json \
  --evaluation-scope representative \
  --output-dir results/edgellm_my_batch
```

선정 목록의 `images[].file`을 목록 파일 기준 상대 경로로 읽는다. 모델은 한 번
로드하고 이미지들을 순서대로 실행한다. 이 런타임의 이미지 인코더 캐시는
기본 256MiB이며 Python API에 별도 해제 옵션이 없다. **같은 이미지의 두 번째
이후 반복은 이미지 엔진을 건너뛸 수 있으므로 새 프레임 지연으로 사용하지 않는다.**
이번 Batch는 서로 다른 12장을 한 번씩 입력했고 이미지 인코더 캐시 HIT가 없었다.
`encoder_cache_possible`은 동일 파일 내용의 재입력 가능성을 표시하며 실제 HIT 계측치는 아니다.

출력 폴더의 `predictions.json`과 `benchmark.csv`에 원본 응답, 추론 성공·실패,
시멘틱 검증, 이벤트 변환 결과 및 지연을 기록한다. JSON은 상세 내부 결과도 보존한다.
`latency_seconds`는 파일 읽기·입력 구성·네이티브 추론·시멘틱 후처리를 포함한다.
첫 반복은 `warmup=true`로 구분한다. **RAG·IPC 영상 수신은 포함하지 않으며,
이 시험만으로 RAG 포함 1초 이내 요구사항 충족이나 전체 정확도를 판단하지 않는다.**

추가 파일:

- `requirements-edgellm.txt`: 새 TensorRT 환경용 의존성. 과거 PyTorch 설치 목록과 분리.
- `scripts/test_edgellm.py`: 새 런타임의 단일 이미지·동일 이미지 반복 확인 도구.
  선정 목록을 이용한 Batch도 지원하며 기존 PyTorch/GGUF 평가기는 수정하지 않는다.
- `tools/jetson_ssh.py`: 재설치 후 확인한 SSH 공개 키를 고정하여 코드 복원·명령 실행.
  비밀번호는 `VLM_SSH_PASSWORD` 환경변수로 받는다. 키가 바뀌거나 원격 파일이 다르면 거부한다.

캐시·모델은 프로젝트의 `models/`와 `.cache/`에 둔다. 엔진 캐시 상한은 12GiB다.
공식 가중치는 약 4.26GB이며 엔진 생성에도 추가 여유가 필요하다.
Python 프런트엔드와 ONNX 없는 빌드는 공식 문서상 실험적 기능이다.
[NVIDIA 설치 안내](https://nvidia.github.io/TensorRT-Edge-LLM/user_guide/getting_started/installation.html),
[Python API 안내](https://nvidia.github.io/TensorRT-Edge-LLM/user_guide/examples/experimental-server.html).

### 실제 측정 결과

Qwen3-VL-2B FP16 / 40W / 이미지 상한 768 / 출력 상한 128 / 동일 영어 프롬프트에서
모델을 한 번 로드하고 12장씩 실행했다. 지연은 엔진 생성·모델 로딩·결과 저장을 제외하고
이미지 입력 준비·VLM·시멘틱 후처리를 포함한다. 아래 평균·범위는 **블러 스트레스
12번을 제외한 대표 11장**이며 첫 입력도 포함한다.

| 생성 제약 | 평균 지연 | 최소–최대 | 시멘틱 형식 성공 | 상태 정답 / 오답 |
| --- | --- | --- | --- | --- |
| 허용 상태 JSON Schema, 공백 허용 | 1.914초 | 1.575–2.273초 | 11/11 | 26/5 |
| 동일 상태 + 공백 없는 고정 순서 JSON | 1.462초 | 1.114–1.767초 | 11/11 | 26/5 |

12장 전체 평균은 각각 1.940초와 1.491초다. 공백 제거 시험은 12장 모두 형식 검증에
성공했고 이미지 엔진 캐시 재사용은 없었다. 대표 11장의 평가 가능한 상태 31개에서
사람 8정답/1오답, 운반장비 9정답/2오답, 시야 9정답/2오답이었다. 정답 unknown인
사람 항목 2개는 이 31개에서 제외한다. 이동경로는 이번에 전방 가정을 지정하지 않아
모두 unknown이며 채점하지 않았다. 개발용 소규모 주석 비교이지 현장 최종 정확도가 아니다.

오류는 5번 사람 오탐, 6·7번 운반장비 누락, 3·8번 시야 저하 오탐이었다.
따라서 속도가 줄어도 정확도 보완이 필요하고, **VLM만으로도 아직 1초 이내는 미달**이다.
RAG는 미구현이라 RAG 포함 지연을 측정하지 않았다. 과거 GGUF의 25W·Q8 조건과는
전력·정밀도·전처리가 달라 TensorRT만의 개선 폭으로 해석하면 안 된다.

1번의 실제 공백 없는 응답:

```json
{"people":"present","equipment":"present","visibility":"clear","path":"unknown"}
```

최초 엔진 생성 포함 준비는 373.829초, 다음 공백 없는 JSON 실행의 캐시된 엔진 로딩은
8.005초였다. 엔진·가중치는 남겨두고 시험 프로세스는 종료했다. 결과는 젯슨과 PC의
`results/edgellm_minified12_20261012/`에 있으며 `predictions.json`, `benchmark.csv`,
`review.json`, `review.csv`를 확인하면 된다. 비교 조건은 `results/edgellm_unique12_20261012/`,
설치·실행 로그는 PC `results/jetpack72_setup/`에 보존한다.

### INT4 AWQ 양자화와 동일 조건 비교

INT4 AWQ도 TensorRT **Edge-LLM**에서 실행한다. 별도 TensorRT-LLM 제품으로 전환하지 않는다.
원본 리비전과 FP16 엔진은 보존하고, 언어부의 196개 선형 가중치를 `W4A16_AWQ`로
양자화했다. 그룹 크기는 128, zero point 없음, pre-quant scale 사용이다.
이미지 인코더·임베딩·LM head·KV cache는 FP16으로 유지한다. 모델 전체가 INT4인 것은 아니다.

양자화 변환은 PC의 RTX 5070 Ti 16GB / 별도 WSL `Ubuntu-22.04`에서 진행했다.
젯슨용 일반 PyTorch 2.13 CUDA 패키지는 SM 8.7 미지원 경고가 있어 변환용으로 쓰지 않았다.
시험용으로 만들었던 젯슨 `.venv-awq` 4.6GB만 정리했고, 기존 `.venv-edgellm`은 변경하지 않았다.
엔진 생성과 모든 추론 측정은 젯슨에서 진행한다. PC의 추론 속도를 젯슨 결과로 쓰지 않는다.

공식 SDK 소스 `tools/TensorRT-Edge-LLM`은 `v0.11.0` / commit
`95515c2f87fba8982db5a519f9022277667b3cc9`이다. 호스트 변환용 의존성이므로
`tools/jetson_ssh.py restore`는 이 SDK 소스를 젯슨에 복사하지 않는다.
PC의 `.venv-awq-host`에서 PyTorch 2.13.0+cu130, ModelOpt 0.45.0, Transformers 5.14.1을 사용한다.

새 호스트 환경을 준비할 때만 Ubuntu-22.04 안에서 실행한다. 이미 준비된 환경을 삭제하거나
다른 WSL 배포판에 설치할 필요는 없다.

```bash
cd /mnt/c/Users/RND-001/prj/vlm
sudo apt update
sudo apt install -y python3-venv build-essential python3-dev
git clone --depth 1 --branch v0.11.0 https://github.com/NVIDIA/TensorRT-Edge-LLM.git tools/TensorRT-Edge-LLM
python3 -m venv .venv-awq-host
.venv-awq-host/bin/python -m pip install --upgrade pip
.venv-awq-host/bin/python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
.venv-awq-host/bin/python -m pip install -e 'tools/TensorRT-Edge-LLM[tools]'
.venv-awq-host/bin/python -m pip check
```

PC의 `models/qwen3vl2b_source_89644892/`는 실제 FP16 시험에 사용한 젯슨 원본을 가져온
폴더다. 가중치와 설정 파일을 SHA256으로 대조했고 출처는 `source_record.json`에 남겼다.
양자화 보정은 공식 도구의 VLM 자동 분기에 따라 **MMMU validation 이미지·질문 128개,
batch 1**을 사용했다. 대표 평가 이미지 12장이나 그 정답은 보정에 사용하지 않았다.
텍스트 옵션은 이 VLM 분기에서 사용하지 않는다. 이는 추가 AMR 평가 이미지 시험이 아니다.

아래 양자화 명령은 새 출력 폴더에서만 실행한다. 현재 폴더는 이미 결과가 있으므로
재양자화하려면 출력 이름을 변경해야 한다.

```bash
cd /mnt/c/Users/RND-001/prj/vlm
export HF_HOME="$PWD/.cache/hf_awq"
export XDG_CACHE_HOME="$PWD/.cache/awq_host"
export CUDA_CACHE_PATH="$PWD/.cache/awq_host/cuda"
test ! -e models/qwen3vl2b_int4_awq_128 && \
.venv-awq-host/bin/python -u -m tensorrt_edgellm.scripts.quantize llm \
  --model_dir models/qwen3vl2b_source_89644892 \
  --output_dir models/qwen3vl2b_int4_awq_128 \
  --quantization int4_awq --dtype fp16 --device cuda \
  --image_dataset mmmu --num_samples 128
```

가중치 파일은 4,255,140,312 → 2,186,333,424 bytes, 변환·저장 시간은 약 545.6초였다.
`hf_quant_config.json`에서 실제 AWQ 설정을 확인할 수 있다. `quantization_record.json`에는
원본 출처, SDK 버전, 보정 조건 및 새 가중치 해시를 기록했다. 전송 후에도 SHA256을 대조했다.

변환 과정의 알려진 사항: 첫 실행은 Triton C 컴파일러 누락으로 실패했으며 빌드 도구
설치 후 재시도에 성공했다. ModelOpt가 Transformers 버전의 미검증 경고 및 선택적 CUDA
확장 대체 실행 경고를 출력했다. 대체 경로는 PyTorch 텐서 연산이며, CPU로 모델 전체를
옮긴 젯슨 추론이 아니다. 원본과 양자화본의 Prompt 토큰 인코딩·대화 템플릿·종료 토큰은
같음을 확인했고, 이미지 전처리 설정 파일도 해시가 동일했다.

체크포인트는 이미 젯슨의 `/home/hana/Desktop/vlm/models/qwen3vl2b_int4_awq_128/`로
전송했다. 젯슨에서 실행:

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python scripts/test_edgellm.py \
  --checkpoint models/qwen3vl2b_int4_awq_128 --precision int4_awq \
  --image-manifest data/representative_images.json \
  --constrain-json --minified-json \
  --output-dir results/edgellm_awq_my_test
.venv-edgellm/bin/python evaluation/evaluate_results.py \
  --predictions results/edgellm_awq_my_test/predictions.json \
  --evaluation-scope representative --output-dir results/edgellm_awq_my_test
```

단일 이미지는 `--image-manifest` 대신 `--image 사진경로`로 실행한다. FP16 비교는
`--checkpoint`를 빼고 `--precision fp16`을 지정한다. 두 조건 모두 동일한 기존 Prompt,
원본 이미지, 768 이미지 토큰 상한, 128 출력 상한, 공백 없는 JSON, 40W를 사용한다.
3회 비교는 동일 프로세스의 `--repeat 3`이 아니라 **새 프로세스로 각각 한 번씩** 실행해
반복 이미지 인코더 캐시를 제외한다. 결과는 `results/edgellm_awq_20261012/`에 기록한다.

#### 동일 조건 실측 결과

FP16·AWQ 각각 독립 프로세스로 3회 실행했다. 각 회차에는 서로 다른 12장을 한 번씩
입력했고, 지연·정답의 주 비교는 12번 블러 스트레스를 제외한 **대표 11장**으로 한다.
아래 지연은 11장 × 3회 = 33프레임의 집계이며, 정답 수는 **회차당 평가 가능한 상태
31개**다. 3회 모두 동일한 응답·정답 집계를 재현했다. 같은 11장의 반복이지 33장 새 자료가 아니다.

| 조건 | 평균 | P95 (nearest-rank) | 최소–최대 | 1초 이내 프레임 | 정답 / 오답 / 판단불가 |
| --- | --- | --- | --- | --- | --- |
| FP16 | 1.464초 | 1.767초 | 1.107–1.773초 | 0/33 | 26 / 5 / 0 |
| INT4 AWQ | 1.107초 | 1.420초 | 0.846–1.428초 | 12/33 | 20 / 6 / 5 |

평균 지연은 약 **24.4% 감소**했고 가중치 파일은 약 **48.6% 감소**했다.
하지만 정확도와 판정 가능성이 떨어졌으므로 현재 AWQ 설정을 기본으로 채택하지 않는다.
응답 내용과 생성 토큰 수도 달라지는 실측 비교이며 고정 출력 토큰의 순수 연산 벤치마크는 아니다.
평균 생성 토큰은 대표 이미지에서 FP16 22.73개, AWQ 22.18개였다.

| 평가 상태 | FP16 정답 / 오답 / 판단불가 | AWQ 정답 / 오답 / 판단불가 |
| --- | --- | --- |
| 사람 관찰 | 8 / 1 / 0 | 4 / 1 / 4 |
| 운반장비 관찰 | 9 / 2 / 0 | 8 / 2 / 1 |
| 시야 | 9 / 2 / 0 | 8 / 3 / 0 |

주요 변화: 6·7번 운반장비 누락은 개선됐지만 3·9번 운반장비 오탐이 발생했다.
4·9·10·11번 사람 상태와 11번 운반장비가 unknown으로 바뀌었고, 9번 시야도 오답으로 바뀌었다.
사람 정답 unknown인 6·7번 항목 2개는 위 31개에서 제외한다. 이동경로는 두 조건 모두
전방 가정 없이 unknown으로 유지해 채점하지 않는다. 이는 개발용 정답 비교이며 현장 최종 정확도가 아니다.

블러 12번까지 포함한 전체 평균은 FP16 1.493초, AWQ 1.134초다. 두 조건 모두 36/36프레임의
시멘틱 형식 검증에 성공했지만 이는 내용이 맞다는 뜻이 아니다. 이미지 인코더 캐시 HIT는 없었다.
두 조건의 이미지 SHA256, Prompt, 생성 제약, 실제 입력 토큰 수가 모두 동일함을 대조했다.
네이티브 엔진 로그에서도 `quant=int4_awq_modelopt`, Orin SM 8.7, INT4 가중치 연결 196개와
FP16 이미지 인코더 연결 312개를 확인했다. FP16 엔진은 그대로 남겨 두었다.

**평균도 아직 1초를 초과하고, RAG는 포함하지 않았다. RAG + VLM + 이벤트 전체 1초 조건은 미달이다.**
원본 응답·개별 지연·검증 결과는 `fp16_1`~`fp16_3`, `int4_awq_1`~`int4_awq_3`의
JSON/CSV에 있다. `summary.json`은 조건·집계, `comparison.csv`는 12장 각각의 두 응답과
3회 평균 지연·변경 항목을 나란히 보여준다. PC와 젯슨 모두에 보존했다.

### Edge-LLM 출력 축약과 구간별 지연 비교 (2026-10-12)

기존 FP16/AWQ 엔진·체크포인트·기본값을 유지하고, JSON과 상태값만 출력하는 조건을
각각 비교했다. `src/semantic.py`의 판정 정의와 파서·내부 AI Event 변환은 수정하지 않았다.
RAG, 이동경로 ROI, 실제 ACS 제어는 이번 작업에서 구현하지 않았다.

변경·추가한 파일:

- `scripts/test_edgellm.py`: 기본 JSON은 유지하고 `--output-format values`와
  `--profile-stages`를 추가했다. SDK 소스를 바꾸지 않고 단일 동기 호출 경계를 측정한다.
- `evaluation/run_edgellm_experiment.py`: 네 조건을 독립 프로세스로 3회 비교하고,
  기존 채점기를 재사용해 JSON/CSV와 조건 동일성 검증을 저장한다. 별도 Nsight 추적도 지원한다.
- `evaluation/test_semantic.py`: 두 표현의 판정 정의·허용 상태·파싱 결과와 측정 래퍼의
  반환값·오류 보존을 검증한다. 총 76개 중 57개 통과, PyTorch 의존 19개 생략.

추가 Python 패키지는 필요 없다. 위 `.venv-edgellm`과 기존 AWQ 체크포인트를 사용한다.
GPU 추적에는 젯슨에 이미 설치된 Nsight Systems 2026.3.1을 사용했다. 시스템 패키지,
전력 모드, 엔진 빌드 옵션, 모델 가중치는 변경하지 않았다.

#### 입력·출력과 비교 조건

같은 원본 12장, 이미지 SHA256, 네 상태의 판정 정의, 출력 상한 128, 이미지 토큰 상한 768,
temperature 0, seed 0, batch 1, KV FP16, 컨텍스트 재사용 해제를 유지했다. 각 프로세스에서
12장을 한 번씩만 넣으므로 이미지 인코더 캐시 HIT는 0건이다. 회차마다 조건 순서를 회전했다.
기존 JSON 프롬프트의 출력 지시만 네 상태값 지시로 바꾸었고, 입력 토큰은 평균
801.636→792.636개로 9개 감소했다. 따라서 프롬프트 전체가 문자·토큰까지 같은 시험은 아니다.

상태값의 출력 지시는 다음과 같다. 이 뒤의 people/equipment/visibility/path 정의는
JSON 조건과 동일하며, 정답·파일명·이미지별 예시는 프롬프트에 넣지 않는다.

```text
Observe this warehouse image. Return ONLY four space-separated state values,
in order: people, equipment, visibility, path. No keys, JSON, arrays, reason
or explanation. Use visible evidence only; do not guess hidden objects,
movement, intent, distance or safety.
```

상태값 조건에도 JSON 조건과 같은 enum을 사용하는 regex를 적용했다. 문법은 형식을
제한할 뿐 시각적 정답을 강제하지 않는다. 원본 응답은 `response`에 보존하고 기존
`parse_values_response()`가 네 항목 JSON으로 검증·변환한 뒤 동일한 내부 이벤트 변환기를 쓴다.
변환된 네 상태는 `all_responses.csv`의 `program_state_json`, 이벤트는 각
`predictions.json`의 `structured_result`에 있다. 예를 들어 01번 FP16 상태값 실제 응답은
`present present unknown unknown`이며 프로그램 변환은 다음과 같다.

```json
{"people":"present","equipment":"present","visibility":"unknown","path":"unknown"}
```

이 시험도 전방 영상 가정 없이 `path=unknown`을 유지했다. 실제 이동경로 판단은 검증하지
않는다. 대표 11장의 31개 상태를 회차별 채점했고, 사람 정답 unknown인 6·7번 항목은
합계에서 제외했다. 블러 스트레스 12번은 별도 보존했다. 최종 현장 정확도 검증이 아니다.

#### 일반 실행의 실측 결과

다음 표는 Nsight를 켜지 않은 실제 GPU 추론 144건 중 대표 지연 33건/조건의 결과다.
첫 고유 이미지의 문법 컴파일·이미지 읽기·전처리·추론·파싱·내부 이벤트 변환을 포함하며
모델 로딩·엔진 준비·파일 저장·RAG·IPC/ACS는 제외했다. `warmup=true` 표시는 기존 첫 요청
표시이며 이번 집계에서는 그 요청도 포함한다. 점수와 응답은 세 회차 모두 동일했다.

| 조건 | 평균 지연 | p95 | 1초 이하 | 생성 토큰 평균 | 일치 / 오류 / 미판정, 회차별 |
| --- | --- | --- | --- | --- | --- |
| FP16 + JSON | 1.462초 | 1.763초 | 0/33 | 22.73 | 26 / 5 / 0 |
| FP16 + 상태값 | 0.833초 | 1.163초 | 27/33 | 7.91 | 17 / 5 / 9 |
| AWQ + JSON | 1.106초 | 1.422초 | 12/33 | 22.18 | 20 / 6 / 5 |
| AWQ + 상태값 | 0.732초 | 1.015초 | 30/33 | 7.36 | 12 / 8 / 11 |

상태값 출력의 평균 지연 감소는 FP16 42.99%, AWQ 33.88%다. 그러나 출력 내용도 바뀌었으므로
이 감소를 동일한 판단을 보존한 순수 형식 압축 효과라고 표현하지 않는다.
네 조건 모두 형식·파이프라인 성공 36/36이지만, 내용 정답 36/36이라는 뜻은 아니다.

| 조건 | 사람 일치/오류/미판정 | 장비 일치/오류/미판정 | 시야 일치/오류/미판정 |
| --- | --- | --- | --- |
| FP16 + JSON | 8/1/0 | 9/2/0 | 9/2/0 |
| FP16 + 상태값 | 9/0/0 | 6/5/0 | 2/0/9 |
| AWQ + JSON | 4/1/4 | 8/2/1 | 8/3/0 |
| AWQ + 상태값 | 6/2/1 | 6/5/0 | 0/1/10 |

상태값 조건은 4·5번 장비를 추가로 놓쳤고 3번에 장비 오탐을 냈다. 시야 unknown도 크게
증가했다. FP16에서는 5번 사람 오탐이 개선됐지만 전체 품질 개선으로 볼 수 없다.
AWQ 상태값에서는 10번 사람 오탐도 발생했다. **상태값 출력을 기본값으로 채택하지 않는다.**

#### 구간별 측정과 병목

일반 실행의 대표 평균 host wall-clock 구간은 다음과 같다. 요청 준비에는 이미지 디코딩·
입력 검증 및 네이티브 요청 구성이 포함된다. `response_finalize_ms`는 chat 전체에서
요청 준비·네이티브 호출을 제외한 프런트엔드 잔여 시간이며 응답 변환만의 독립 타이머가 아니다.

| 조건 | 파일/data URL 구성 | 요청 준비 | 네이티브 호출 | chat 잔여 | 파싱·내부 이벤트 |
| --- | --- | --- | --- | --- | --- |
| FP16 + JSON | 2.355ms | 91.326ms | 1366.066ms | 0.368ms | 1.343ms |
| FP16 + 상태값 | 2.343ms | 91.157ms | 737.924ms | 0.355ms | 1.415ms |
| AWQ + JSON | 2.422ms | 88.299ms | 1013.919ms | 0.376ms | 1.360ms |
| AWQ + 상태값 | 2.419ms | 88.515ms | 638.773ms | 0.369ms | 1.417ms |

시각 인코더・prefill・decode는 추가 48건의 **별도 Nsight 실행**에서 확인했다.
TensorRT enqueue의 NVTX 하위 시각/attention 층 이름과 CUDA launch 상관 ID로 연결해
모델 준비·CUDA graph capture를 제외했다. 단계별 GPU 최초 커널 시작~마지막 커널 종료
구간(span)의 대표 평균은 다음과 같다.

| 조건 | 시각 인코더 GPU span | prefill GPU span | decode GPU span |
| --- | --- | --- | --- |
| FP16 + JSON | 199.177ms | 202.820ms | 952.369ms |
| FP16 + 상태값 | 199.757ms | 202.261ms | 298.070ms |
| AWQ + JSON | 196.210ms | 236.370ms | 565.905ms |
| AWQ + 상태값 | 193.114ms | 234.809ms | 163.210ms |

GPU span은 병렬 커널 누적 연산 시간이 아니다. 특히 decode는 커널 사이의 CPU 문법 처리·
대기도 포함한다. 첫 출력 샘플링 등의 주변 작업을 모두 포함한 네이티브 wall-clock과도 다르다.
프로파일러의 부하가 있으므로 이 표를 일반 실행 지연과 합산하거나 일반 속도 표에 섞지 않는다.
FP16 JSON의 가장 큰 관측 구간은 출력 생성이며, 프로그램 파싱·이벤트 변환 약 1.4ms는
이번 1초 미달의 주된 원인이 아니다.

#### 재현 명령과 결과

단일 이미지 상태값 출력은 다음과 같다. 모델은 프로세스당 한 번만 로드한다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python scripts/test_edgellm.py \
  --image data/images/01_loco_person_vehicle_task05_000201_loco_004870_004870_2744456_6488.jpg \
  --output-format values --profile-stages \
  --output-dir results/edgellm_values_manual_01
```

AWQ 단일 실행에는 `--precision int4_awq --checkpoint models/qwen3vl2b_int4_awq_128`을
추가한다. JSON은 `--output-format json --constrain-json --minified-json`을 사용한다.
`values`와 JSON 전용 두 옵션은 함께 지정할 수 없다.

네 조건의 Batch 비교와 별도 GPU 추적・집계는 다음과 같다. 기존 결과 보호를 위해
새 경로를 사용하며, 추적 전에 일반 비교가 끝나야 한다.

```bash
.venv-edgellm/bin/python evaluation/run_edgellm_experiment.py \
  --phase run --passes 3 --output-root results/edgellm_output_manual_01
.venv-edgellm/bin/python evaluation/run_edgellm_experiment.py \
  --phase profile --passes 3 --output-root results/edgellm_output_manual_01
.venv-edgellm/bin/python evaluation/run_edgellm_experiment.py \
  --phase summarize --passes 3 --output-root results/edgellm_output_manual_01
```

실측 기록은 PC와 젯슨의 `results/edgellm_output_20261012/matrix/`에 보존한다.
`summary.json`은 지연・회차별 점수・조건 검증, `all_responses.csv`는 144개 원본 응답과
프로그램 변환 JSON, 각 회차의 `predictions.json`/`benchmark.csv`/`review.json`은
원본 출력・개별 지연・채점 상세다. `gpu_profiles.json`과 `.nsys-rep`/`.sqlite`는
별도 GPU 추적의 원본・구간 집계다. 원래 코드 스냅샷과 환경 기록도 같은 실험 폴더에 보존했다.

**판단:** 출력 생성 축소의 가속 효과는 확인했지만 판정 품질이 떨어졌다. 1초 초과도
남았고 RAG・실제 이동경로 판단은 제외돼 있어 전체 요구사항을 달성했다고 볼 수 없다.
운영 기본값은 FP16 + JSON으로 유지한다. 다음 후보는 필드 구분을 남기는 짧은 출력이며,
동일한 네 상태 판단을 보존하는지 다시 비교하기 전에는 기본값을 바꾸지 않는다.

### 짧은 필드 구분 출력 추가 비교 (2026-10-12)

키 없는 상태값에서 시야 unknown이 증가한 문제를 확인한 뒤, 상태 단어는 유지하고
짧은 필드 표시를 붙인 `keyed`를 추가 비교했다. 기본 실행은 여전히 FP16 + JSON이며,
모델·가중치·엔진·전력 모드·이미지·정답·판정 정의는 변경하지 않았다.

#### 입력과 프로그램 변환

출력 필드는 `p=people`, `e=equipment`, `v=visibility`, `r=path`다.
실제 프롬프트는 다음 출력 지시 뒤에 기존 JSON 프롬프트의 네 판정 정의를 그대로 붙인다.

```text
Observe this warehouse image. Return ONLY four key=value pairs separated by semicolons,
in order: p=people; e=equipment; v=visibility; r=path. Use the original state words
as values. No spaces, JSON, arrays, reason or explanation. Use visible evidence only;
do not guess hidden objects, movement, intent, distance or safety.
```

01번 AWQ의 실제 출력과 프로그램 변환은 다음과 같다.

```text
p=present;e=present;v=clear;r=unknown
```

```json
{"people":"present","equipment":"present","visibility":"clear","path":"unknown"}
```

`p/e/v/r` 구분자만 바꾸며 상태 단어를 한 글자 코드로 대체하지 않는다.
허용 상태와 순서는 기존 스키마로 만든 regex로 제한한다. 파서는 필드 누락·순서 변경·
중복·여분 문장·내부 공백·잘못된 상태를 보정하지 않고 실패로 기록한다. 원본 응답은
보존하고 기존 시멘틱 JSON·내부 AI Event 변환기로 넘긴다. 문법 제약은 정답 제약이 아니다.

#### 동일 조건의 실측 결과

FP16/AWQ 각각 JSON/keyed를 같은 시점에 3회 재실행했다. 총 144건, 프로세스마다 12장을
한 번씩 입력해 이미지 캐시 HIT는 0건이다. 아래 지연은 대표 11장×3회=33건/조건이며
점수는 회차당 31개 상태다. 응답·점수는 세 회차 모두 같았다. 사람 정답 unknown인
6·7번과 미주석/조건부 경로는 합계에서 제외하고 인공 블러 12번은 별도 보존한다.

40W, temperature 0, seed 0, 이미지 상한 768, 생성 상한 128, batch 1, FP16 KV,
컨텍스트 재사용 해제 조건이다. 경로 ROI를 제공하지 않아 path=unknown이다.
이미지 읽기·전처리·추론·파싱·내부 이벤트 변환과 첫 요청의 문법 컴파일을 포함하며
엔진 준비·모델 로딩·파일 저장·RAG·IPC/ACS는 제외한다. Nsight는 이번 비교에서 켜지 않았다.

| 조건 | 대표 평균 | p95 | 1초 이하 | 생성 토큰 평균 | 일치 / 오류 / 미판정, 회차별 |
| --- | --- | --- | --- | --- | --- |
| FP16 + JSON 재측정 | 1.462초 | 1.765초 | 0/33 | 22.73 | 26 / 5 / 0 |
| FP16 + 필드 구분 | 1.266초 | 1.583초 | 0/33 | 18.09 | 21 / 10 / 0 |
| AWQ + JSON 재측정 | 1.105초 | 1.419초 | 12/33 | 22.18 | 20 / 6 / 5 |
| AWQ + 필드 구분 | 0.995초 | 1.321초 | 15/33 | 17.73 | 25 / 5 / 1 |

평균 지연 감소는 FP16 13.37%, AWQ 9.94%다. 출력 지시의 매핑 설명으로 전체 입력 토큰은
평균 801.636→811.636개로 10개 증가했다. 판정 정의는 같지만 전체 프롬프트와 생성 내용은
달라졌으므로, 이를 동일한 판단을 보존한 순수 실행 엔진 가속으로 표현하지 않는다.
네 조건 모두 추론·시멘틱 형식 성공은 36/36이며 내용 정답 36/36이라는 뜻은 아니다.

| 조건 | 사람 일치/오류/미판정 | 장비 일치/오류/미판정 | 시야 일치/오류/미판정 |
| --- | --- | --- | --- |
| FP16 + JSON | 8/1/0 | 9/2/0 | 9/2/0 |
| FP16 + 필드 구분 | 9/0/0 | 7/4/0 | 5/6/0 |
| AWQ + JSON | 4/1/4 | 8/2/1 | 8/3/0 |
| AWQ + 필드 구분 | 9/0/0 | 7/3/1 | 9/2/0 |

AWQ에서는 채점 가능한 사람 9항목이 모두 맞았고 시야도 개선됐다. 반면 4번 포크리프트,
5번 혼재 장비, 7번 AMR은 not_observed로 누락했고 6번 장비는 unknown이다.
시야는 2·3번을 limited로 오판했다. 6·7번 사람은 정답 unknown으로 채점에서 제외했으며,
AWQ keyed는 7번에 not_observed를 단정했다. 9/0/0만으로 불확실한 사람 처리까지
완벽하다고 해석하지 않는다. FP16 keyed는 시야 오류가 늘어 채택하지 않는다.

AWQ keyed의 일반 실행 구간 평균은 입력/data URL 구성 2.424ms, 요청 준비 88.182ms,
네이티브 호출 902.411ms, chat 잔여 0.365ms, 파싱·내부 이벤트 변환 1.426ms다.
네이티브 호출의 세부 GPU 단계는 이번에 새로 분해 측정하지 않았다.
이전 키 없는 상태값 실험의 AWQ 12/8/11보다는 판정이 개선됐지만 이전 결과와 같은
하나의 동시 실험은 아니므로, 이번에 다시 실행한 JSON 기준선과의 비교를 우선한다.

**판단:** AWQ + 필드 구분은 후속 최적화 후보로 보존한다. 하지만 평균만 1초 아래이고
18/33건은 1초를 넘었다. 최대 1.330초이고 RAG와 실제 이동경로 판단도 제외했다.
따라서 RAG + VLM + 이벤트 전체 1초 목표는 아직 미달이며 기본값을 자동 변경하지 않는다.

#### 실행 방법과 파일 역할

추가 설치는 필요 없다. 기존 `.venv-edgellm`과 AWQ 체크포인트를 사용한다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python scripts/test_edgellm.py \
  --image data/images/01_loco_person_vehicle_task05_000201_loco_004870_004870_2744456_6488.jpg \
  --precision int4_awq --checkpoint models/qwen3vl2b_int4_awq_128 \
  --output-format keyed --profile-stages \
  --output-dir results/edgellm_keyed_single_manual_01

.venv-edgellm/bin/python evaluation/run_edgellm_experiment.py \
  --comparison keyed --phase run --passes 3 \
  --output-root results/edgellm_keyed_batch_manual_01
```

FP16 단일 실행은 `--precision int4_awq --checkpoint ...`만 생략한다.
`keyed`는 자체 문법이므로 `--constrain-json`/`--minified-json`과 함께 지정하지 않는다.
기존 JSON·values 명령과 기본값은 유지한다. 재집계에는 같은 경로・`--comparison keyed`와
`--phase summarize`를 사용한다. 기존 결과는 덮어쓰지 않고 새 출력 경로를 지정한다.

수정 파일은 `src/semantic.py`(프롬프트/엄격 파서 등록), `scripts/test_edgellm.py`
(선택 옵션/regex), `evaluation/evaluate_results.py`(같은 기준으로 keyed 채점),
`evaluation/run_edgellm_experiment.py`(비교 조건 선택), `evaluation/test_semantic.py`
(정의・이벤트・채점 동등성 및 잘못된 응답 거절 테스트)다. 총 79개 중 60개 통과,
PyTorch 의존 19개 생략이며 실제 GPU 검증은 위 144건을 기준으로 한다.

실측은 PC와 젯슨의 `results/edgellm_keyed_20261012/matrix/`에 보존했다.
`summary.json`은 조건 검증・지연・회차별 점수, `all_responses.csv`는 원본 응답과
프로그램 변환 JSON, 각 회차의 `predictions.json`/`benchmark.csv`/`review.json`은
추론·개별 지연·채점 상세다. 상위 실험 폴더에는 변경 전 코드와 환경・최종 검증 로그를
보존했다. 추론 중 소스・이미지 SHA・판정 정의・정밀도별 엔진 경로 동일성과 회차별
응답 안정성을 확인했다. 기존 엔진과 모델은 남아 있고 시스템・전력 설정은 변경하지 않았다.

이 절 아래는 과거 개발·측정 기록이다. 재설치 전 조건과 섞어 해석하지 않는다.
