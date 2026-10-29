# 재설치 전 개발환경 참고

이 파일은 이전 README의 공통 설치·사용·시멘틱 설명을 보존한 기록이다. 실험별 결과는 날짜별 문서로 분리했다.
아래 JetPack 5·Python 3.8·25W 및 `.venv` 명령은 과거 환경 기준이며, 현재 JetPack 7.2에서 그대로 실행하지 않는다.
본문의 ‘현재’, ‘기본값’, ‘다음 단계’는 작성 당시를 뜻한다. 현재 실행법은 [프로젝트 README](../README.md)를 따른다.
문서 정리일: 2026-10-13. 새 추론·성능 측정은 수행하지 않았다.

## 기록 당시 구현 범위

- Qwen2-VL-2B, SmolVLM-2.2B, SmolVLM-500M 모델 선택
- 별도 GGUF 런타임의 Qwen3-VL-2B, Qwen3.5-0.8B, LFM2.5-VL-450M, Cosmos-Reason2-2B 후보 평가
- 단일 이미지 추론
- 모델을 한 번 로드한 뒤 반복 이미지 추론
- 디렉터리 내 여러 이미지 Batch Benchmark
- 이미지별 응답, 성공·실패 여부, 오류 및 Latency 기록
- JSON 및 CSV 결과 저장
- 선택적 내부 시멘틱 JSON 검증과 5종 이벤트 변환(`--semantic`)
- 기존 상세·짧은 출력 보존, 근거 없는 최소 4상태 비교(`--semantic-profile minimal`)
- 개발용 주석 비교와 불확실·형식 실패의 별도 집계

## 2단계: 개발용 시멘틱 출력과 이벤트 변환

기존 실행은 그대로 유지한다. `--semantic`을 지정할 때만 공통 영어 Prompt로
객체·이미지상 위치·관계·사람 관찰 상태·시야·이동경로를 JSON으로 요청하고,
Python이 검증한 뒤 내부 이벤트를 만든다. 정답 주석은 모델에 전달하지 않는다.
이번 단계는 이미지 평가 기능이며 상시 영상 처리·RAG·ACS 통신 구현이 아니다.

### 파일 역할과 설치

- `src/semantic.py`: 공통 Prompt, JSON Schema, 엄격한 응답 검증, 5종 이벤트 변환.
- `src/inference.py`: 기존 PyTorch 단일·반복 추론과 선택적 후처리 연결.
- `evaluation/run_benchmark.py`: 기존 PyTorch Batch와 공통 JSON/CSV 저장.
- `evaluation/run_gguf_benchmark.py`: 기존 GPU 서버 단일·Batch와 선택적 문법 제약.
- `evaluation/evaluate_results.py`: 실행 이후에만 주석을 읽어 개발용 비교 결과 저장.
- `evaluation/test_semantic.py`: 모델을 로드하지 않는 검증·변환 회귀 테스트.

추가 패키지는 없다. 기존 `.venv`, Jetson GPU PyTorch와 GGUF CUDA 런타임 및
캐시된 모델을 사용한다. Windows PC에 일반 PyTorch를 새로 설치하거나 JetPack을
업그레이드할 필요는 없다. 기존 환경 설치 방법은 아래 설치 절을 참고한다.

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python -B evaluation/test_semantic.py
```

### 단일 이미지 테스트

GGUF 모델은 `lfm25_450m`, `qwen3vl2b`, `qwen35_08b`, `cosmos2_2b` 중 선택한다.
`--semantic-grammar`는 서버에 JSON Schema 문법을 적용한다. 기존 런타임의
`tools/server/README.md`에 명시된 `response_format`을 사용하며 내용 정확도를
보장하지 않는다. Python의 교차 필드 검증도 계속 수행한다.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B evaluation/run_gguf_benchmark.py \
  --model qwen3vl2b \
  --image data/images/03_aihub_person_box_frame_025470.jpg \
  --semantic --semantic-grammar --forward-view \
  --image-max-edge 512 --max-new-tokens 512 \
  --output-root results/semantic_single
```

기존 PyTorch 모델도 후처리 기능을 사용할 수 있다. 아래 명령은 JSON 문법 강제가
없는 Prompt 기반 추론이다. GGUF 실측과 같은 형식 성공률을 보장하지 않는다.

```bash
.venv/bin/python -B scripts/run_vlm.py \
  --model smolvlm500m \
  --image data/images/03_aihub_person_box_frame_025470.jpg \
  --semantic --max-new-tokens 512 \
  --output results/semantic_single/smolvlm500m.json
```

`--forward-view`는 실제 카메라 정보가 아니라 **개발 시험의 명시적 전방 시야 가정**이다.
실제 로봇 카메라·이동경로 ROI는 아직 확인하지 않았다. 옵션을 생략하면 모델의
`path.status`는 `unknown`이어야 하며 두 이동경로 이벤트는 확정하지 않는다.
옵션 없이 모델이 경로를 판정하면 검증 실패로 기록한다.

### Batch Benchmark와 개발용 비교

모델은 한 번 로드하고 선정 목록 순서대로 12장을 처리한다. 후보 간 동일한
Prompt·입력 긴 변·토큰 상한·문법 옵션을 사용한다. 아래 두 명령에서 모델 이름만
바꾸어 비교하며 같은 모델을 재실행할 때는 결과 루트를 새로 지정한다.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B evaluation/run_gguf_benchmark.py \
  --model lfm25_450m \
  --dataset data/images --image-manifest data/representative_images.json \
  --semantic --semantic-grammar --forward-view \
  --image-max-edge 512 --max-new-tokens 512 \
  --output-root results/semantic_batch

HF_HUB_OFFLINE=1 .venv/bin/python -B evaluation/run_gguf_benchmark.py \
  --model qwen3vl2b \
  --dataset data/images --image-manifest data/representative_images.json \
  --semantic --semantic-grammar --forward-view \
  --image-max-edge 512 --max-new-tokens 512 \
  --output-root results/semantic_batch

.venv/bin/python -B evaluation/evaluate_results.py \
  --predictions results/semantic_batch/qwen3vl2b/predictions.json \
  --include-conditional --output-dir results/semantic_batch/qwen3vl2b/review
```

`--include-conditional`을 생략하면 03번 조건부 경로 항목도 비교하지 않는다.
지정하더라도 원본 결과에 전방 시야 가정이 기록된 경우에만 해당 1항목을 비교한다.
나머지 미주석 이동경로 23항목은 양성·음성 어느 쪽으로도 채점하지 않는다.
사람·공존의 정답 `unknown`은 이진 혼동행렬에서 제외하고, 모델이 확정적으로 답한
사례는 별도 개수로 남긴다. 형식 실패나 모델의 `unknown`을 TN으로 합치지 않는다.

객체 비교는 주요 범주의 존재만 확인한다. 주석은 전체 객체 목록이 아니므로
정답에 없는 예측을 자동 오탐으로 확정하지 않는다. 개수·위치·관계·요약은 직접
검토해야 한다. 팔레트잭·포크리프트·AMR 장면 수준 교정은 별도로 누락을 확인하며,
출력 범주에 없는 기둥·장비 부품 등의 주석은 제외 내역을 남긴다.

### 출력 형식과 실패 처리

`structured_result`는 다음을 포함한다.

```text
schema_version      semantic-dev-0.1 (내부 개발용, 외부 인터페이스 아님)
frame_id            이미지 파일명
analysis_status     ok / partial / failed
objects             id, category, position (최대 6개)
relations           subject, relation, object (최대 4개, 존재하는 ID 참조)
people              present / not_observed / unknown
visibility          status(clear/limited/unknown), reason
path                status(clear/blocked_suspected/unavailable/unknown), reason
summary             장면 요약
event_assessments   5종 이벤트별 present / not_observed / unknown
ai_events           present인 이벤트만 포함, 근거·관련 객체 ID
context             전방 시야 가정, RAG 미사용, ACS 미연결
```

이벤트 변환 규칙:

| 이벤트 | 발생 조건 |
|---|---|
| 사람 출현 | 검증된 사람 객체가 있음 |
| 사람·운반장비 동시 존재 | 사람과 팔레트잭·포크리프트·AMR·카트·일반 운반장비가 함께 있음 |
| 시야 저하 | visibility=limited이며 근거가 있음 |
| 이동경로 차단 의심 | 명시적 전방 시야 가정, path=blocked_suspected, 근거가 있음 |
| 이동경로 확인 불가 | 명시적 전방 시야 가정, path=unavailable, 근거가 있음 |

고정 설비·선반·팔레트만으로 운반장비 공존 이벤트를 만들지 않는다. 시야 저하만으로
경로 이벤트를 만들지도 않는다. 경로 이벤트의 `request_operator_review`는 운영자
확인 제안 정보일 뿐 알림 전송·정지·수동 전환을 실행하지 않는다. `ai_events=[]`라도
미판정 항목이 있을 수 있으므로 `analysis_status`와 `event_assessments`를 함께 읽는다.

원본 `response`, 추론 `success`를 보존하고 `inference_success`, `semantic_success`,
`pipeline_success`를 별도로 저장한다. 깨진 JSON·중복 키·잘못된 범주·미존재 관계 ID·
사람 상태 충돌·근거 누락·생성 상한 종료는 명시적인 실패다. 전체 코드 블록과
비어 있는 think 태그만 제거할 수 있으며 내용 보수나 모델 자동 재호출은 하지 않는다.
실패 시 객체·이벤트 값은 빈 배열이 아닌 `null`로 저장한다. Batch는 다음 이미지를
계속 처리하고, 하나라도 전체 처리 실패가 있으면 종료 코드 1을 반환한다.

JSON에는 원본과 구조화 결과가 함께 있고, CSV의 `structured_result`는 JSON 문자열이다.
기존 `success_count`는 추론 성공 개수로 유지하며 시멘틱 성공·실패 개수를 추가한다.
`vlm_latency_ms`는 이미지 읽기·전처리부터 응답 수신까지, `postprocess_latency_ms`는
해시 확인·파싱·검증·이벤트 변환, `pipeline_latency_ms`/`latency_ms`는 두 값의 합이다.
모델 로딩·결과 저장 시간과 아직 구현하지 않은 RAG·통신·영상 주기는 포함하지 않는다.
`--semantic`이 없으면 기존 Prompt 및 생성 상한 128을 유지한다. 구조화 기본 상한은
384이며 위 재현 명령은 실험 조건을 명확히 하기 위해 512를 지정한다.


## 아직 구현하지 않은 기능

- VILA
- RAG Vision
- Fine-tuning 및 LoRA
- YOLO Detection 결과 입력
- 최종 외부 Output Schema 및 ACS용 AI Event 인터페이스
- IPC 영상 수신·상시 주기 실행
- ACS·AMR 통신
- VLM 호출 Trigger
- 위험·Safety 판단 및 주행 제어

## 프로젝트 구조

```text
vlm/
├── data/
│   └── images/                 # Batch 평가 이미지
├── evaluation/
│   ├── run_benchmark.py        # PyTorch Batch 및 공통 JSON/CSV 저장
│   ├── run_gguf_benchmark.py   # 추가 후보의 GGUF 단일/Batch 평가
│   ├── summarize_benchmark.py # 원본 JSON의 Latency·종료 상태 요약
│   ├── evaluate_results.py    # 주석 한계를 유지한 개발용 결과 비교
│   └── test_semantic.py       # GPU 없는 검증·이벤트 변환 회귀 테스트
├── models/                    # 젯슨의 모델 캐시·llama.cpp 런타임
├── results/
│   ├── qwen/
│   └── smolvlm/
├── scripts/
│   ├── run_vlm.py              # 단일 이미지 추론
│   ├── run_test.sh             # 기존 Qwen 샘플 테스트
│   ├── run_interactive.sh      # 반복 입력 테스트
│   └── setup.sh                # Python 환경 설치
├── src/
│   ├── check_env.py            # CUDA 및 패키지 확인
│   ├── inference.py            # 모델 로딩, 추론, Latency 및 결과 처리
│   └── semantic.py             # 공통 Prompt·JSON 검증·내부 이벤트 변환
├── requirements.txt
└── README.md
```

## 개발환경

현재 확인한 J4012 환경은 다음과 같다.

```text
Ubuntu 20.04.6 LTS
L4T R35.5.0 / JetPack 5.1.3
Python 3.8.10
CUDA 11.4
NVIDIA Jetson용 PyTorch 2.1.0
Transformers 4.46.3
현재 전력 모드: 25W (2026-10-06 변경, 모드 3)
```

지원 모델:

```text
qwen    : Qwen/Qwen2-VL-2B-Instruct
smolvlm : HuggingFaceTB/SmolVLM-Instruct
smolvlm500m : HuggingFaceTB/SmolVLM-500M-Instruct
```

## 설치 방법

프로젝트 폴더로 이동한 뒤 설치 스크립트를 실행한다.

```bash
cd /home/hana/Desktop/vlm
chmod +x scripts/*.sh
./scripts/setup.sh
```

설치 후 CUDA 인식 상태를 확인한다.

```bash
.venv/bin/python src/check_env.py
```

기존 가상환경이 이미 구성되어 있으면 필요한 Python 패키지만 확인한다.

```bash
.venv/bin/python -m pip install -r requirements.txt
```

## 모델 준비 방법

모델 파일은 각 모델을 처음 실행할 때 Hugging Face에서 자동으로 다운로드된다.
기본 저장 위치는 다음과 같다.

```text
models/huggingface/
```

Qwen은 약 4GB 이상의 모델 파일이 필요하다. SmolVLM도 첫 실행 시 모델 파일을
다운로드하므로 인터넷 연결과 충분한 저장공간이 필요하다. 모델 용량과 실행 성능은
실제 다운로드·실행 결과만 기록한다.

두 모델은 동시에 GPU에 올리지 않는다. 한 모델의 실행이 끝난 뒤 다른 모델을
실행해야 J4012 메모리 부족 가능성을 줄일 수 있다.

## 공통 Prompt

두 후보 모델은 기본적으로 다음 영어 Prompt를 동일하게 사용한다.

```text
You analyze scenes in an AMR logistics environment.
Use only information directly visible in the image.
Do not guess objects or situations that are not visible.

Report:
1. The main visible objects.
2. Their positions or relationships.
3. A brief description of the scene.
```

한국어 Prompt는 모델별 언어 성능 차이로 비교 결과가 크게 달라질 수 있어 기본값으로
사용하지 않는다. 다른 Prompt가 필요하면 모든 모델 실행에 동일한 `--prompt` 값을
전달한다.

## 단일 이미지 테스트

평가 이미지를 준비한다.

```bash
mkdir -p data/images
cp samples/1.jpeg data/images/test.jpeg
```

Qwen 실행:

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python scripts/run_vlm.py \
  --model qwen \
  --image data/images/test.jpeg
```

SmolVLM 실행:

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python scripts/run_vlm.py \
  --model smolvlm \
  --image data/images/test.jpeg
```

직접 Prompt를 지정할 수도 있다.

```bash
.venv/bin/python scripts/run_vlm.py \
  --model qwen \
  --image data/images/test.jpeg \
  --prompt "Describe only the objects that are clearly visible."
```

단일 이미지 결과는 다음 위치에 저장된다.

```text
results/qwen/single_result.json
results/smolvlm/single_result.json
```

## 반복 이미지 테스트

기존 대화형 실행 방식도 유지한다. 모델은 한 번만 로드된다.

```bash
./scripts/run_interactive.sh --model qwen
```

SmolVLM 반복 실행:

```bash
./scripts/run_interactive.sh --model smolvlm
```

실행 후 이미지 경로를 입력하며 `q`를 입력하면 종료한다.

## Batch Benchmark 실행

`data/images/`에 비교할 이미지를 넣는다.

```text
data/images/
├── 000001.jpg
├── 000002.jpg
└── 000003.jpg
```

Qwen Batch Benchmark:

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python evaluation/run_benchmark.py \
  --model qwen \
  --dataset data/
```

SmolVLM Batch Benchmark:

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python evaluation/run_benchmark.py \
  --model smolvlm \
  --dataset data/
```

Batch 실행 시 모델은 한 번만 로드되고 이미지가 이름순으로 처리된다. 이미지 한 장에서
오류가 발생해도 해당 오류를 기록한 뒤 다음 이미지를 계속 처리한다.


## 기록 당시 알려진 제한사항

- Qwen과 SmolVLM은 영어 Prompt에서 상대적으로 안정적이다.
- Latency와 CUDA 메모리는 실행 당시 J4012 상태에 따라 달라질 수 있다.
- 다른 프로그램이 GPU·RAM을 점유하면 모델 로딩이 `Killed`되거나 CUDA OOM이 발생할 수 있다.
- 두 모델을 공정하게 비교할 때는 동일한 이미지, Prompt, 최대 생성 Token 수를 사용해야 한다.
- 정확도와 Hallucination 평가는 Ground Truth 및 평가 기준이 확정된 이후 수행한다.
- VILA, RAG, Fine-tuning, 외부 AI Event 인터페이스와 통신 기능은 아직 구현하지 않았다.
