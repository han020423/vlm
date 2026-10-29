# 정수ENC AMR VLM 개발 작업 지시서

## 1. 프로젝트 목표

AMR 카메라 영상의 장면 정보를 VLM(Vision-Language Model)으로 보조 해석하고, 결과를 구조화하여 최종적으로 AI Event 형태로 ACS-AMR Interface와 연동할 수 있는 VLM 모듈을 개발한다.

전체 목표 흐름은 다음과 같다.

```text
AMR Camera
    │
    ├── Vision AI / YOLO
    │
    └── Image
          │
          ▼
        VLM
          │
          ▼
 Structured Result
          │
          ▼
      AI Event
          │
          ▼
 ACS-AMR Interface
          │
          ▼
         ACS
```

현재 VLM은 객체탐지를 대체하는 기능이 아니다.

역할은 다음과 같이 구분한다.

```text
YOLO
→ 영상에서 객체의 종류와 위치 탐지

VLM
→ 객체탐지만으로 표현하기 어려운 장면·문맥 정보를 보조적으로 해석
```

현재 개발계획상 VLM은 후보 모델 비교, J4012 적용, 추론 성능·Latency 검증, 결과 구조화 및 AI Event 변환·연동 대상으로 본다.

---

## 2. 중요 원칙

다음 사항은 임의로 결정하거나 구현하지 않는다.

### 아직 확정되지 않은 사항

- VLM 상시 실행 여부
- VLM 호출 Trigger
- VLM Input Schema
- Image only인지 Image + YOLO Detection 결과인지
- 최종 Output Schema
- AI Event 세부 필드
- RAG Vision 적용 여부
- RAG Vision DB 구조
- VLM Fine-tuning 필요 여부

위 사항은 사수와 협의 후 확정한다.

현재 단계에서는 확장 가능한 구조만 고려하고, 구체적인 업무 규칙은 하드코딩하지 않는다.

---

## 3. 현재 VLM 후보

우선 다음 세 계열을 Baseline 후보로 검토한다.

1. Qwen 계열 VLM
2. VILA
3. SmolVLM

목표는 공개 벤치마크에서 가장 높은 모델을 찾는 것이 아니라, 실제 AMR 영상과 J4012 환경에서 가장 적합한 모델을 선정하는 것이다.

---

## 4. 1단계 - VLM 실행환경 구성

우선 후보 모델을 독립적으로 실행할 수 있는 환경을 구성한다.

초기 목표:

```text
input image
     +
prompt
     ↓
VLM inference
     ↓
text result
```

최소 기능:

- 모델 로딩
- 이미지 입력
- Prompt 입력
- 추론
- 결과 출력
- 추론시간 측정
- 오류 처리
- 반복 실행

각 모델별 코드는 가능한 한 동일한 방식으로 호출할 수 있도록 구성하되, 현재 단계에서 불필요한 추상화 계층을 만들지 않는다.

필요성이 명확할 경우에만 공통 인터페이스를 사용한다.

예시:

```python
class VLMBackend:
    def load(self):
        pass

    def infer(self, image, prompt):
        pass

    def close(self):
        pass
```

모델별 구현 예시:

```text
QwenBackend
VILABackend
SmolVLMBackend
```

---

## 5. 2단계 - Baseline 평가 데이터 구축

초기에는 실제 AMR 또는 물류 환경 영상에서 약 100~200장을 선정한다.

처음부터 대규모 학습 데이터셋을 만들지 않는다.

예시 구조:

```text
dataset/
├── images/
│   ├── 000001.jpg
│   ├── 000002.jpg
│   └── ...
├── annotations/
│   └── ground_truth.json
└── README.md
```

평가용 Ground Truth 예시:

```json
{
  "image": "000001.jpg",
  "objects": [
    "person",
    "pallet"
  ],
  "summary": "전방에 팔레트가 있고 우측에 작업자가 확인됨"
}
```

위 구조는 평가용 예시일 뿐이며 최종 AI Event Schema로 간주하지 않는다.

---

## 6. 평가 데이터 구성

평가 데이터는 다양한 장면을 포함한다.

### 정상 장면
- 빈 통로
- 정상 적재 팔레트
- 선반
- 일반적인 물류 공간

### 객체 포함 장면
- 사람
- 팔레트
- 카트
- 이동장비
- 기타 물류 객체

### 복잡한 장면
- 사람 + 팔레트
- 여러 객체 중첩
- 부분 가림
- 객체 간 위치관계가 필요한 장면

### 어려운 장면
- 어두운 영상
- 역광
- Motion Blur
- 객체 일부만 보이는 상황
- 판단하기 어려운 이미지

확인할 수 없는 상황에서 모델이 추측하는지도 반드시 테스트한다.

---

## 7. 3단계 - 공통 Prompt 작성

모든 후보 모델을 같은 조건으로 비교하기 위해 동일한 Prompt를 사용한다.

초기 예시:

```text
당신은 AMR 물류환경의 장면을 분석한다.

입력된 이미지에서 실제로 확인 가능한 정보만 사용한다.
보이지 않는 객체나 상황은 추측하지 않는다.

다음 정보를 출력한다.

1. 화면에서 확인되는 주요 객체
2. 객체의 위치 또는 관계
3. 장면에 대한 간단한 설명
```

초기에는 자연어 출력으로 평가해도 된다.

후속 단계에서 Output Schema가 확정되면 JSON 또는 구조화된 출력으로 변경한다.

---

## 8. 4단계 - Baseline 모델 비교

동일한 이미지와 Prompt를 각 VLM에 입력하고 결과를 저장한다.

결과 구조 예시:

```text
results/
├── qwen/
├── vila/
└── smolvlm/
```

각 이미지별로 다음 정보를 기록한다.

```json
{
  "image": "000001.jpg",
  "model": "qwen",
  "response": "...",
  "latency_ms": 1234,
  "success": true
}
```

---

## 9. 평가 항목

### 9.1 장면 해석 정확도
실제 이미지 내용과 VLM 설명이 일치하는지 확인한다.

### 9.2 객체 오류
- 존재하는 객체 누락
- 객체 종류 오인식

### 9.3 Hallucination
영상에 없는 객체나 상황을 생성하는지 확인한다.

예시:

```text
실제:
작업자 없음

VLM:
작업자가 팔레트 옆에 있음
```

이 경우 Hallucination으로 기록한다.

### 9.4 출력 안정성
동일한 입력을 여러 번 넣었을 때 결과가 지나치게 달라지는지 확인한다.

### 9.5 Latency
최소 다음 시간을 측정한다.

```text
request start
→ inference start
→ inference end
→ result return
```

가능하면 다음도 구분한다.

```text
전처리
추론
후처리
전체 Latency
```

### 9.6 메모리
J4012 실행 기준으로 RAM / GPU Memory 사용량을 기록한다.

---

## 10. 결과 비교표 생성

평가 후 다음과 같은 비교표를 생성할 수 있도록 한다.

```text
Model        Accuracy   Hallucination   Avg Latency   Memory
Qwen         -          -               -             -
VILA         -          -               -             -
SmolVLM      -          -               -             -
```

수치는 실제 측정값만 사용한다.

임의 성능값을 코드나 문서에 넣지 않는다.

---

## 11. Image only vs Image + YOLO 실험 구조

최종 Input 구조는 아직 확정되지 않았다.

따라서 두 방식을 쉽게 비교할 수 있도록 설계한다.

### Mode A

```text
Image
 ↓
VLM
```

### Mode B

```text
Image
 +
YOLO Detection Result
 ↓
VLM
```

예시 Detection Context:

```json
{
  "detections": [
    {
      "class": "person",
      "confidence": 0.93,
      "bbox": [100, 120, 300, 500]
    },
    {
      "class": "pallet",
      "confidence": 0.91,
      "bbox": [350, 250, 600, 550]
    }
  ]
}
```

실제 Detection Schema는 기존 Vision AI 인터페이스와 협의하여 결정한다.

현재 단계에서는 구현을 강제하지 않는다.

---

## 12. TOP800B-J4012 구조

### TOP800B

```text
Camera / Vision AI 결과 수집
        ↓
VLM 호출조건 확인
        ↓
VLM Request 생성
        ↓
J4012 전달
        ↓
Result 수신
```

### J4012

```text
Request 수신
     ↓
Image preprocessing
     ↓
VLM inference
     ↓
Result 생성
     ↓
TOP800B 반환
```

초기 PoC에서는 ROS2나 전체 시스템에 바로 통합하지 않는다.

먼저 간단한 Ethernet 기반 요청/응답 구조로 검증한다.

구체적인 통신 프로토콜은 기존 프로젝트 Interface를 확인한 뒤 결정한다.

---

## 13. 통신 모듈 요구사항

향후 최소한 다음 상황을 처리할 수 있도록 설계한다.

- 정상 요청
- 모델 추론 실패
- 잘못된 이미지
- Timeout
- 모델 미로드
- J4012 통신 단절

내부 테스트용 예시:

```json
{
  "success": false,
  "error": "VLM_TIMEOUT"
}
```

최종 외부 Interface Schema와 혼동하지 않도록 내부 테스트용임을 명시한다.

---

## 14. Fine-tuning 판단 기준

현재 단계에서 바로 LoRA/Fine-tuning을 구현하지 않는다.

먼저 Baseline 결과를 분석한다.

### Prompt 개선으로 해결 가능한 경우
- 장면은 잘 이해하지만 출력 형식을 자주 어김
- 불필요한 설명이 많음

→ Prompt 수정 우선

### YOLO 연계가 적절한 경우
- 작은 객체 누락
- 물류 객체 식별 오류

→ Image + YOLO Detection 결과 입력 비교

### Fine-tuning을 검토할 경우
- 물류 환경을 반복적으로 잘못 해석
- 특정 물류 객체나 장면 관계를 지속적으로 오해
- 도메인 차이로 성능 저하가 큼

이 경우에만 LoRA/QLoRA를 후속 단계로 추가한다.

---

## 15. Fine-tuning을 고려한 데이터 구조

향후 학습 데이터는 다음 형태를 사용할 가능성이 있다.

```text
image
+
instruction
+
answer
```

예시:

```json
{
  "image": "warehouse_001.jpg",
  "instruction": "AMR 전방 장면을 분석하라.",
  "answer": {
    "objects": [
      "person",
      "pallet"
    ],
    "summary": "전방에 팔레트가 있고 우측에 작업자가 있음"
  }
}
```

평가 데이터 구조는 추후 SFT 데이터로 변환하기 어렵지 않게 설계한다.

---

## 16. RAG Vision

RAG Vision은 아직 요구사항이 확정되지 않았다.

따라서 현재 구현하지 않는다.

확인할 내용:

1. 이미지 기반 유사 객체 검색인지
2. 이미지 + 객체 설명을 함께 저장하는지
3. 모든 VLM 요청에 RAG를 사용하는지
4. 특정 조건에서만 검색하는지
5. 검색 결과를 VLM Prompt에 넣는 구조인지

향후 적용할 수 있도록 VLM Backend와 Retrieval 모듈은 강하게 결합하지 않는다.

RAG가 확정될 경우에만 `retrieval/` 모듈을 추가한다.

---

## 17. VLM 출력 구조

최종 Output Schema는 아직 확정되지 않았다.

현재 코드에서는 다음 단계를 구분한다.

```text
Raw VLM Output
       ↓
VLM Result Parser
       ↓
Structured Result
       ↓
AI Event Converter
       ↓
AI Event
```

VLM Backend 내부에서 바로 AI Event를 생성하지 않는다.

다음 모듈을 분리한다.

- VLM inference
- Result parsing
- AI Event conversion
- ACS-AMR communication

---

## 18. AI Event 연동

최종 목표:

```text
Vision AI / VLM
      ↓
Structured Result
      ↓
AI Event
      ↓
ACS-AMR Interface
      ↓
ACS
```

AI Event 세부 필드는 기존 Interface 정의가 확정된 이후 구현한다.

임의 필드를 확정하지 않는다.

---

## 19. 프로젝트 구조 원칙

프로젝트 구조는 **필요 이상으로 복잡하게 만들지 않는다.**

기존 프로젝트가 존재하는 경우 반드시 먼저 현재 폴더 구조와 코드 흐름을 확인하고, 기존 구조를 최대한 유지한 상태에서 필요한 파일만 추가한다.

새로운 폴더나 추상화 계층을 만드는 것보다 기존 파일에 자연스럽게 기능을 추가하는 것이 더 단순한 경우에는 기존 구조를 우선한다.

초기 권장 구조는 참고용이며 강제사항이 아니다.

```text
vlm_project/
│
├── configs/
│   └── config.yaml
│
├── vlm/
│   ├── base.py
│   ├── qwen_backend.py
│   ├── vila_backend.py
│   └── smolvlm_backend.py
│
├── evaluation/
│   ├── run_benchmark.py
│   ├── metrics.py
│   └── evaluate_results.py
│
├── interface/
│   ├── client.py
│   └── server.py
│
├── pipeline/
│   ├── vlm_pipeline.py
│   ├── result_parser.py
│   └── ai_event_converter.py
│
├── data/
│   ├── images/
│   └── annotations/
│
├── results/
│
├── scripts/
│   └── run_vlm.py
│
├── requirements.txt
└── README.md
```

RAG가 확정될 경우에만 `retrieval/`을 추가한다.

Fine-tuning이 결정될 경우에만 `training/`을 추가한다.

처음부터 사용하지 않는 폴더, Wrapper, Adapter, Manager, Factory, Base Class 등을 미리 만들지 않는다.

---

## 20. 코드 작성 및 주석 규칙

### 20.1 기본 작성 규칙

- Python을 사용한다.
- 모든 주석과 문서화는 기본적으로 **한글**로 작성한다.
- 처음 보는 개발자가 코드를 읽어도 전체 처리 흐름을 이해할 수 있도록 작성한다.
- 코드 자체로 충분히 알 수 있는 문법을 그대로 설명하는 주석은 작성하지 않는다.
- 주석은 **무엇을 하는지보다 왜 이 처리가 필요한지**를 설명하는 데 중점을 둔다.
- 중요한 데이터 흐름, 예외 처리 이유, 시스템 제약사항은 주석으로 남긴다.
- 실제 측정하지 않은 성능값이나 임의의 결과를 작성하지 않는다.
- 확정되지 않은 요구사항을 코드로 가정하거나 하드코딩하지 않는다.
- 기존 코드가 있을 경우 기존 네이밍, 스타일, 실행 흐름을 우선적으로 따른다.

### 20.2 피해야 할 주석

단순히 코드를 한국어로 번역하는 식의 주석은 작성하지 않는다.

잘못된 예시:

```python
# count를 1 증가시킨다.
count += 1

# 이미지를 연다.
image = Image.open(image_path)

# 함수를 호출한다.
result = model.generate(inputs)
```

위와 같은 주석은 코드를 읽으면 바로 알 수 있으므로 불필요하다.

### 20.3 권장 주석

처리 이유와 시스템 맥락을 설명한다.

```python
# 후보 모델 간 비교 조건을 동일하게 유지하기 위해
# 모든 입력 이미지는 같은 크기와 전처리 방식으로 변환한다.
image = preprocess_image(image)
```

```python
# 모델별 응답 형식이 다를 수 있으므로 원본 응답은 그대로 저장한다.
# 후속 평가 단계에서 동일한 기준으로 파싱하기 위함이다.
raw_response = backend.infer(image, prompt)
```

```python
# Timeout은 모델 오류와 통신 지연을 구분할 수 있도록 별도 상태로 기록한다.
# 추후 J4012 통합 시 장애 원인 분석에 사용한다.
except TimeoutError:
    ...
```

### 20.4 함수 Docstring 규칙

주요 함수와 클래스에는 한글 Docstring을 작성한다.

Docstring에는 필요한 경우 다음 정보를 포함한다.

- 함수의 역할
- 입력값
- 반환값
- 예외 상황
- 중요한 전제조건

예시:

```python
def run_inference(image, prompt):
    """
    입력 이미지와 프롬프트를 VLM에 전달하고 원본 추론 결과를 반환한다.

    모델별 응답 형식 차이를 보존하기 위해 이 함수에서는 별도 파싱을 수행하지 않는다.
    구조화 처리는 후속 Result Parser에서 담당한다.

    Args:
        image: 전처리가 완료된 입력 이미지.
        prompt: VLM에 전달할 장면 분석 프롬프트.

    Returns:
        모델이 생성한 원본 응답 문자열.

    Raises:
        RuntimeError: 모델이 로드되지 않았거나 추론 중 오류가 발생한 경우.
    """
```

모든 짧은 내부 함수에 형식적인 Docstring을 강제로 붙이지 않는다.

함수 이름과 코드만으로 역할이 충분히 명확한 경우 불필요한 문서화를 추가하지 않는다.

### 20.5 파일 상단 설명

주요 실행 파일이나 핵심 모듈에는 파일 목적을 알 수 있는 짧은 한글 설명을 작성한다.

```python
"""
Qwen 계열 VLM의 단일 이미지 추론과 Baseline 평가에 사용하는 모듈.

이 파일은 모델 추론만 담당하며,
AI Event 변환이나 ACS 연동 로직은 포함하지 않는다.
"""
```

파일 설명은 길게 작성하지 않는다.

### 20.6 복잡한 처리 흐름 설명

다음과 같은 부분에는 주석을 적극적으로 작성한다.

- 모델 입력 전처리
- 서로 다른 모델의 입력 형식 차이를 맞추는 부분
- Latency 측정 구간
- Timeout 및 예외 처리
- 결과 저장 형식
- 이미지와 YOLO Context를 함께 사용하는 부분
- J4012 통신 처리
- AI Event 변환 경계
- 모델 양자화/로딩 관련 제약
- 하드웨어 의존 코드

특히 **왜 해당 방식으로 구현했는지**가 이후 개발자가 이해하기 어려운 부분을 우선 설명한다.

### 20.7 TODO 사용 규칙

확정되지 않은 요구사항을 임의 구현하지 않고 `TODO`로 명확하게 남긴다.

```python
# TODO: VLM 호출 조건은 사수 협의 후 확정한다.
# 현재 Phase 1에서는 수동 호출만 지원한다.
```

```python
# TODO: 최종 AI Event Schema 확정 후 변환 로직을 구현한다.
```

단, 구현할 의도가 없는 기능까지 TODO로 남발하지 않는다.

### 20.8 로그 메시지

실행 로그는 개발자가 현재 상태를 파악할 수 있도록 명확하게 작성한다.

```text
[INFO] Qwen 모델 로딩 시작
[INFO] 모델 로딩 완료: 8.2 s
[INFO] 이미지 추론 시작: 000001.jpg
[INFO] 추론 완료: 1240 ms
[ERROR] VLM 추론 실패: CUDA out of memory
```

디버깅용 `print()`를 여러 곳에 흩어놓지 않는다.

가능하면 Python `logging`을 사용한다.

### 20.9 설정값 관리

다음 값은 코드에 여러 번 하드코딩하지 않는다.

- 모델 경로
- 모델명
- Prompt
- 입력 이미지 경로
- 출력 경로
- Timeout
- Device
- Quantization 옵션
- 최대 생성 Token 수

현재 프로젝트 규모에서 별도 설정 파일이 과도하면 CLI Argument 또는 한 곳의 설정 코드로 관리해도 된다.

단순한 프로젝트에 불필요한 설정 시스템을 추가하지 않는다.

### 20.10 예외 처리 규칙

예외를 무조건 `except Exception:`으로 묶어서 숨기지 않는다.

가능한 경우 오류 종류를 구분한다.

예:
- 파일 없음
- 이미지 로딩 실패
- 모델 로딩 실패
- CUDA OOM
- Timeout
- 잘못된 모델명
- 통신 실패

오류를 잡은 뒤 아무 처리 없이 넘어가지 않는다.

사용자가 원인을 알 수 있는 로그를 남긴다.

### 20.11 기존 코드 보존 원칙

기존 프로젝트에 코드가 이미 존재하는 경우:

1. 먼저 전체 구조와 실행 흐름을 확인한다.
2. 기존 파일을 무조건 새 구조로 재작성하지 않는다.
3. 기존 코드와 새 코드가 중복되지 않게 한다.
4. 동작 중인 기존 기능을 불필요하게 수정하지 않는다.
5. 필요한 변경 범위를 최소화한다.
6. 수정한 파일과 수정 이유를 작업 완료 후 정리한다.

리팩터링 자체가 목적이 아니다.

### 20.12 README 문서화 규칙

README는 한글로 작성하며 최소한 다음 내용을 포함한다.

- 프로젝트 목적
- 현재 구현 범위
- 아직 구현하지 않은 기능
- 개발환경
- 설치 방법
- 모델 준비 방법
- 단일 이미지 실행 방법
- Batch Benchmark 실행 방법
- 결과 파일 위치 및 형식
- 알려진 제한사항

명령어는 그대로 복사해서 실행할 수 있게 작성한다.

---

## 21. 우선 개발 순서

한 번에 전체 시스템을 구현하지 않는다.

```text
Step 1
후보 모델 실행환경 확인

Step 2
단일 이미지 VLM 추론 코드 구현

Step 3
필요한 범위에서만 공통 호출 구조 구성

Step 4
여러 이미지 Batch Benchmark 구현

Step 5
Latency / 결과 저장 기능 구현

Step 6
Baseline 비교 결과 생성

Step 7
Image only / YOLO Context 입력을 지원할 수 있도록 구조 준비

Step 8
TOP800B-J4012 통신 PoC

Step 9
Output Schema 확정 후 Result Parser 구현

Step 10
AI Event Schema 확정 후 Converter 구현

Step 11
필요성이 확인될 경우 Fine-tuning 추가

Step 12
RAG Vision 요구사항 확정 시에만 Retrieval 추가
```

---

## 22. 지금 당장 구현할 범위 - Phase 1

우선 Phase 1만 구현한다.

### 목표

후보 VLM을 같은 AMR 이미지와 Prompt에서 비교할 수 있는 Baseline 평가 환경 구축.

### 필수 기능

- 이미지 입력
- Prompt 입력
- VLM 추론
- 모델 선택 가능
- 응답 저장
- 추론 Latency 측정
- 오류 기록
- 여러 이미지 일괄 평가
- JSON/CSV 결과 저장

### 아직 구현하지 않을 것

- Fine-tuning
- LoRA
- RAG Vision
- 최종 AI Event Schema
- 실제 ACS 연동
- VLM 호출 Trigger
- 임의의 위험판단 기능
- Safety 판단
- 주행 제어

---

## 23. Phase 1 완료 기준

단일 이미지 실행:

```bash
python scripts/run_vlm.py \
    --model qwen \
    --image data/images/test.jpg
```

예시 출력:

```text
Model: Qwen
Result: ...
Inference latency: xxxx ms
```

Batch 평가:

```bash
python evaluation/run_benchmark.py \
    --model qwen \
    --dataset data/
```

예시 결과:

```text
results/
└── qwen/
    ├── predictions.json
    └── benchmark.csv
```

최종적으로 Qwen / VILA / SmolVLM을 동일 조건으로 비교할 수 있는 상태를 1차 완료 기준으로 한다.

---

## 24. Codex 작업 진행 방식

Codex는 바로 구현을 시작하지 않는다.

먼저 다음 내용을 확인하고 보고한다.

1. 현재 프로젝트 폴더 구조
2. 기존 VLM/AI 관련 코드 존재 여부
3. 기존 실행환경 및 의존성
4. Phase 1 구현에 필요한 파일 목록
5. 새로 만들 파일과 수정할 기존 파일
6. 구현 순서
7. 설치가 필요한 패키지
8. J4012 또는 현재 개발 PC에서 확인이 필요한 환경 정보

이 분석 결과를 먼저 제시한 후 사용자 확인을 받고 구현한다.

환경정보가 불명확한 경우 임의로 가정하지 말고 질문한다.
