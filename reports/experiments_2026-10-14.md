# 소형 VLM 속도 비교와 과거 실측 회수

작성일: 2026-10-14. 요청 모델은 Qwen3.5-0.8B, SmolVLM-256M-Instruct, SmolVLM-500M-Instruct다.
속도 우선 후보 선별이며 운영 기본 모델·프롬프트는 변경하지 않는다. Word 보고서는 편집하지 않는다.

후속 Qwen3.5-0.8B INT4 AWQ 비교 300건을 마지막 절에 추가했다. FP16 재측정 평균 0.653초 대비 AWQ는 0.634초로 약 2.9% 빨랐지만 세 상태 판정은 악화됐다. 기존 600건 원본은 그대로 보존한다.

LFM2.5-VL-450M Q4_0 후속 비교 300건도 추가했다. 공통 조건 평균 0.730초, 시각 토큰 범위 축소 조건 0.688초이며 0.5초 미만은 없었다. 사람·장비 누락과 차단 미검출로 운영 기본값은 유지한다.

## 결과 요약

요청 모델 세 개와 기존 Qwen3-VL-2B AWQ 비교 기준을 같은 50장 × 3회씩, 총 600건 GPU 실행했다.
모두 응답/파싱 성공했으며 원본 JSON/CSV를 보존했다. 성공은 내용 정답과 다르다.
이번 조건에서는 Qwen3.5-0.8B가 평균 0.654초로 가장 빨랐지만 기존 AWQ의 0.699초보다 약 45ms만 빠르고 판정 품질은 더 낮았다.
SmolVLM-256M/500M은 평균 1.578/1.829초이며 300건 모두 1초를 초과했다.
운영 기본값은 변경하지 않는다. 기존 AWQ와 Qwen3.5를 속도 비교 기준으로 남기되, 현재 출력으로 운영 채택하거나 RAG 포함 목표 달성을 선언하지 않는다.

## 공통 입력·출력과 측정 범위

- Jetson J4012 / Orin NX 16GB, 40W mode 4. 40W는 전력 모드 이름이지 실측 소비전력이 아니다.
- JetPack 7.2, L4T 39.2.0, Ubuntu 24.04.4, CUDA 13.2.78, TensorRT 10.16.2.10, Edge-LLM 0.11.0.
- 사용자 검토가 반영된 `data/evaluation50/manifest.json`의 같은 50장과 `annotations_draft.json` 사용.
- 원본을 수정하지 않고 전체 장면의 긴 변을 최대 512px로 줄인 RGB PNG를 메모리에서 생성한다. 종횡비를 유지하며 크롭하지 않는다.
- 동일한 이미지 바이트와 영어 프롬프트를 전달한다. 토크나이저와 모델별 시각 처리기가 달라 실제 입력 토큰 수까지 동일하지는 않다.
- 사람·운반장비·영상상 경로 막힘의 세 상태만 출력한다. 시야/밝기 필드는 없다.
- 출력은 `p=present;e=present;r=blocked_suspected` 형태다. `unknown`과 경로 `unavailable`도 허용한다.
- 출력 문법은 허용 상태와 필드 순서만 제한한다. 이미지별 정답을 강제하거나 추론 입력에 정답 주석을 넣지 않는다.
- 배치 크기 1, temperature 0, seed 1, 생성 상한 128, 이미지 토큰 상한 768. 상한은 실제 생성량/실제 시각 토큰 수와 다르다.
- 매 회차 새 프로세스에서 모델을 한 번 로드하고 고유한 50장을 한 장씩 처리한다. 요청별 문맥 재사용을 끄며 첫 요청도 포함한다.
- 모델 다운로드·컴파일·TensorRT 엔진 생성·모델 로딩·결과 파일 저장은 지연에서 제외한다.
- 측정 범위는 이미지 읽기/축소/PNG/Base64 + GPU 추론 요청 + 시멘틱 파싱/검증 + 기존 내부 AI Event 변환이다.
- RAG 검색·참고 이미지/텍스트 입력·객체탐지·IPC 수신·ACS 전송·실제 카메라는 이번 측정에 없다.
- 따라서 이번 1초 이내 응답은 전체 요구사항인 RAG+VLM 1초 이내의 완료를 뜻하지 않는다.

전체 50장의 상태 일치는 개발용 주석과의 일치이지 현장 안전 정확도가 아니다. unknown 정답의 일치와 모델 unknown 미판정을 구분한다.
경로 정답은 clear 40장, blocked_suspected 6장, unavailable 2장, unknown 2장이다. 항상 clear를 답해도 40/50이므로 전체 일치만으로 판단하지 않는다.

## 공통 프롬프트 전문

```text
Observe this warehouse image. Return ONLY three key=value pairs separated by semicolons, in order: p=people; e=equipment; r=path. Use the original state words as values. No spaces, JSON, arrays, reason or explanation. Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.
people: present if a person is clearly visible; not_observed if none is seen in readable regions; unknown if important regions cannot be assessed.
equipment: present if transport equipment (pallet jack, forklift, AMR, cart or other transport vehicle) is visible; not_observed if none is seen in readable regions; unknown if its presence cannot be assessed. Fixed racks/machines, boxes and pallets alone are not transport equipment.
path: assess whether the visible onward travel space is blocked. blocked_suspected if identifiable people, equipment or cargo visibly obstruct the travel space and no open continuation can be identified; clear if an open onward route is visibly identifiable; unavailable if blur, darkness or occlusion prevents route assessment without enough evidence to identify a blocking object; unknown if no travel space is identifiable or evidence is insufficient. An object beside the route or its presence alone does not imply blockage. Assess visible obstruction only, not physical traversability, safety or a motion command.
```

새 정의를 만들지 않고 기존 `output_settings(True, "keyed", path_assessment="visible_scene", omit_visibility=True)`를 재사용했다.

## 이번 실측: 모델과 사용 가능한 GPU 실행 조합

50장 × 3회 = 조건별 150건, 출력/파싱 성공 150/150. p95는 nearest-rank, 첫 요청 포함이다.

| 모델·실행 방식 | 평균(초) | p95(초) | 최대(초) | 1초 이내 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B / TensorRT Edge-LLM FP16 | 0.654 | 0.756 | 0.973 | 150/150 |
| SmolVLM-256M-Instruct / CUDA llama.cpp F16 | 1.578 | 1.758 | 1.917 | 0/150 |
| SmolVLM-500M-Instruct / CUDA llama.cpp F16 | 1.829 | 2.020 | 2.143 | 0/150 |
| Qwen3-VL-2B / TensorRT Edge-LLM INT4 AWQ | 0.699 | 0.838 | 0.852 | 150/150 |

Qwen 두 조건은 TensorRT Edge-LLM 네이티브 실행을 확인했고, SmolVLM 두 조건은 CUDA llama.cpp 실행을 확인했다.
SmolVLM의 TensorRT 엔진은 이번에 구현/측정하지 않았다. 모든 입력/프롬프트/출력 정의는 같지만 엔진과 정밀도까지 동일한 비교는 아니다.
따라서 모델 크기만의 순수 비교나 SmolVLM의 최적 가능한 속도라고 해석하지 않는다. 현재 검증한 GPU 실행 조합의 비교다.
Qwen3.5 평균 감소는 기존 AWQ 대비 약 6.4%이며 작은 모델로 바꿔 큰 폭의 개선을 얻었다고 볼 수 없다.

세 회차의 상태 응답은 동일했다. 아래는 회차당 50장 기준 `일치 / 다른 상태 / 모델 unknown 미판정`이다.
unknown 정답과 unknown 출력의 일치는 일치 칸에 포함하며 별도 원본 채점에도 남긴다.

| 모델 | 사람 | 장비 | 경로 | 세 필드 모두 일치 |
| --- | --- | --- | --- | ---: |
| Qwen3.5-0.8B FP16 | 20 / 1 / 29 | 19 / 3 / 28 | 10 / 39 / 1 | 4/50 |
| SmolVLM-256M F16 | 22 / 28 / 0 | 15 / 33 / 2 | 4 / 12 / 34 | 2/50 |
| SmolVLM-500M F16 | 22 / 28 / 0 | 26 / 20 / 4 | 15 / 13 / 22 | 3/50 |
| Qwen3-VL-2B AWQ | 38 / 8 / 4 | 25 / 22 / 3 | 40 / 10 / 0 | 18/50 |

Qwen3.5 사람의 알려진 정답 일치는 15/44, 장비는 13/44다. 사람 unknown 정답 5장과 장비 unknown 정답 6장의 일치를 위 전체 일치와 혼동하지 않는다.
기존 Qwen3-VL AWQ는 사람 알려진 정답 38/44, 장비 24/44 일치다.

| 모델 | 차단 정답 6장 검출 | 차단 정답의 clear 누락 | 차단 정답 미판정 | 열린 정답 40장의 차단 오탐 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B FP16 | 4 | 1 | 1 | 31 |
| SmolVLM-256M F16 | 0 | 0 | 6 | 0 |
| SmolVLM-500M F16 | 0 | 1 | 5 | 4 |
| Qwen3-VL-2B AWQ | 0 | 6 | 0 | 0 |

위 차단 미판정은 unknown/unavailable 합계다. SmolVLM-256M의 차단 6장은 unknown 4·unavailable 2,
500M의 차단 미판정 5장은 unknown 3·unavailable 2였다. unavailable을 clear 누락에 합치거나 정상으로 취급하지 않는다.
기존 AWQ는 50장 경로가 모두 clear다. Qwen3.5는 반대로 열린 장면의 차단 오탐과 사람/장비 미판정이 많다.
SmolVLM-256M은 사람을 50장 모두 not_observed, 500M은 50장 모두 present로 답했다.
256M은 경로가 unknown 36·unavailable 14장이고 clear/blocked_suspected는 한 번도 없었다.
500M은 경로 unknown 24·unavailable 7·clear 14·blocked_suspected 5장이다.
이것은 현재 프롬프트/문법 조건의 판정 편향이며 모델의 모든 사용법에 대한 일반 성능 결론은 아니다.
네 조건 모두 이 결과만으로 AMR 운영에 채택할 수 없다.

Qwen3.5 입력은 430~542토큰, 평균 생성 13.60토큰이었다. 기존 AWQ 입력은 423~535토큰, 평균 생성 13.76토큰이었다.
SmolVLM 두 모델의 입력은 618~750토큰이며 평균 생성은 256M 16.30·500M 14.74토큰이었다.
기존 2026-10-13의 원본 이미지 입력 결과와는 입력 크기가 다르므로 감소량 전부를 모델 변경이나 양자화 효과로 돌리지 않는다.

원본: [실행 명령·소스 보존](../results/small_vlm_speed_20261014/matrix/native_plan.json),
[Qwen3.5 첫 회차](../results/small_vlm_speed_20261014/matrix/qwen35_trt_1/predictions.json),
[Qwen3.5 채점](../results/small_vlm_speed_20261014/matrix/qwen35_trt_1/review.json),
[기존 AWQ 첫 회차](../results/small_vlm_speed_20261014/matrix/qwen3vl2b_awq_trt_1/predictions.json).

전체 [600건 요약](../results/small_vlm_speed_20261014/matrix/summary.json),
[원문·토큰·해시·지연 CSV](../results/small_vlm_speed_20261014/matrix/all_responses.csv),
[입력/소스/GPU 검산](../results/small_vlm_speed_20261014/matrix/verification.json),
[플랫폼 실측](../results/small_vlm_speed_20261014/environment.json),
[SmolVLM 실행 명령](../results/small_vlm_speed_20261014/matrix/gguf_plan.json).

## GPU 동작과 준비 시간 검증

SmolVLM-256M은 31/31층, 500M은 33/33층 GPU offload를 확인했고 두 시각 인코더는 `CLIP using CUDA0 backend`였다.
세 회차 모두 Flash Attention enabled, CPU attention fallback 없음, 요청별 prompt cache 0을 확인했다.
llama.cpp CUDA 소스 리비전은 `091b6a7fc561b78da90a0ed2d524ec995458c657`, SM87 빌드다.
모델과 시각 인코더는 고정 GGUF 리비전의 F16이며 cuBLAS compute F32 설정을 유지했다. CPU의 파일 읽기/문법 처리는 지연에 포함된다.
Qwen 조건은 SM87 Edge-LLM 플러그인·실제 TensorRT 엔진 로드·CUDA 그래프 실행을 로그에서 확인했다.

소형 모델용 HF 캐시/빌드 도구/llama.cpp/엔진 캐시는 기존 것과 분리했다.
첫 CMake 실행의 Ninja 경로 오류와 다음 CUDA 컴파일러 경로 오류는 절대 경로 지정으로 수정했다.
CUDA 빌드 중 TensorRT 측정에 부하가 섞이지 않도록 이번 작업의 빌드 프로세스만 잠시 중지하고 회차 종료 후 재개했다.
완료 객체를 유지한 채 병렬도를 2→4→8로 높였으며 CUDA 빌드를 완성한 뒤 SmolVLM 주 측정을 시작했다.
준비/진단 로그와 단일 이미지 smoke 결과는 원본 보존하되 600건 주 비교에 합치지 않았다.

단위 테스트는 Jetson에서 132개 실행, 19개 건너뜀, 나머지 통과했다. 건너뜀은 해당 환경에서 실행 조건이 없는 테스트이지 GPU 실측 성공 건수가 아니다.
600건 입력/프롬프트/원본 해시/응답 잘림/회차별 소스 보존을 별도로 검산했다.

## 과거 모델 비교: 조건을 섞지 않은 원본 회수

### 2026-10-07: 공통 CUDA GGUF F16, 25W, 12장

재설치 전 JetPack 5, llama.cpp CUDA, cuBLAS F32, 긴 변 512px, 네 상태 최소 JSON, 생성 상한 128.
워밍업은 제외했다. 초기 오류 결과가 아니라 문법 전달/연산 조건을 수정한 `benchmark_f32` 결과다.
여섯 모델 모두 형식 성공 12/12였지만 내용 정확성을 뜻하지 않는다. 12건의 nearest-rank p95는 최대값이다.

| 모델 | 평균(초) | p95(초) |
| --- | ---: | ---: |
| LFM2.5-VL-450M | 2.766 | 2.969 |
| Qwen3.5-0.8B | 5.629 | 5.922 |
| SmolVLM-500M-Instruct | 5.913 | 6.416 |
| Qwen3-VL-2B-Instruct | 8.034 | 8.615 |
| Cosmos-Reason2-2B | 8.352 | 8.577 |
| Qwen2-VL-2B-Instruct | 8.508 | 9.075 |

SmolVLM-500M은 당시 12장에 같은 네 상태를 반복했고 Qwen3.5도 시야 limited/경로 unavailable 편향이 있었다.
그때 이미 시험한 두 모델을 이번에 처음 시험하는 모델로 표현하지 않는다. SmolVLM-256M은 이 여섯 모델 비교에 없었다.

출처: [6개 후보 원본 요약](../results/unified_gguf_20261007/benchmark_f32/summary/summary.json),
[당시 설명](experiments_2026-10-07.md).

### 2026-10-12: 추가 소형 후보, 25W, 대표 11장 × 3회

실행은 12장 × 3회였지만 아래 지연은 인위적 블러 스트레스 12번을 제외한 33건이다. 네 상태 최소 JSON, 워밍업 제외.
GGUF 세 모델은 Q8_0/F16 시각부·KV, Flash Attention on, cuBLAS F32다.
FastVLM 두 모델은 공식 PyTorch CUDA BF16 eager이며 시각 입력은 전체 장면 패딩 후 1024px였다.
실행 방식이 달라 모델 구조만의 순수 속도 비교가 아니다.

| 모델 | 실행 방식 | 평균(초) | p95(초) |
| --- | --- | ---: | ---: |
| SmolVLM2-500M-Video-Instruct | CUDA GGUF Q8_0 | 3.089 | 3.337 |
| FastVLM-0.5B | PyTorch CUDA BF16 | 3.282 | 3.354 |
| Qwen3-VL-2B | CUDA GGUF Q8_0 | 3.754 | 4.111 |
| FastVLM-1.5B | PyTorch CUDA BF16 | 3.900 | 4.138 |
| InternVL3.5-1B | CUDA GGUF Q8_0 | 5.128 | 6.360 |

**SmolVLM2-500M-Video-Instruct와 이번 SmolVLM-500M-Instruct는 다른 모델이다.**
위 대표 이미지 165건 중 1초 이내는 0건이었다.

출처: [추가 후보 원본 요약](../results/new_candidates_20261012/final_summary.json),
[당시 설명](experiments_2026-10-12.md).

### 재설치 후 Qwen3-VL-2B: 세 필드와 경로 단독은 별개

다음은 40W, TensorRT Edge-LLM, 같은 50장 × 3회지만 원본 이미지 입력을 사용했던 별도 실험이다.

| 입력/출력 조건 | 평균(초) | p95(초) | 최대(초) | 1초 이내 |
| --- | ---: | ---: | ---: | ---: |
| FP16 / 시야 생략 세 필드 JSON | 1.248 | 1.548 | 1.697 | 19/150 |
| AWQ / 시야 생략 세 필드 JSON | 0.986 | 1.278 | 1.318 | 61/150 |
| AWQ / 시야 생략 세 필드 key=value | 0.873 | 1.176 | 1.253 | 129/150 |
| FP16 / 보조 정의 제거 경로 상태 단어만 | 0.570 | 0.867 | 0.995 | 150/150 |
| AWQ / 보조 정의 제거 경로 상태 단어만 | 0.555 | 0.885 | 0.955 | 150/150 |

경로만의 0.55~0.57초를 사람·장비·RAG까지 포함한 지연으로 표현하지 않는다.
출처: [세 필드 실측](../results/edgellm_no_visibility_20261013/matrix/summary.json),
[경로 단독 실측](../results/edgellm_path_no_aux_20261013/matrix/summary.json).

### 기존 RAG 전체 장면 진단과의 구분

현재 프로젝트에는 별도 RAG 구현/측정 결과도 있다. 이번 후보 선별 때문에 삭제·수정하거나 미구현이라고 표현하지 않는다.
2026-10-14의 기존 전체 장면/객체 ROI 검색 비교는 Qwen3-VL FP16 네 필드 JSON 조건이다.

| 기존 RAG 조건 | 평균(초) | p95(초) |
| --- | ---: | ---: |
| 없음 | 1.500 | 1.794 |
| 전체 장면 검색 + 참고 1장 | 1.687 | 2.013 |
| 사전 YOLO ROI 검색 + 참고 1장 | 1.706 | 2.141 |
| 사전 YOLO ROI 검색 + 참고 3장 | 1.963 | 2.513 |
| 전체 장면 검색 + 참고 3장 | 2.118 | 2.565 |

조건별 150건 중 1초 이내는 0건이었다. 사전 YOLO ROI 생성 시간은 이 진단 지연에서 제외됐다.
출처: [기존 RAG 진단](../results/rag_whole_scene_20261014/comparison/summary.json).
이번 소형 모델의 RAG 포함 지연은 아직 측정하지 않았다.

## 필요한 파일만 추가

| 파일 | 역할 |
| --- | --- |
| `evaluation/run_small_vlm_speed.py` | 기존 상태 프롬프트/변환을 재사용하는 경량 평가기. 현재 PyTorch 없는 Jetson에서 Edge-LLM과 CUDA GGUF 실행, 원문·실패·지연 JSON/CSV 보존 |
| `evaluation/test_small_vlm_speed.py` | 세 필드/허용 상태와 원본 보존/전체 장면 축소/종횡비/전달 바이트 검증 |
| `results/small_vlm_speed_20261014/` | 고정 모델 리비전·준비 실패/빌드 로그·회차별 응답/채점/실행 명령 |

기존 `src/inference.py`의 전역 PyTorch 의존성을 바꾸기 위한 리팩터링은 하지 않았다.
원본 GGUF 평가기·기존 TensorRT 평가기·RAG 코드·정답 주석·기존 엔진·기존 결과는 그대로 보존한다.

## 실행 재현

Jetson의 `/home/hana/Desktop/vlm`에서 기존 `.venv-edgellm`을 사용한다. 모든 새 준비물은 프로젝트 내부에만 저장했다.
소형 모델 가중치는 `models/huggingface_speed14/`, 추가 실행기는 `models/runtime/llama.cpp-speed14/`다.
빌드 도구만 별도 `.venv-speed14`에 cmake 3.31.10/ninja 1.13.2를 설치했다. Torch/Transformers를 기존 venv에 임의 추가하지 않았다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python -m unittest evaluation.test_small_vlm_speed
.venv-edgellm/bin/python evaluation/run_small_vlm_speed.py --help
```

고정 리비전 경로는 [model_sources.json](../results/small_vlm_speed_20261014/model_sources.json)에 있다.
단일 이미지는 아래 명령에 `--numbers 1`을 추가하고, Batch는 생략한다. 이미 존재하는 출력 폴더는 덮어쓰지 않는다.

```bash
.venv-edgellm/bin/python evaluation/run_small_vlm_speed.py \
  --runtime edgellm --model-id Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --checkpoint models/huggingface_speed14/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17 \
  --weight-format FP16 --output-dir results/qwen35_speed_new
```

새 속도 평가에서 기존 AWQ 엔진을 재사용하려면 `--checkpoint models/qwen3vl2b_int4_awq_128 --engine-cache models/edgellm`을 지정한다.

SmolVLM도 단일 이미지는 `--numbers 1`, Batch는 생략한다. 다음은 다운로드한 고정 F16 가중치의 실행 명령이다.

```bash
smol256_snapshot=models/huggingface_speed14/models--ggml-org--SmolVLM-256M-Instruct-GGUF/snapshots/b9e4379657e1450d04d02eec8e345667265b0a00
.venv-edgellm/bin/python evaluation/run_small_vlm_speed.py \
  --runtime gguf --model-id ggml-org/SmolVLM-256M-Instruct-GGUF \
  --revision b9e4379657e1450d04d02eec8e345667265b0a00 \
  --model-file "$smol256_snapshot/SmolVLM-256M-Instruct-f16.gguf" \
  --projector "$smol256_snapshot/mmproj-SmolVLM-256M-Instruct-f16.gguf" \
  --flash-attention on --weight-format F16 --output-dir results/smol256_speed_new

smol500_snapshot=models/huggingface_speed14/models--ggml-org--SmolVLM-500M-Instruct-GGUF/snapshots/72e986006ef53e37cdd3f6d4241c90b0f01df376
.venv-edgellm/bin/python evaluation/run_small_vlm_speed.py \
  --runtime gguf --model-id ggml-org/SmolVLM-500M-Instruct-GGUF \
  --revision 72e986006ef53e37cdd3f6d4241c90b0f01df376 \
  --model-file "$smol500_snapshot/SmolVLM-500M-Instruct-f16.gguf" \
  --projector "$smol500_snapshot/mmproj-SmolVLM-500M-Instruct-f16.gguf" \
  --flash-attention on --weight-format F16 --output-dir results/smol500_speed_new
```

가중치 출처는 [Qwen 공식 체크포인트](https://huggingface.co/Qwen/Qwen3.5-0.8B),
[ggml-org 256M F16 변환본](https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF),
[ggml-org 500M F16 변환본](https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF)이다.
GGUF 조건의 revision은 원본 HF 저장소가 아니라 변환본 저장소 리비전이다.
다운로드 경로와 실제 사용 파일은 `model_sources.json`의 `paths`에 기록했다. `sources.files`에는 저장소에 있는 미사용 Q8 파일 등도 있으므로 다운로드/측정 목록으로 해석하지 않는다.
Qwen3.5 GGUF BF16 대체 체크포인트도 준비했지만 네이티브 실행이 성공해 이번 600건 비교에는 사용하지 않았다.

CUDA 실행기는 [llama.cpp 공식 빌드 안내](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)를 바탕으로 현재 Jetson의 CUDA 경로를 명시했다.
다음은 이미 설치한 별도 빌드 도구의 재현 명령이며 기존 Edge-LLM 가상환경을 재생성하는 명령이 아니다.

```bash
.venv-speed14/bin/python -m pip install cmake==3.31.10 ninja==1.13.2
.venv-speed14/bin/cmake -S models/runtime/llama.cpp-speed14 \
  -B models/runtime/llama.cpp-speed14/build -G Ninja \
  -DCMAKE_MAKE_PROGRAM=/home/hana/Desktop/vlm/.venv-speed14/bin/ninja \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
.venv-speed14/bin/cmake --build models/runtime/llama.cpp-speed14/build \
  --target llama-server llama-quantize -j 8
```

동일 실측을 반복할 때는 `native_plan.json / gguf_plan.json`의 회차별 명령을 복사하되 출력 폴더 이름만 새로 지정한다.
한 모델의 프로세스가 끝나기 전에 다른 GPU 모델이나 컴파일을 동시에 시작하지 않는다.

## 다음 판단

이번 후보 교체만으로 기존 AWQ보다 빠르고 판정도 더 나은 조합은 확인하지 못했다.
속도 우선 후속 비교는 기존 AWQ의 512px/세 상태 조건을 기준으로 두고,
매 호출 RAG 검색 + 참고 1장/설명 + VLM + 시멘틱/내부 이벤트의 실제 전체 지연을 별도로 재야 한다.
RAG 참고 이미지의 캐시 여부·첫 요청·평균·p95·최대·1초 초과를 구분한다.
정확도 개선은 특히 차단 누락·장비 누락을 보면서 진행하며, 낮은 품질의 짧은 답을 빠른 정상 판단으로 인정하지 않는다.
이번에는 후속 RAG 구성이나 운영 기본 프롬프트를 변경하지 않았다.

## Qwen3.5-0.8B INT4 AWQ 후속 비교

새 AWQ 체크포인트와 TensorRT Edge-LLM 엔진을 생성하고, FP16도 같은 시점에 다시 측정했다.
동일 50장 × 3회 × 2조건 = 300건 모두 실행/파싱 성공했다. 평균 약 19ms·2.9% 개선에 비해 상태 판정 손실이 커 현재 조건은 채택하지 않는다.

### 생성한 모델과 유지한 조건

원본 리비전은 `2fc06364715b967f1860aea9cf38778875588b17`이다. PC와 Jetson 원본 파일 9개의 SHA-256을 대조했다.
PC RTX 5070 Ti 16GB, 기존 WSL Ubuntu-22.04의 `.venv-awq-host`에서 ModelOpt 0.45.0 / Torch 2.13.0+cu130 / Transformers 5.14.1을 재사용했다.
SDK v0.11.0 소스는 수정하지 않았다. 언어부 선형층 150개를 W4A16 AWQ group 128, zero point 없음, pre-quant scale 사용으로 변환했다.
저장 dtype UInt8은 바이트당 INT4 두 개를 포장한 형식이며 원본 대비 packed 차원이 절반임을 확인했다. 8비트 양자화로 해석하지 않는다.
시각 인코더·임베딩·LM head·KV·일부 작은 GDN 투영/conv는 FP16으로 유지한다. 보존 대상 텐서 190개는 원본을 FP16으로 변환한 값과 정확히 일치했다.
토큰 인코딩 확인용 프롬프트/상태 문자열과 이미지 전처리·대화 템플릿도 대조했다.

첫 보정 시도는 일부 고해상도 MMMU 샘플에서 PC GPU 메모리가 15,709/16,303MiB로 관측되고 처리 시간이 크게 늘어 중단했다. 체크포인트는 내보내지 않았다.
재시도에서는 동일 MMMU validation 이미지·질문 128개를 전체 장면/종횡비 유지, 긴 변 512px로 축소했다. 평가 50장과 정답은 보정에 사용하지 않았다.
재시도 중 GPU 메모리는 4,890MiB로 관측됐고 변환/저장은 380.9초에 완료됐다. 이 값은 젯슨 추론 지연이 아니다.
원본에 있는 MTP 1층도 공식 도구가 CNN/DailyMail 128개로 자동 보정/보존했지만, 추론에서는 사용하지 않았다.
엔진은 llm·visual 두 개만 만들었고 세 회차 로그의 `isSpecDecodeBase=false specDecodeType=0`을 확인했다.
ModelOpt의 Transformers 미검증·선택적 보조 확장 대체 경고는 보정 호스트의 경고이며 젯슨 추론을 CPU로 대체한 결과가 아니다.

젯슨의 별도 `models/qwen35_08b_int4_awq_128_512/`로 전송한 후 가중치 SHA-256을 다시 확인했다.
엔진은 `models/edgellm_speed14/engines/model-b8ae926487d322c0/i4096-b1-kv4096-none-c09796c3f5f9/`에 있다.
빌드 로그에서 Orin SM87·`quant=int4_awq_modelopt`·INT4 ModelOpt 가중치 연결 150개를 확인했다.
생성/로딩/단일 이미지 smoke 시험은 아래 300건 지연에 합치지 않았다.

같은 40W, 같은 PNG 512px, 같은 공통 프롬프트 전문, 같은 세 필드 문법, temperature 0, seed 1, 입력/KV 4096, 이미지 상한 768, 생성 상한 128을 유지했다.
회차마다 새 프로세스에서 모델을 한 번 로드하고 AWQ/FP16 실행 순서를 번갈아 바꿨다. 첫 요청 포함, 문맥 재사용 없음, 전달 이미지 50개 모두 고유했다.
실제 이미지 바이트뿐 아니라 이미지별 입력 토큰 수도 같았다. FP16 50장 응답은 앞선 FP16 원본과 정확히 같았다.
RAG와 IPC/ACS는 포함하지 않았으며 기존 추론·시멘틱·채점 코드와 주석 해시는 바뀌지 않았다.

### 속도와 상태 판정

| Qwen3.5 정밀도 | 평균(초) | p95(초) | 최대(초) | 1초 이내 | 평균 생성 토큰 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 재측정 | 0.653 | 0.754 | 0.974 | 150/150 | 13.60 |
| INT4 AWQ | 0.634 | 0.725 | 0.966 | 150/150 | 15.52 |

출력 형식/허용 상태는 같지만 실제 응답과 생성량은 달라졌다. 이 표는 순수 커널 실행 시간만이 아니라 이미지 처리·GPU 요청·시멘틱/내부 이벤트 변환까지의 실제 요청 지연이다.
같은 50장에 대한 세 회차 응답은 각 정밀도에서 동일했다. 아래는 회차당 `일치 / 다른 상태 / 모델 unknown 미판정`이다.

| 정밀도 | 사람 | 장비 | 경로 | 세 필드 모두 일치 |
| --- | --- | --- | --- | ---: |
| FP16 | 20 / 1 / 29 | 19 / 3 / 28 | 10 / 39 / 1 | 4/50 |
| INT4 AWQ | 17 / 27 / 6 | 9 / 35 / 6 | 2 / 48 / 0 | 0/50 |

AWQ는 사람·장비를 각각 not_observed 44·unknown 6장으로 답했으며 present는 없었다. 경로는 50장 모두 unavailable이었다.
사람 있음 정답 검출은 15/22→0/22, 장비 있음은 11/30→0/30, 차단 의심은 4/6→0/6으로 바뀌었다.
차단 6장은 AWQ에서 모두 unavailable이며 clear 누락이나 정상 열림으로 합쳐 세지 않는다.
150개 필드의 정답 일치는 49→28개였다. 짝지은 변화는 개선 26·악화 47·양쪽 정답 유지 2·양쪽 불일치 75개다.
FP16의 unknown 정답 일치도 포함한 개발용 비교이며 현장 안전 정확도가 아니다.

언어부 external weight arena는 1,503,789,056→766,496,768 bytes로 약 49.0% 줄었고 시각부 arena는 두 조건 모두 195,286,016 bytes였다.
이는 전체 GPU 메모리 최고 사용량이 아니다. 체크포인트 파일은 1,746,942,600→1,496,005,032 bytes이며 보조 MTP 가중치도 포함해 런타임 arena와 범위가 다르다.

### 별도 설명 질문 진단

세 필드의 부정/판독 불가 편향을 확인하기 위해 같은 1·3번 사진에 문법 제한 없이 다음 질문을 전달했다.

```text
Describe the main visible objects in this warehouse image in one short English sentence.
```

| 사진 | FP16 원문 | AWQ 원문 |
| --- | --- | --- |
| 1 | A worker is operating a forklift in a warehouse. | A worker is operating a yellow pallet truck in a warehouse. |
| 3 | A person wearing a white helmet and black jacket is carrying a large cardboard box in a warehouse with blue and orange shelving units. | A person wearing a white hat is holding a large cardboard box in a warehouse. |

AWQ도 사람·팔레트잭 계열·상자를 언급했으므로 이미지 입력/시각부가 완전히 동작하지 않는다고 단정할 수 없다.
1번 FP16의 forklift 명칭은 사용자 확인 팔레트잭과 다르며 동작 표현도 정지 이미지의 확정 정답으로 취급하지 않는다.
이 진단은 2장뿐이고 프롬프트·문법·생성 상한이 주 비교와 달라 원인 분리나 정확도 복구의 증거는 아니다.
주 비교에 포함하지 않으며 AWQ chat 0.301/0.360초를 세 상태+RAG 지연으로 표현하지 않는다.

### 실행 방법과 기록

새 파일 `scripts/quantize_vlm_awq.py`는 공식 보정 API에 넘기는 MMMU 이미지 크기만 제한하는 호스트용 도구다.
평가 이미지는 읽지 않는다. `evaluation/test_small_vlm_speed.py`에는 질문/원본 보존과 보정 이미지 종횡비 확인을 추가했다.
Jetson에서 133개 단위 테스트를 실행해 19개 건너뜀, 나머지 통과했다. SDK·운영 기본 모델·RAG·Word 문서는 수정하지 않았다.

호스트의 기존 Ubuntu-22.04 WSL에서 새 출력 경로에만 재양자화한다.

```bash
cd /mnt/c/Users/RND-001/prj/vlm
export HF_HOME="$PWD/.cache/hf_awq"
export XDG_CACHE_HOME="$PWD/.cache/awq_host"
export CUDA_CACHE_PATH="$PWD/.cache/awq_host/cuda"
.venv-awq-host/bin/python scripts/quantize_vlm_awq.py \
  --model-dir models/qwen35_08b_source_2fc06364 \
  --output-dir models/qwen35_awq_new --image-edge 512 --num-samples 128
```

젯슨의 현재 AWQ 모델은 다음과 같이 실행한다. 단일 이미지는 `--numbers 1`, 50장 Batch는 생략한다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python evaluation/run_small_vlm_speed.py \
  --runtime edgellm --model-id Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --checkpoint models/qwen35_08b_int4_awq_128_512 \
  --weight-format INT4_AWQ_W4A16_group128 --output-dir results/qwen35_awq_manual_new
```

[보정/가중치/원본 검증 기록](../results/qwen35_awq_20261014/quantization_record.json),
[300건 비교 요약](../results/qwen35_awq_20261014/matrix/summary.json),
[원문·지연 CSV](../results/qwen35_awq_20261014/matrix/all_responses.csv),
[판정 변화 CSV](../results/qwen35_awq_20261014/matrix/judgment_changes.csv),
[입력/소스/GPU 검산](../results/qwen35_awq_20261014/matrix/verification.json),
[회차별 실행 명령](../results/qwen35_awq_20261014/matrix/run_plan.json),
[설명 질문 원본](../results/qwen35_awq_20261014/caption_diagnostic.json).

현재 결론은 이 AWQ 모델의 세 상태 판정 조건을 운영에 채택하지 않는 것이다. 모델 자체를 폐기하지는 않고 별도로 보존한다.
후속에서는 짧은 직접 질문과 문법 제약 유무의 영향을 분리해 확인한 뒤, 판정 품질이 유지되는 구성에 RAG를 붙여 전체 지연을 측정한다.

## LFM2.5-VL-450M Q4 속도와 상태 판정

현재 Orin NX 16GB·40W에서 공식 Q4_0 언어 가중치와 F16 시각 인코더를 CUDA llama.cpp로 실행했다.
공통 조건과 시각 토큰 범위 축소 조건을 각각 50장×3회, 총 300건 측정했다.
전체 응답·파싱은 성공했지만 평균 0.730/0.688초로 0.5초 미만은 없었고, 두 조건 모두 차단 정답 6장을 검출하지 못했다.
현재 프롬프트·문법 조건에서는 속도와 판정 품질을 함께 고려할 때 기존 Qwen3-VL-2B AWQ를 대체할 근거가 없다.

### 입력과 실행 조건

모델은 [Liquid AI 공식 GGUF](https://huggingface.co/LiquidAI/LFM2.5-VL-450M-GGUF)의 고정 리비전 `1abed04b6fe71314d8c446a1371c03d7c332266d`다.
언어 가중치 `LFM2.5-VL-450M-Q4_0.gguf`는 219,311,264바이트, 시각 인코더 `mmproj-LFM2.5-VL-450m-F16.gguf`는 189,126,080바이트다.
다운로드한 두 파일의 SHA256을 공식 LFS 메타데이터와 대조했다. Q4_0 GGUF이며 TensorRT INT4 AWQ가 아니다.

기존 `evaluation/run_small_vlm_speed.py`를 재사용했다. JetPack 7.2·CUDA 13.2 환경이며 전력 모드는 변경하지 않았다.
CUDA llama.cpp 리비전은 `091b6a7fc561b78da90a0ed2d524ec995458c657`, GPU 아키텍처는 SM87이다.
공식 가중치 다운로드 외에 패키지 설치·런타임 재빌드·모델 변환은 하지 않았다.

- 사용자 검토 50장 전체 장면을 긴 변 최대 512px RGB PNG로 전달한다. 원본은 수정하지 않는다.
- 앞 절의 세 필드 공통 프롬프트 전문과 `p=…;e=…;r=…` 출력 문법을 유지한다. 시야 필드는 없다.
- 배치 1, temperature 0, seed 1, 생성 상한 128, 문맥/요청별 프롬프트 재사용 없음, 언어·시각 Flash Attention on, cuBLAS compute F32를 유지한다.
- 회차마다 새 서버를 시작해 모델을 한 번 로드하고 50장을 순서대로 처리한다. 첫 요청도 주 지연 집계에 포함한다.
- 이미지 읽기·전체 장면 축소·PNG/Base64·GPU 요청·기존 시멘틱/내부 이벤트 변환까지 측정한다. 모델 로딩·결과 저장·RAG·객체탐지·IPC·ACS는 제외한다.
- 별도 단일 이미지 준비 확인 1건은 주 비교 300건에 포함하지 않는다.

| 조건 | 최소/최대 시각 토큰 설정 | 로그에서 확인한 실제 이미지 토큰 |
| --- | --- | --- |
| 공통 조건 | 256 / 768 | 256, 264, 266 |
| 시각 토큰 범위 축소 | 32 / 256 | 144, 192, 256 |

축소 조건은 [공식 모델 카드](https://huggingface.co/LiquidAI/LFM2.5-VL-450M)의 권장 시각 토큰 범위를 참고했다.
최소/최대 설정은 전처리의 크기 계산에 쓰이며 정렬·종횡비에 따라 실제 토큰 수가 달라진다.
최소 32를 지정했다고 모든 입력이 32토큰이 되는 것은 아니다. 두 조건과 기존 Qwen 비교의 전달 이미지 바이트·프롬프트는 동일하다.

### 속도 비교

p95는 nearest-rank다. LFM 두 조건은 이번 신규 측정이고 Qwen은 같은 날의 기존 512px·세 필드 실측이다.
같은 입력/프롬프트를 비교하지만 Qwen은 TensorRT, LFM은 CUDA llama.cpp이므로 모델 구조만의 순수 비교는 아니다.

| 모델과 조건 | 평균 초 | p95 초 | 최대 초 | 0.5초 미만 | 1초 이내 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LFM Q4_0 공통 조건 | 0.730 | 0.788 | 0.956 | 0/150 | 150/150 |
| LFM Q4_0 시각 토큰 범위 축소 | 0.688 | 0.770 | 0.894 | 0/150 | 150/150 |
| 기존 Qwen3-VL-2B TensorRT AWQ | 0.699 | 0.838 | 0.852 | 0/150 | 150/150 |
| 기존 Qwen3.5-0.8B TensorRT FP16 | 0.654 | 0.756 | 0.973 | 0/150 | 150/150 |

시각 토큰 범위 축소로 평균 41.6ms, 약 5.7% 감소했다. 축소 조건의 최소 지연도 0.590초였다.
첫 요청을 제외한 147건 평균은 공통 0.726초, 축소 0.684초다. 초기 요청만 제외해서 0.5초 목표가 달성되지는 않는다.
세 회차의 LFM 응답은 조건별로 동일했다.

공통 조건의 입력은 552~562토큰, 평균 생성은 19.66토큰이다. 축소 조건은 440~552토큰과 평균 19.32토큰이다.
서버 기록상 평균 prompt/decode 구간은 공통 243.2/282.0ms, 축소 200.2/287.3ms였다.
이 내부 구간의 합은 전체 이미지 처리·시각 인코딩·통신·후처리 지연과 같지 않으며 전체 측정값 대신 쓰지 않는다.

### 사람과 장비 및 경로 판정

아래는 회차당 50장 기준 개발용 정답 일치/다른 상태/모델 unknown 미판정이다. 형식 성공을 정답으로 취급하지 않는다.
unknown 정답은 전체 일치에 포함할 수 있으므로 알려진 정답만의 결과도 원본 채점 파일에 따로 보존했다.

| 조건 | 사람 | 장비 | 경로 | 세 필드 모두 일치 |
| --- | --- | --- | --- | ---: |
| LFM 공통 | 20 / 30 / 0 | 15 / 35 / 0 | 39 / 11 / 0 | 4/50 |
| LFM 시각 토큰 범위 축소 | 21 / 29 / 0 | 18 / 32 / 0 | 37 / 13 / 0 | 3/50 |
| 기존 Qwen3-VL-2B AWQ | 38 / 8 / 4 | 25 / 22 / 3 | 40 / 10 / 0 | 18/50 |

| 진단 항목 | LFM 공통 | LFM 시각 토큰 범위 축소 |
| --- | ---: | ---: |
| 사람 있는 정답 22장 검출 / 누락 | 2 / 20 | 5 / 17 |
| 사람 없는 정답 22장 오탐 | 4 | 6 |
| 장비 있는 정답 30장 검출 / 누락 | 2 / 28 | 6 / 24 |
| 장비 없는 정답 14장 오탐 | 1 | 2 |
| 차단 정답 6장 검출 | 0 | 0 |
| 차단 정답을 clear로 답한 누락 | 4 | 5 |
| 차단 정답을 unavailable로 답한 미판정 | 2 | 1 |
| 열림 정답 40장의 차단 오탐 | 0 | 0 |

두 조건 모두 `blocked_suspected`와 `unknown`을 한 번도 출력하지 않았다.
공통 조건은 `p=not_observed;e=not_observed;r=clear`가 44/50장, 축소는 39/50장이었다.
경로는 공통 clear 47·unavailable 3장, 축소 clear 46·unavailable 4장이다.
열림 정답이 40장이라 높은 경로 일치 숫자만 보고 차단 판단이 잘 된다고 해석하면 안 된다.
이 편향은 현재 프롬프트/문법/입력 조건의 결과이며 모델의 모든 사용법에 대한 일반 성능 결론은 아니다.

| 사진 번호 | 공통 조건 원문 | 시각 토큰 범위 축소 원문 |
| --- | --- | --- |
| 1 | p=not_observed;e=not_observed;r=clear | p=not_observed;e=not_observed;r=clear |
| 3 | p=not_observed;e=not_observed;r=clear | p=not_observed;e=not_observed;r=clear |
| 50 | p=not_observed;e=not_observed;r=clear | p=present;e=present;r=clear |

### 제조사 수치와의 차이 및 검증

[Liquid AI 공식 발표](https://www.liquid.ai/blog/lfm2-5-vl-450m)는 Q4_0의 Jetson Orin 지연을 256×256에서 233ms, 512×512에서 242ms로 제시한다.
발표에서 Orin 세부 모델·전력·프롬프트·출력 길이·측정 범위가 충분히 명시되지 않아 우리 세 상태 응답 완료 지연과 동등한 수치로 비교할 수 없다.
같은 Q4_0 파일을 사용했지만 이번 설정에서는 0.5초 미만을 재현하지 못했다. RAG 포함 1초 목표도 이번 측정으로 확인한 것이 아니다.

여섯 회차 로그에서 언어 17/17층 GPU offload, 시각 CUDA0, Q4_0 92개 텐서, 언어/시각 Flash Attention, CUDA 그래프 재사용을 확인했다.
CPU attention fallback은 없었으며 300건 모두 실제 프롬프트 캐시 토큰이 0이었다. 추론 정답 주석은 입력에 포함하지 않았다.
각 비교 회차의 코드·정답·전력 해시/기록은 유지됐고, 단위 테스트는 Jetson 134개 실행 중 19개 건너뜀으로 통과했다. PC의 관련 4개 테스트도 통과했다.

추가한 코드는 기존 평가기의 `--image-min-tokens` 옵션과 검증 테스트뿐이다. 기본값 256을 유지해 기존 조건은 바꾸지 않았다.
잘못된 최소/최대 범위와 Edge-LLM에서 적용되지 않는 최소 토큰 변경은 실행 전에 거부한다.
기존 모델·엔진·RAG·정답·과거 결과·Word 문서는 유지했다. 최종 운영 모델은 변경하지 않는다.

### 단일 이미지와 Batch 실행

Jetson의 기존 `.venv-edgellm`과 CUDA llama.cpp 실행기를 사용한다. 새 패키지 설치는 필요하지 않았다.
아래 공식 고정 리비전 다운로드는 기존 파일을 재사용한다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("LiquidAI/LFM2.5-VL-450M-GGUF", revision="1abed04b6fe71314d8c446a1371c03d7c332266d", allow_patterns=["LFM2.5-VL-450M-Q4_0.gguf", "mmproj-LFM2.5-VL-450m-F16.gguf", "README.md", "LICENSE"], cache_dir="models/huggingface_speed14")'
lfm_snapshot=models/huggingface_speed14/models--LiquidAI--LFM2.5-VL-450M-GGUF/snapshots/1abed04b6fe71314d8c446a1371c03d7c332266d
.venv-edgellm/bin/python evaluation/run_small_vlm_speed.py \
  --runtime gguf --model-id LiquidAI/LFM2.5-VL-450M-GGUF \
  --revision 1abed04b6fe71314d8c446a1371c03d7c332266d \
  --model-file "$lfm_snapshot/LFM2.5-VL-450M-Q4_0.gguf" \
  --projector "$lfm_snapshot/mmproj-LFM2.5-VL-450m-F16.gguf" \
  --weight-format Q4_0_language_F16_vision --flash-attention on \
  --numbers 1 --output-dir results/lfm_q4_manual_single_new
```

50장 Batch는 `--numbers 1`을 빼고 새 `--output-dir`을 지정한다.
시각 토큰 축소는 `--image-min-tokens 32 --image-tokens 256`만 추가한다. 이미 존재하는 결과 폴더는 덮어쓰지 않는다.
출력 JSON에는 원문·성공/실패·이미지 해시·토큰·지연·내부 시멘틱/이벤트가, CSV에는 원문·성공/실패·지연 등이 저장된다.

[환경·모델 해시](../results/lfm25_q4_20261014/environment_and_model.json),
[300건 요약](../results/lfm25_q4_20261014/summary.json),
[300건 원문·지연 CSV](../results/lfm25_q4_20261014/all_responses.csv),
[입력·GPU·캐시 검산](../results/lfm25_q4_20261014/verification.json),
[공통 실행계획](../results/lfm25_q4_20261014/matrix/run_plan.json),
[토큰 축소 실행계획](../results/lfm25_q4_20261014/matrix_tokens32_256/run_plan.json),
[공통 채점](../results/lfm25_q4_20261014/matrix/lfm_q4_1/review.json),
[토큰 축소 채점](../results/lfm25_q4_20261014/matrix_tokens32_256/lfm_q4_1/review.json).
