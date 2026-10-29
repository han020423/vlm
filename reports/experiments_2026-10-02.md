# 2026년 10월 2일 VLM 후보 비교 기록

이 문서는 재설치 전 PyTorch·GGUF 후보 비교와 당시 실행 방법을 보존한다.
본문의 환경·기본값·설치 명령은 당시 기준이며 최신 설정은 [프로젝트 README](../README.md)를 따른다.
과거 수치를 새 TensorRT 실험과 직접 합치거나 순수 런타임 가속 효과로 해석하지 않는다.
실험일: 2026-10-02. 문서 정리일: 2026-10-13.

## 대표 이미지 12장 비교

`data/representative_images.json`은 Addverb, LOCO, AI-Hub에서 선정한 이미지의
파일 경로, 출처, 선정 이유를 기록한다. 선정 메모는 최종 이벤트 정답이 아니다.
원본에 포함된 블러 처리는 그대로 유지하며, 평가 이미지에 정답 박스를 그리지 않는다.

사용자 검토를 반영한 개발용 주석은
[representative_annotations.json](../data/representative_annotations.json)에 보관한다.
장비 분류 교정과 사람 출현·사람/운반장비 공존·시야 저하·이동경로 차단 의심·
이동경로 확인 불가의 의미를 기록했다. 03번의 이동경로 차단 의심은 해당 이미지를
로봇의 전방 주행 시야로 간주할 때의 조건부 개발 사례이며 실제 이동 불가 정답이 아니다.
ACS 관제 확인 요청은 전달할 정보의 의미만 정의했고 제어·통신 코드는 구현하지 않았다.

새 이동경로 항목에서 `assessment_status=not_assessed`는 미주석을 뜻한다.
함께 저장한 `unknown`을 모델의 요구 정답으로 채점하거나 음성 사례로 집계하지 않는다.
시야 저하만으로 이동경로 확인 불가를 자동 부여하지 않으며, 전체 파일은 아직
최종 성능 검증용 정답으로 승인되지 않았다(`approved_for_evaluation=false`).
추론·Batch 코드는 이 주석을 읽거나 Prompt에 넣지 않는다. 이후 추가한 선택적
시멘틱 모드의 결과만 별도 비교 파일에서 주석과 대조한다. RAG는 아직 구현하지 않았다.

젯슨에는 기존 샘플 3장도 있으므로 `--image-manifest`로 선정한 12장만 평가한다.
이 옵션을 생략하면 기존 방식대로 이미지 디렉터리 전체를 처리한다. 목록을 지정하면
목록의 순서를 유지하고, 중복·누락·이미지 폴더 밖의 경로는 실행 전에 거부한다.

SmolVLM-500M 단일 이미지 테스트:

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python scripts/run_vlm.py \
  --model smolvlm500m \
  --image data/images/03_aihub_person_box_frame_025470.jpg \
  --max-new-tokens 128 \
  --output results/representative_12_20261002/smolvlm500m/single_result.json
```

SmolVLM-500M Batch Benchmark:

```bash
.venv/bin/python evaluation/run_benchmark.py \
  --model smolvlm500m \
  --dataset data \
  --image-manifest data/representative_images.json \
  --max-new-tokens 128 \
  --output-root results/representative_12_20261002
```

기존 Qwen2-VL-2B 비교:

```bash
.venv/bin/python evaluation/run_benchmark.py \
  --model qwen \
  --dataset data \
  --image-manifest data/representative_images.json \
  --max-new-tokens 128 \
  --output-root results/representative_12_20261002
```

모델별 `predictions.json`과 `benchmark.csv`는 위 결과 폴더 아래의 `smolvlm500m/`,
`qwen/`에 저장한다. 완료한 이미지마다 중간 저장한다. 재평가 시 기존 결과를
덮어쓰지 않으려면 `--output-root`에 새로운 실행 폴더를 지정한다.

두 모델은 동일한 원본 이미지, 영어 Prompt, 최대 생성 128토큰, greedy 방식으로
비교한다. 생성 토큰 수는 모델이 종료하는 시점에 따라 다를 수 있다. 이미지 전처리는
모델별로 다르므로 동일 해상도·동일 시각 토큰 수 비교로 해석하면 안 된다.

SmolVLM-500M은 현재 Transformers 4.46.3에서 다음 호환 보정을 사용한다.

- 저장된 `image_seq_len`이 무시되는 문제를 비전 설정으로 복원한다. 512 크기,
  16 패치, scale factor 4에서 패치당 시각 토큰은 64개다.
- 기존 Idefics3 resize의 상한 때문에 긴 변 2048 대신 최대 1820을 사용한다.
- 512 패치 분할과 FP16/eager 추론은 유지한다. 공식 기본 전처리와 완전히 같지는 않다.
- 모델 캐시와 가상환경 패키지는 별도로 보존하며, 이 보정 때문에 Transformers나
  JetPack을 업그레이드하지 않는다.

설정 근거: [SmolVLM-500M 모델 설정](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct/blob/main/config.json),
[Transformers 4.46.3 Idefics3 전처리](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/idefics3/image_processing_idefics3.py).

`success`는 코드 실행 성공을 뜻하며 응답의 정확성을 뜻하지 않는다. 첫 이미지의
초기 실행 비용은 Batch 측정에 포함된다. 모델 로딩 시간은 별도로 기록하며 첫
다운로드가 포함된 로딩 시간과 캐시를 사용한 로딩 시간을 혼동하지 않는다.
`peak_cuda_memory_gib`는 PyTorch 최대 할당량이며 젯슨 전체 RAM 사용량이 아니다.
`generated_tokens / inference_latency`는 비전 처리와 prefill을 포함하므로 순수
decode 처리량으로 표시하지 않는다.

### 2026-10-02 젯슨 실측 결과

선정한 12장을 모델별로 한 번씩 평가했다. Batch당 모델은 한 번만 로드했고,
기존 15W 모드에서 실행했다. `nvpmodel -q`는 15W를 출력했으나 EMC 상세 조회에는
권한 오류가 있었다. GPU 클럭 고정, 전력 모드 변경, JetPack·패키지 업그레이드는
하지 않았다. 이 결과는 장시간 안정성 시험이나 최종 모델 선정 결과가 아니다.

| 항목 | SmolVLM-500M | Qwen2-VL-2B |
| --- | ---: | ---: |
| 실행 성공 / 평가 이미지 | 12 / 12 | 12 / 12 |
| 평균 전체 Latency | 9.515초 | 26.689초 |
| 중앙값 전체 Latency | 8.800초 | 27.187초 |
| 최소~최대 전체 Latency | 7.598~15.450초 | 21.715~30.593초 |
| 평균 model.generate 시간 | 8.947초 | 26.559초 |
| 캐시 사용 모델 로딩 시간 | 6.615초 | 14.988초 |
| 이미지별 최대 CUDA 할당량 중 최댓값 | 2.861GiB | 5.200GiB |
| 평균 생성 토큰 수 | 37.7 | 119.8 |
| 생성 128토큰 상한 도달 | 0 / 12 | 8 / 12 |

응답 길이가 다르고 이미지 전처리도 다르다. 이 표를 같은 출력 길이의 순수
decode 성능 비교나 최적화된 런타임의 성능으로 해석하면 안 된다. Qwen의 128토큰
상한 도달은 추가 생성이 제한됐음을 뜻하며, 모든 해당 응답이 문장 중간에서
끝났다고 단정하는 것은 아니다. 실제로 일부 응답은 문장 중간에서 끝났다.

직접 검토한 주요 사례:

- 01번: SmolVLM은 장비를 일반적인 machines로 설명하고 사람·장비 관계를
  충분히 설명하지 못했다. Qwen은 카트와 사람을 언급했지만 카트 수와 밀고 있다는
  행동을 추측했다. 단일 이미지로 실제 이동 동작은 확정할 수 없다.
- 03번: SmolVLM은 상자를 밀고 있다고 설명하고, 블러로 확인하기 어려운
  안면 보호구 착용을 단정했다. Qwen은 안전모와 상자를 들고 있는 상태를 설명했으나
  사람의 등이 카메라를 향한다고 잘못 설명했다.
- 04~05번: SmolVLM은 지게차·팔레트잭을 구체적으로 식별하지 못했다.
  Qwen은 forklifts와 pallet trucks를 명시했지만 개수와 주변 장비 설명은 추가 검수가 필요하다.
- 06~07번: 두 모델 모두 원거리 AMR을 명확하게 식별하지 못했다.
- 08번: Qwen은 비닐 포장을 보고 최근 입고 여부를 추측하고, 바닥을 carpet 또는
  linoleum이라고 설명했다. 영상만으로 확인하기 어려운 정보다.
- 11번: Qwen은 저조도 이미지를 밤이라고 단정했다. 어둡다는 사실만으로
  촬영 시간대를 확정할 수 없다.
- 12번: 원본 블러 영역에 대해 두 모델 모두 명시적으로 판단 불가를 선언하지 않았다.

이 내용은 수동 검토 메모이며 정량 정확도·환각률은 아직 산출하지 않았다.
SmolVLM-500M은 더 적은 메모리와 짧은 응답으로 실행됐으나 물류 객체 해석이
부족했다. Qwen은 더 자세히 설명했지만 지연, 불필요한 설명, 추측 문제가 있다.
현재 구성 그대로 상시 분석에 적합하다고 판정하지 않는다. 목표 주기와 허용 지연을
정하고, 짧은 Prompt·출력 길이·입력 해상도 실험과 나머지 후보 비교를 이어가야 한다.

실측 환경:

```text
Jetson Orin NX 16GB / L4T R35.5.0 / Ubuntu 20.04.6
Python 3.8.10 / CUDA 11.4 / cuDNN 8.6.0
torch 2.1.0a0+41361538.nv23.06
transformers 4.46.3 / accelerate 0.34.2
numpy 1.24.4 / Pillow 10.4.0
SmolVLM-500M 캐시 revision: a7da5b986cb59b408707209984f360a5f4ad7e47
Qwen2-VL-2B 캐시 revision: 895c3a49bc3fa70a340399125c650a463535e71c
```

원본 결과: [SmolVLM-500M JSON](../results/representative_12_20261002/smolvlm500m/predictions.json),
[Qwen2-VL-2B JSON](../results/representative_12_20261002/qwen/predictions.json).
동일 폴더의 `benchmark.csv`에도 이미지별 결과가 있다. 최초 전처리 오류는
`smolvlm500m/smoke_initial.json`, 보정 후 단일 이미지 성공은
`smolvlm500m/single_result.json`에 보존했다.

이미지 12장의 로컬·젯슨 SHA-256 일치, 두 모델의 Prompt·생성 설정·이미지 목록 일치를
확인했다. Python 3.8 구문 검사와 선정 목록의 중복·누락·폴더 밖 경로·잘못된 형식
거부 검사도 수행했다.

위 표는 기존 PyTorch 런타임의 두 모델 결과다. 추가 네 후보는 아래의 별도
GGUF 평가 경로로 실행하며, 기존 결과 파일을 덮어쓰지 않는다.

## 추가 후보의 GGUF 실행 방법

현재 Python 3.8 / CUDA 11.4 / Transformers 4.46.3을 유지하기 위해 새 후보는
`llama.cpp` CUDA 서버를 Python에서 호출한다. 기존 `.venv`와 JetPack은 변경하지
않으며 `.venv-runtime`에는 빌드 도구만 설치한다. Docker는 필요하지 않다.

새 파일 `evaluation/run_gguf_benchmark.py`는 가중치 준비, 로컬 서버 한 번 로딩,
단일/Batch 추론과 종료를 담당한다. 기존 `find_images`, 공통 Prompt 및 결과 저장을
재사용한다. `run_benchmark.py`에는 별도 런타임의 출처·정밀도와 CSV 필드만 추가했다.

| 별칭 | 원본 모델 | GGUF 배포자 | 가중치 |
| --- | --- | --- | --- |
| qwen3vl2b | Qwen/Qwen3-VL-2B-Instruct | Qwen 공식 | F16 |
| qwen35_08b | Qwen/Qwen3.5-0.8B | unsloth 커뮤니티 | BF16, projector F16 |
| lfm25_450m | LiquidAI/LFM2.5-VL-450M | LiquidAI 공식 | F16 |
| cosmos2_2b | nvidia/Cosmos-Reason2-2B | apolo13x 커뮤니티 | F16 |

출처: [Qwen3-VL GGUF](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF),
[Qwen3.5 GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF),
[LFM2.5 GGUF](https://huggingface.co/LiquidAI/LFM2.5-VL-450M-GGUF),
[Cosmos GGUF](https://huggingface.co/apolo13x/Cosmos-Reason2-2B-GGUF).
Cosmos 공식 원본은 접근 승인 대상이고 젯슨에는 인증 토큰이 없어 공개 변환본을
사용한다. 이 결과를 NVIDIA 공식 PyTorch 구현의 검증 결과로 표현하지 않는다.
배포자 카드의 원본 연결 정보에 기반한 변환본이며 공식 가중치와의 수치 일치까지
검증한 것은 아니다. 사용·재배포 시 각 원본 모델의 라이선스를 확인해야 한다.

### 빌드 도구와 CUDA 런타임 설치

현재 젯슨에 설치된 GCC 9.4, CUDA 11.4, git을 사용한다. CMake와 Ninja만 별도
가상환경에 설치한다. 다음 명령은 최초 설치용이며 기존 checkout이 있으면 clone은
생략한다. 시스템 패키지나 JetPack 업그레이드는 포함하지 않는다.

```bash
cd /home/hana/Desktop/vlm
python3 -m venv .venv-runtime
.venv-runtime/bin/python -m pip install cmake==3.28.4 ninja==1.11.1.4
mkdir -p models/runtime
git clone https://github.com/ggml-org/llama.cpp.git models/runtime/llama.cpp
git -C models/runtime/llama.cpp checkout fb4b2737a808a3fb7c2117a498f43815dc9be53e
.venv-runtime/bin/cmake -S models/runtime/llama.cpp \
  -B models/runtime/llama.cpp/build -G Ninja \
  -DCMAKE_MAKE_PROGRAM=/home/hana/Desktop/vlm/.venv-runtime/bin/ninja \
  -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=87 -DGGML_CUDA_NO_VMM=ON \
  -DGGML_CUDA_FA=OFF -DGGML_CUDA_GRAPHS=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_CCACHE=OFF \
  -DCMAKE_BUILD_TYPE=Release
.venv-runtime/bin/cmake --build models/runtime/llama.cpp/build --target llama-server -j4
models/runtime/llama.cpp/build/bin/llama-server --list-devices
```

실행 방식은 [공식 멀티모달 문서](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)
및 [서버 문서](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)를 참고한다.
현재 구성에서는 VMM, CUDA Graph 및 실행 시 Flash Attention을 끈다.
서버는 `127.0.0.1:8091`에만 열리고 외부 API나 유료 서비스로 이미지를 보내지 않는다.
`--list-devices`에서 CUDA GPU가 보이지 않으면 GPU 평가를 진행하지 않는다.

### 모델 준비와 단일 이미지 테스트

다운로드 시간은 모델 로딩·추론 시간에 포함하지 않는다. 파일은
`models/huggingface` 캐시에 저장하고 코드에 명시된 저장소 리비전을 고정한다.

```bash
cd /home/hana/Desktop/vlm
.venv/bin/python evaluation/run_gguf_benchmark.py --model qwen3vl2b --download-only
.venv/bin/python evaluation/run_gguf_benchmark.py \
  --model qwen3vl2b --image data/images/03_aihub_person_box_frame_025470.jpg \
  --output-root results/gguf_single
```

다른 모델은 `--model`의 별칭만 표에 있는 값으로 바꾼다. 다운로드가 필요하면
추론 전에 자동 준비된다. 단일 테스트 결과도
`<output-root>/<model>/predictions.json`, `benchmark.csv`로 저장한다.

해상도 제한은 GGUF 경로의 `--image-max-edge`로 선택할 수 있다. 기본값 0은
기존 원본 바이트를 그대로 사용한다. 양수이면 긴 변이 해당 픽셀 수보다 큰
이미지만 종횡비를 유지해 축소하고, 메모리 안에서 PNG로 만들어 전송한다.
원본 이미지는 수정하거나 덮어쓰지 않는다. 읽기·축소·PNG 인코딩 비용도 전체
Latency에 포함되며, 모델별 내부 전처리까지 동일한 연산량이 되는 것은 아니다.
입력 해상도는 JSON의 `image_preprocessing`에 기록한다. 작은 객체 누락이
늘어날 수 있으므로 속도만 보고 축소 크기를 선택하지 않는다.

```bash
.venv/bin/python evaluation/run_gguf_benchmark.py \
  --model lfm25_450m --image data/images/03_aihub_person_box_frame_025470.jpg \
  --image-max-edge 512 --output-root results/gguf_single_512
```

### Batch Benchmark

```bash
cd /home/hana/Desktop/vlm
for model in lfm25_450m qwen35_08b qwen3vl2b cosmos2_2b; do
  .venv/bin/python evaluation/run_gguf_benchmark.py \
    --model "$model" --dataset data \
    --image-manifest data/representative_images.json \
    --max-new-tokens 128 \
    --output-root results/representative_12_20261002_gguf
done
```

위 출력 폴더는 당시 실험 기록이다. 재실행 시 `--output-root`를 새 경로로
지정해서 기존 원본 결과와 로그를 덮어쓰지 않는다.

이미지 원본·Prompt·생성 상한을 동일하게 사용하고, 모델 서버는 Batch당 한 번만
로드한다. 모델 기본 채팅 템플릿을 사용하며 원본 추론 태그도 삭제하지 않고 저장한다.
샘플링은 temperature=0, 캐시 재사용은 `cache_prompt=false`다. 각 요청의 이전 대화는
전달하지 않는다. 컨텍스트 4096, 스레드 4, 이미지 토큰 최소 256/최대 768을 지정하되
이미지 토큰 옵션은 동적 해상도 모델에만 적용되므로 모델별 실제 전처리는 다를 수 있다.
서버 시작 준비 시간이 `load_latency_ms`이고 다운로드는 제외한다. 별도 워밍업은
하지 않으므로 첫 이미지의 초기 실행 비용은 Batch 결과에 포함된다.

Qwen3.5-0.8B만 `chat_template_kwargs.enable_thinking=false`를 명시한다.
[공식 모델 카드](https://huggingface.co/Qwen/Qwen3.5-0.8B#quickstart)의 기본 non-thinking
동작을 맞추기 위한 설정이며 Prompt는 바꾸지 않는다. 초기 GGUF 템플릿은 thinking을
켜서 128토큰 동안 생각 과정만 출력했다. 해당 단일 결과와 중단 전 Batch 2장 결과는
`qwen35_08b/thinking_initial.json`으로 보존하고 최종 Batch 수치에 섞지 않는다.
다른 모델의 채팅 템플릿 설정은 기본값을 유지한다.

초기 서버 교체 시 포트의 TIME_WAIT를 활성 서버로 오인한 로딩 오류도 있었다.
SO_REUSEADDR를 적용해 보정했으며 초기 오류 JSON은 각 모델 폴더의
`startup_port_failure.json`에 보존했다. 해당 오류는 모델의 추론 실패율로 산정하지 않는다.

추가 저장 항목:

- `runtime`, `weight_format`: 실행 엔진과 실제 가중치 형식
- `finish_reason`: 정상 종료 또는 생성 상한 종료 여부
- `prompt_tokens`, `generated_tokens`: 서버가 반환한 토큰 수
- `generation_latency_ms`: 서버의 decode 시간. PyTorch `model.generate`와 범위가 다름
- `server_response`: 상세 서버 응답과 timings. JSON에만 저장
- `server.log`, `server_command.json`: GPU 로딩·전처리 로그와 실제 실행 명령

외부 서버의 메모리를 Python의 PyTorch allocator로 재지 않으므로
`peak_cuda_memory_gib`와 `inference_latency_ms`는 null이다. 가중치 저장소·리비전과
런타임 빌드 커밋도 JSON에 기록한다. 기존 PyTorch와 새 런타임의 속도 차이를 전부
모델 자체 차이로 해석하면 안 된다. 실행 성공률은 정확도가 아니다.

### 2026-10-02 추가 네 후보의 젯슨 실측

각 후보의 단일 이미지 테스트와 같은 선정 목록 12장 Batch를 실제 실행했다.
아래 수치는 최종 Batch의 결과만 사용한다. 초기 포트 오류와 Qwen3.5 thinking
설정 확인용 실행은 제외했다. 모든 Batch에서 모델 서버를 한 번만 로드했고,
12개 요청 모두 이전 Prompt 캐시를 재사용하지 않았다(`timings.cache_n=0`).

| 항목 | LFM2.5-VL-450M | Qwen3.5-0.8B | Qwen3-VL-2B | Cosmos-Reason2-2B |
| --- | ---: | ---: | ---: | ---: |
| 실행 성공 / 평가 이미지 | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
| 평균 전체 Latency | 10.120초 | 19.035초 | 22.893초 | 21.620초 |
| 중앙값 전체 Latency | 11.144초 | 19.478초 | 23.876초 | 23.894초 |
| 최소~최대 전체 Latency | 4.245~14.278초 | 17.862~19.783초 | 20.347~24.934초 | 8.467~24.935초 |
| 평균 서버 decode 시간 | 5.129초 | 16.122초 | 16.437초 | 15.157초 |
| 캐시 사용 서버 준비 시간 | 1.539초 | 4.555초 | 6.570초 | 6.067초 |
| 평균 생성 토큰 수 | 97.3 | 128.0 | 128.0 | 117.9 |
| 생성 상한 종료(`length`) | 3 / 12 | 12 / 12 | 12 / 12 | 11 / 12 |
| 실제 입력 토큰 수 범위 | 467~2844 | 475~795 | 465~785 | 465~785 |

실측 장비는 Jetson Orin NX 16GB이며 Orin Nano 8GB의 실측으로 표현하지 않는다.
전력 모드는 기존 15W를 유지했다. GPU 클럭 고정이나 JetPack 업그레이드는 하지
않았다. 런타임은 llama.cpp 0.5.0-dev, 커밋
`fb4b2737a808a3fb7c2117a498f43815dc9be53e`, GCC 9.4 / CUDA 11.4 빌드다.
CUDA0 Orin 장치 인식과 추론 중 GR3D 사용을 확인했다. 런타임 소스는 수정하지
않았고 기존 torch 2.1.0a0+41361538.nv23.06 / Transformers 4.46.3도 유지했다.

주의할 점:

- Cosmos의 평균은 11번 이미지에서 7토큰으로 잘못 답한 빠른 응답을 포함한다.
  이 때문에 Qwen3-VL보다 낮은 평균을 Cosmos의 성능 우위로 해석하면 안 된다.
  두 모델의 중앙값은 각각 약 23.9초였다.
- LFM은 이미지 분할로 일부 입력이 2844토큰이었다. CLI의 이미지 토큰 상한 768이
  모든 모델의 전체 입력 토큰을 768 이하로 제한하는 것은 아니다. 모델별 전처리가
  다르므로 이 결과는 현재 실행 설정의 비교이며 동일 연산량의 모델 비교가 아니다.
- Qwen3.5는 non-thinking으로 설정해도 빈 `<think></think>` 태그를 반환했다.
  이 태그를 임의로 제거하지 않고 원문과 생성 토큰 수에 그대로 보존했다.
- 생성 상한에 자주 도달했고 일부 답변은 첫 번째 객체 목록에서 끝났다. 이 수치로
  완결된 답변의 처리 시간이나 최적 설정의 성능을 대신하지 않는다.
- 장시간 안정성, 영상 시계열 추론, Cosmos 전용 reasoning Prompt, RAG를 시험한
  결과가 아니다. 정확도·환각률의 정량 점수도 산출하지 않았다.

원본 이미지와 응답을 대조한 주요 관찰:

- LFM: 03번의 안전모·상자와 04번 지게차는 설명했지만, 01번의 이동·밀기 동작을
  단정했다. 05번의 팔레트잭 구분도 부족했고 07번은 conveyor belt를 언급했다.
  06~07번 원거리 AMR을 명확하게 식별하지 못했다.
- Qwen3.5: 03번의 작업자·상자·선반·소화기를 설명했다. 05번에서는 장비 위의
  사람을 언급하고, 12번에서는 블러 영역을 camera 또는 sensors로 추측했다.
  12장 모두 생성 상한에 도달해 충분한 장면 설명을 끝내지 못했다.
- Qwen3-VL: 03번의 작업자·상자·소화기와 05번의 electric pallet jack을 언급했다.
  02·05번에는 객체 설명 반복이 있었다. 07번에서는 AGV를 언급했지만 이동 중이라고
  추측했고, 12번의 블러 영역을 AMR의 head일 수 있다고 설명했다.
- Cosmos: 03번에서 작업자·상자와 얼굴 블러를 설명했지만, 01번 장비를 AGV로
  단정하고 이동 중이라고 추측했다. 05번에서는 작업 준비·완료 상태를 추측했다.
  11번은 문과 안내판이 보이는 저조도 사진인데 `There are no objects present.`로
  답했다. 12번에서도 블러로 가려진 영역의 종류·역할을 단정하는 설명이 있었다.

이번 조건에서 LFM의 평균 전체 시간이 가장 짧았지만, 이것만으로 최종 모델을
선정하지 않는다. 현재 설정 그대로 상시 분석용 성능을 충족한다고 판정하지 않는다.
다음 비교는 핵심 객체 중심의 짧은 공통 Prompt, 출력 길이와 입력 해상도 조정,
모델별 권장 생성 설정을 각각 구분한 실험이 필요하다. 12장은 초기 비교용이며
향후 정답 기준이 있는 더 큰 평가 목록과 반복 측정으로 확인해야 한다.

최종 Batch 파일:

- [LFM2.5 JSON](../results/representative_12_20261002_gguf/lfm25_450m/predictions.json)
- [Qwen3.5 JSON](../results/representative_12_20261002_gguf/qwen35_08b/predictions.json)
- [Qwen3-VL JSON](../results/representative_12_20261002_gguf/qwen3vl2b/predictions.json)
- [Cosmos JSON](../results/representative_12_20261002_gguf/cosmos2_2b/predictions.json)

각 폴더의 `benchmark.csv`와 서버 로그도 로컬 PC와 젯슨에 보관했다. 단일 이미지
결과는 `results/gguf_single/<model>/predictions.json`이다. 최종 JSON의 PC·젯슨
SHA-256 일치, 48개 응답의 JSON/CSV 일치, 기존 Batch와 공통 Prompt·이미지 순서
일치, Python 3.8 구문 및 실제 import/CLI 실행을 검증했다. 평가 종료 후 시작했던
서버는 모두 종료했으며 다른 서비스를 종료하거나 전력 설정을 변경하지 않았다.
