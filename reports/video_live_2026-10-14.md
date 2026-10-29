# AIHub 영상 실시간 VLM 데모

Jetson에 연결한 모니터에서 영상 창을 띄우고 같은 Jetson의 터미널에 사람·운반장비·경로 상태와 추론시간을 출력한다.
영상은 객체탐지 테스트 `aihub_S_I_051_conf020_v1`에 사용한 **원본 S_I_051**을 복사했다.
박스가 그려진 YOLO 결과 영상은 입력하지 않는다. 원본과 복사본의 SHA-256을 비교한 출처 기록은 `data/videos/source.json`에 있다.

## 실행

Jetson 데스크톱의 터미널에서:

```bash
cd /home/hana/Desktop/vlm
bash scripts/run_video_vlm.sh
```

Jetson 시스템 OpenCV는 NumPy 1 ABI로 빌드되어 기존 Edge-LLM 환경의 NumPy 2.2.6과 충돌했다.
영상용 [OpenCV 4.11.0.86 공식 ARM64 패키지](https://pypi.org/project/opencv-python/4.11.0.86/)를
`.cache/video/python`에 `--no-deps`로 설치하고 실행 스크립트에서만 우선한다. 기존 NumPy·TensorRT 패키지는 변경하지 않는다.
처음 수동 설치하는 경우 다음 명령을 실행한다:

```bash
.venv-edgellm/bin/python -m pip install --only-binary=:all: --no-deps --target .cache/video/python opencv-python==4.11.0.86
```

- 기본 영상: `data/videos/S_I_051_Video.mp4` (3840×2160, 10fps, 17,969프레임, 약 29분 57초).
- 모델: 기존 `models/qwen3vl2b_int4_awq_128`, Qwen3-VL-2B-Instruct INT4 AWQ W4A16, group 128.
- 기존 `models/edgellm` 엔진 캐시를 재사용한다. 없으면 SDK가 엔진을 준비하므로 초기 로딩이 오래 걸릴 수 있다.
- 입력은 전체 프레임을 RGB로 변환해 긴 변 최대 512px로 LANCZOS 축소한 PNG다. 종횡비를 유지한다.
- 기존 original 프롬프트와 `p=...;e=...;r=...` 문법을 그대로 사용한다. temperature 0 / seed 1 / 생성 상한 128 / 시각 토큰 상한 768 / context 재사용 없음.
- 모델은 한 번 로드한다. RAG와 YOLO 입력은 없다.
- Q, Esc, 창 닫기, 터미널 Ctrl+C로 종료한다. 마지막 처리 중인 응답을 회수하므로 종료까지 수 초 걸릴 수 있다.

다른 시각에서 시작하거나 반복:

```bash
bash scripts/run_video_vlm.sh --start-seconds 600
bash scripts/run_video_vlm.sh --loop
bash scripts/run_video_vlm.sh --headless --duration 8
```

OpenCV의 GStreamer 지원과 Jetson 플러그인이 있는 H.264 환경에서는 원본 크기의 하드웨어 디코딩을 선택할 수 있다:

```bash
bash scripts/run_video_vlm.sh --decoder gstreamer
```

이 선택은 `nvv4l2decoder → nvvidconv`를 사용한다. 지원되지 않으면 명시적으로 실패하며 자동으로 다른 디코더를 선택하지 않는다.
GStreamer 실행은 시작 위치 이동의 지원 여부를 점검하며 반복 재생은 지원하지 않는다. 기본 OpenCV 실행은 반복 재생을 지원한다.

## 재생과 출력

재생 프로세스는 원본 FPS로 영상 시계를 진행한다. 추론 프로세스는 별도로 GPU 모델을 소유한다.
모델이 다음 입력을 요청할 때 최신 표시 프레임 하나만 전달한다. 모든 10fps 프레임을 추론하지는 않는다.
표시가 늦으면 오래된 표시 프레임을 건너뛰어 시간을 따라잡으며 건너뛴 수를 기록한다.
따라서 느린 추론이 영상 전체를 느리게 재생하게 만들거나 대기 프레임을 계속 쌓게 하지 않는다.

터미널에는 분석한 **영상 시각·프레임 번호·반복 회차**, 한국어 상태, 모델 원문, 세 가지 지연이 출력된다.

```text
[0001] 영상 0.00s (프레임 0, 회차 1) | 사람: ... | 운반장비: ... | 경로: ...
       p=...;e=...;r=... | 추론 ...ms | 전처리+추론+후처리 ...ms | 프레임→출력 ...ms
```

추론은 `model.chat()` 호출 시간이다. 전체 파이프라인은 worker에서 RGB/축소/PNG/Base64 준비부터 응답 검증까지다.
프레임→출력은 디코딩한 프레임을 얻은 시점부터 큐 전송·전처리·추론·검증을 거쳐 터미널 출력 준비까지다.
영상 파일 디코딩 자체, 모델 로딩, 디스크 로그 저장, 화면 갱신 완료 시간은 이 수치 밖이다.
화면 상단에는 현재 영상 시각과 마지막 분석 시각·시차·모델 원문을 함께 표시한다.
추론 실패는 실패로 출력하며 이전 정상 결과를 새 판단으로 재사용하지 않는다.

## 로그와 검증

매번 새 `results/video_live/날짜_시각_마이크로초` 폴더를 만든다.

| 파일 | 내용 |
| --- | --- |
| `session.json` | 모델·프롬프트·입력·디코더·FPS·로딩·종료 집계 |
| `responses.jsonl` | 응답별 프레임·영상 시각·원문·검증 상태·전처리 해시·실측 지연 |
| `model.log` | SDK 로딩·네이티브 GPU 로그·추론 오류 상세 |
| `live_status.json` | 실행 중 최신 결과와 재생 진행 상태 |
| `preview.jpg` | 영상 창에 첫 응답이 표시된 이미지; 데스크톱 전체 스크린샷은 아님 |

`evaluation/test_video_live.py`는 10fps 합성 영상에 1.1초 지연의 **mock** 추론기를 연결해 영상 시계 진행, 최신 프레임 선택,
512px 종횡비 유지, 지연 측정, 프로세스 종료를 검증한다. Mock의 unknown 출력은 실제 모델 응답이나 GPU 성능이 아니다.
Windows에서 원본 4K 영상도 별도 mock으로 디코딩·재생 시계·최신 입력 흐름을 확인했다.
실제 Jetson AWQ 검증도 완료했다. 전송한 2.85GB 원본의 SHA-256을 PC 복사본과 대조했고,
기존 TensorRT AWQ 엔진이 정상 로딩된 네이티브 로그를 보존했다.

| 실행 | 응답 | 추론 평균 | 전처리+추론+검증 평균 | 프레임→출력 평균 |
| --- | ---: | ---: | ---: | ---: |
| 8초 headless 원본 영상 | 8/8 성공 | 553ms | 907ms | 1100ms |
| 실제 데스크톱 실행 중 첫 71건 | 71/71 성공 | 488ms | 838ms | 933ms |

첫 요청을 포함한 실제 측정이다. Headless는 8.000초 동안 79프레임을 처리하고 늦은 표시 프레임 1개를 건너뛰었다.
데스크톱 스냅샷은 영상 시각 64.3초까지 진행하면서 642프레임을 처리했고 마지막 분석 입력은 63.5초다.
프레임→출력 최대는 headless 1535ms, 데스크톱 표본 1521ms로 모든 요청이 1초 이내인 것은 아니다.
출력 성공은 사람·장비·경로 판단의 내용 정확도가 아니다. 영상 정답 주석에 대한 정확도 평가는 하지 않았다.

원본은 `results/video_live/jetson_awq_smoke_20261014`와 `results/video_live/jetson_desktop_20261014`에 저장했고,
`evaluation/verify_video_live.py`가 동일 프롬프트·AWQ 설정·상태 파싱·단조 증가 프레임·512px·지연 범위를 검산했다.
검산 결과는 `results/video_live/verification_20261014.json`이다.
데스크톱 실행은 `display_ready=true`와 실제 영상 창 표시 이미지 `preview.jpg`를 확인했다.
초기 전체 화면 캡처는 Jetson의 기존 화면 잠금 때문에 검은 화면이었으며, 사용자에게 물리 화면 잠금 해제를 요청했다.
마지막 상태 점검에서는 영상 시각 287초까지 진행하며 실제 응답 311건·실패 0건이었다.
SSH 점검 연결은 종료했고, GNOME 터미널에서 실행한 영상 프로그램은 계속 실행하도록 두었다.

이 프로그램은 영상 파일 데모다. IPC 수신·RAG·ACS 연동의 구현 완료나 기존 경로 판단 정확도 개선을 뜻하지 않는다.

## Windows에서 설치·실행 보조

`scripts/deploy_video_jetson.py`는 기존 공개키를 고정하여 SSH로 연결하고 새 프로그램·영상 복사본을 Jetson에 보낸다.
기존 상태 파서·프롬프트의 해시를 확인하고 영상 해시도 대조한 뒤 8초 headless 실제 추론을 실행한다.
검증을 통과하면 Jetson 데스크톱의 터미널에서 데모를 시작한다. Windows로 영상 스트림을 보내지 않는다.
SSH 비밀번호는 별도 Windows 터미널에서 숨김 입력으로 받고 저장하지 않는다.
`scripts/launch_video_desktop.py`는 현재 사용자의 GNOME 세션에서 DISPLAY·XAUTHORITY를 찾아 실행하므로
이번 Jetson의 `:1`처럼 화면 번호가 달라도 동작한다.
