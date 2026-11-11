# AMR 영상 상황 인식 VLM

AMR 앞쪽 카메라 영상을 보고 경로가 막혔는지, 경로 안에 사람이 있는지 판단하는 프로젝트.
IPC가 카메라와 화면을 맡고, Jetson의 VLM(Qwen3-VL-2B)이 판단한다. 두 장비는 ROS 2로 통신한다.

지금은 RGB 영상 판단까지만 한다. AMR 주행 제어는 하지 않는다.

## 구성

```
Gemini 335L 카메라
      │ USB 3
      ▼
IPC (Ubuntu 24.04, ROS 2 Jazzy)  ── 영상 ──▶  Jetson Orin NX 16GB (J4012)
  카메라 수집, 화면 표시          ◀── 결과 ──  Qwen3-VL-2B INT4 AWQ
  amr_detection 결과 중계                      TensorRT Edge-LLM 0.11
```

- IPC 프로그램: [scripts/ipc_vlm.py](scripts/ipc_vlm.py)
- Jetson 프로그램: [scripts/jetson_vlm.py](scripts/jetson_vlm.py)
- 둘 다 ROS 2 패키지 `vlm_bridge`로 빌드하고 `ros2 launch`로 실행한다.
- 객체탐지 프로젝트 [amr_detection](https://github.com/han020423/amr_detection)과 카메라를 같이 쓸 수 있다.

## 실행

### Jetson

```bash
cd /home/hana/Desktop/vlm
source /opt/ros/jazzy/setup.bash
source ros2_install/setup.bash
ros2 launch vlm_bridge jetson.launch.py
```

`MODEL_READY`가 나오면 준비된 것이다.

기본 구성(11/09): 질문 `vlm_path`, 박스 정보 `objects`, 물체 노드 켬(`config/jetson_objects.yaml` = A2, 사람 박스 통째로 빼기).
IPC는 `camera_source:=ros depth_enable:=true detections_enable:=true`로 깊이와 amr 박스를 보내야 물체 노드가 돈다.
등록 갤러리는 IPC가 Jetson으로 보낸다. 기본 폴더는 설정 `ipc.registry_path`(`~/rag_test/gallery_dinov2_cam_clean`, amr과 같은 갤러리)이고 다른 폴더는 `registry_path:=<갤러리 폴더>`. 폴더가 없으면 경고만 내고 등록 이름 없이 동작한다. 예전 구성은 `query_set:=path512_v2 detections_source:=detections objects_enable:=false`.

깊이 물체는 IPC에서 만든다(11/11 기본 `objects_source: ipc`, IPC `config/ipc_vlm.json`과 Jetson `config/jetson_objects.yaml` 둘 다).
- IPC amr 노드가 물체 후보·추적 번호(o<n>)와 칸 번호 영상(`/amr/vision/object_labels`, sensor_msgs/Image 16UC1 160×120)을 내고, IPC 화면은 amr 박스를 바로 그린다.
- Jetson 물체 노드는 깊이로 다시 묶지 않고 나누기·합치기·등록 이름만 판단해 `/vlm_live/object_hints`(amr_vision_msgs/ObjectHintArray)로 돌려준다(`src/objects/ipc_mode.py`). amr 노드 설정은 `hints_enable: true`, `registry_enable: false`.
- Jetson에는 amr 저장소의 `ros_ws/src/amr_vision_msgs`를 복사해 같은 install에 빌드한다:
  `colcon build --base-paths . <amr_vision_msgs 폴더의 상위> --packages-up-to vlm_bridge ...`
- 예전 방식(Jetson이 깊이로 묶음, A2)은 launch `objects_source:=depth`(IPC·Jetson 둘 다).
- 근거(11/10 기록 같은 장면): 박스 5.42 vs A2 5.72/프레임, 큰 박스 0.205 vs 0.286, Jetson 처리 중앙 52.6 vs 63.1ms. 개발 PC 실시간 박스 지연 중앙 0.21~0.23초(예전 노트북 Wi-Fi 깊이 물체 0.54초). `results/ipc_mode_20261111`.

큰 VLM(4B) 상황 판단은 `situation_enable:=true`로 켠다(기본 꺼짐, 온도 확인 중). 3초 간격(`situation_interval:=`), 정상/이상 기준은 설정 `jetson.situation_status`
(`amr` = 사람·짐 위험 + AMR 이동 방해, 기본). 결과는 `/vlm_live/situation`, 이상이면 IPC가 같은 내용은 한 번만 `/vlm_live/event`로 내고 결과 폴더 `events/`에 사진과 문장을 저장한다.
상대 IPC 주소가 설정 파일(`config/ipc_vlm.json`의 `jetson_peer`)과 다르면 `peer:=<IPC 주소>`를 붙인다.

### IPC

amr_detection과 카메라를 같이 쓸 때는 터미널 3개에서 순서대로 실행한다.

```bash
ros2 launch vlm_bridge camera.launch.py
ros2 launch amr_vision vision.launch.py
ros2 launch vlm_bridge ipc.launch.py camera_source:=ros
```

VLM만 쓸 때는 `ros2 launch vlm_bridge ipc.launch.py` 하나만 실행한다. 이때는 IPC 프로그램이 카메라를 직접 연다.

설치, 방화벽, 문제 해결은 [IPC 설치 안내](packaging/ipc/README.txt)에 있다.

### IPC 처음 설치

```bash
git clone https://github.com/han020423/vlm.git ~/vlm_git
cd ~/vlm_git
bash packaging/ipc/setup_ipc.sh 192.168.0.26
```

갱신할 때는 `git pull` 후 `setup_ipc.sh 192.168.0.26 --skip-packages`를 실행한다.

## 질문 모드

Jetson을 실행할 때 `query_set:=`으로 고른다.

| query_set | 묻는 것 | 필요한 것 |
| --- | --- | --- |
| `path512_v2` | 사람, 운반장비, 경로 | `detections_source:=detections objects_enable:=false` |
| `vlm_amr_v1` | 경로, 바닥 위험물, 가장 가까운 사람의 위치 | amr과 IPC 모두 `detections_enable:=true` |
| `vlm_amr_v2` | 경로, 진행 통로 안의 사람 | amr 바닥 평면, IPC `detections_enable:=true` |
| `vlm_path` (기본) | 경로, 이름 없는 가까운 물체 카테고리(사람·장비는 amr·물체 노드 결과 사용) | 카테고리는 `detections_source:=objects`, 물체 노드(기본으로 켜짐) |

`path512_v2`에서는 `output_mode:=sentence`(영어 문장 설명)와 `output_mode:=append_summary`(세 상태와 요약)도 쓸 수 있다(위 예전 구성 인자와 함께).

## ROS 토픽

domain 61, 접두사 `/vlm_live`를 쓴다.

| 토픽 | 방향 | 내용 |
| --- | --- | --- |
| `/vlm_live/image/compressed` | IPC → Jetson | 카메라 영상 |
| `/vlm_live/result` | Jetson → IPC | 판단 결과 (JSON 문자열) |
| `/vlm_live/status` | Jetson → IPC | 동작 상태 |
| `/vlm_live/detections` | IPC → Jetson | amr 탐지 결과 중계 (`vlm_amr_v1`, `v2`) |
| `/vlm_live/floor_plane` | IPC → Jetson | amr 바닥 평면 중계 (`vlm_amr_v2`) |
| `/vlm_live/depth/compressed`, `/vlm_live/camera_info`, `/vlm_live/walls` | IPC → Jetson | 깊이·카메라 정보·amr 벽 중계 (물체 노드) |
| `/vlm_live/objects` | Jetson → IPC | 물체 노드 결과 (깊이 물체·등록 이름) |
| `/vlm_live/situation`, `/vlm_live/situation_status` | Jetson → IPC | 큰 VLM 상황 판단 결과·상태 |
| `/vlm_live/event` | IPC 발행 | 이상 이벤트 (같은 이상은 한 번, 내용이 바뀌면 다시) |

결과의 `success=true`는 처리가 끝났다는 뜻이다. 판단이 맞았다는 뜻은 아니다.

## Jetson 환경

| 항목 | 값 |
| --- | --- |
| 장치 | J4012 (Jetson Orin NX 16GB) |
| OS | Ubuntu 24.04, JetPack 7.2, L4T 39.2.0 |
| 추론 | TensorRT Edge-LLM 0.11.0, Python 3.12 `.venv-edgellm` |
| 모델 | `Qwen/Qwen3-VL-2B-Instruct` INT4 AWQ (리비전 `89644892`) |
| 전력 | 40W 모드 |
| 입력 | 긴 변 512px로 줄인 전체 프레임 |
| 작업 경로 | `/home/hana/Desktop/vlm` |

## 폴더

| 폴더 | 내용 |
| --- | --- |
| `src/` | 질문 문구, 출력 해석, 통로 계산 등 공통 코드 |
| `scripts/` | IPC·Jetson 실행 프로그램, 단일 이미지 시험(`test_edgellm.py`) |
| `launch/`, `config/` | ROS 2 실행 설정, IP·카메라 설정 |
| `packaging/` | IPC 설치 스크립트와 설치 안내 |
| `evaluation/` | 평가, 채점, 비교 스크립트 |
| `data/` | 정답과 프롬프트 (json, txt만 Git에 있음) |
| `reports/` | 날짜별 실험 기록과 보고서 |
| `models/` | 모델과 엔진 (Git 제외, 출처 기록 json만 있음) |

## 평가

사용자가 확정한 110장(사진 50장, 영상 캡처 60장)으로만 평가한다.

- 사진 50장: `data/evaluation50_states_confirmed_20261014/annotations_user_review_20261016.json`
- 영상 캡처 60장: `data/video_binary_holdout_20261015/annotations_user_review_20261016.json`

이미지 파일은 Git에 없고 개발 PC의 `data/`에만 있다.

## 모델 파일

`models/`는 용량(약 9.7GB) 때문에 Git에 올리지 않는다.
다시 만드는 방법과 원본 리비전, 해시는 [모델 재생성](reports/model_rebuild.md)에 있다.
AWQ 양자화는 다시 하면 결과가 조금 달라질 수 있으므로, 가능하면 백업본을 복원한다.

## 문서

- [실험 기록 목록](reports/README.md)
- [예전 README 원문](reports/readme_archive_2026-10.md): 10월 실험 결과와 명령
- [ROS 2 실행 기록](reports/ros2_launch_2026-10-20.md)
- [IPC 설치 안내](packaging/ipc/README.txt)
