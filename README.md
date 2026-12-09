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
2B 경로 질문은 11/12부터 껐고 11/16 옵션·코드도 지웠다. 2B는 이름 없는 물체 분류만 묻고 막힘은 amr 점구름 판정이 본다. 같은 993프레임에서 2B 처리 중앙 320→114 ms, 분류 1,341개 모두 같음(`results/path_question_20261112`).
2B 물체 분류는 11/13부터 IPC 추적 번호(o<n>)마다 기억한다(`category_once:=on` 기본, 끄려면 `off`). 두 번 같은 답이면 끝, 다르면 3번째로 다수결로 정하고 그 뒤로는 묻지 않는다. 나눈 조각(o12-1)은 매번 묻고, 10초 안 보인 번호는 잊는다. 같은 993프레임에서 질문 1,341→689, 프레임당 평균 160→80 ms, 번호 다수결과 같은 분류 91.6→95.3%. 약점: 추적 번호가 다른 물체로 옮겨 가면 처음 분류가 남는다.
IPC가 깊이와 amr 박스를 보내야 물체 노드가 돈다(`ipc.launch.py` 기본값 `camera_source:=ros depth_enable:=true detections_enable:=true`, 11/13부터).
등록 갤러리는 IPC가 Jetson으로 보낸다. 기본 폴더는 설정 `ipc.registry_path`(`~/rag_test/gallery_dinov2_cam_clean`, amr과 같은 갤러리)이고 다른 폴더는 `registry_path:=<갤러리 폴더>`. 폴더가 없으면 경고만 내고 등록 이름 없이 동작한다. 예전 구성은 `query_set:=path512_v2 detections_source:=detections objects_enable:=false`.

깊이 물체는 IPC에서 만든다(11/11 기본 `objects_source: ipc`, IPC `config/ipc_vlm.json`과 Jetson `config/jetson_objects.yaml` 둘 다).
- IPC amr 노드가 물체 후보·추적 번호(o<n>)와 칸 번호 영상(`/amr/vision/object_labels`, sensor_msgs/Image 16UC1 160×120)을 내고, IPC 화면은 amr 박스를 바로 그린다.
- IPC 화면(11/17, `ipc.display_sync: amr` 기본): amr 결과가 올 때마다 그 결과의 촬영 시각(header.stamp) 사진을 찾아 상자·등록 이름·나눈 조각을 함께 그린다(amr 창과 같은 방식). 상자가 영상과 맞는 대신 화면이 약 0.5초 늦고, 갱신은 amr 결과 수만큼이다. amr 결과가 1초 넘게 없으면 최신 영상에 'amr 결과 없음'을 쓴다. 예전처럼 최신 사진에 가장 최근 결과를 겹치려면 `display_sync:=latest`. 글자 패널의 2B·4B 판단에는 몇 초 전 사진인지 적는다.
- IPC 화면 정리(11/18): amr 창과 같은 그림. 같은 촬영 시각의 amr 3D 상자(`/amr/vision/objects3d`, 없으면 사각형)·분할 색칠(`object_labels`)·바닥·벽, 글씨·색도 amr 창과 같음(YOLO `person 0.87 ID:3 2.0m` 초록, 등록 `registered:kiosk 0.66 1.5m` 보라, 장애물은 거리만). 키: B 상자, O 3D/사각형, L 분할, N 글씨, F 3m 밖, W 바닥·벽, P 통로, D 깊이, T 지나온 선, S 지금 화면·결과 저장(`snapshots/`). 오른쪽 패널은 앞길 → 최근 이벤트(ACS 전송) → 4B → 물체 → 시스템(amr 처리·촬영→YOLO·→화면·→2B ms, Jetson, ACS). amr 창(`show_window:=true`)은 디버그할 때만.
- Jetson 물체 노드는 깊이로 다시 묶지 않고 나누기·합치기·등록 이름만 판단해 `/vlm_live/object_hints`(amr_vision_msgs/ObjectHintArray)로 돌려준다(`src/objects/ipc_mode.py`). amr 노드 설정은 `hints_enable: true`, `registry_enable: false`.
- Jetson에는 amr 저장소의 `ros_ws/src/amr_vision_msgs`를 복사해 같은 install에 빌드한다:
  `colcon build --base-paths . <amr_vision_msgs 폴더의 상위> --packages-up-to vlm_bridge ...`
- 예전 방식(Jetson이 깊이로 묶음, A2)은 launch `objects_source:=depth`(IPC·Jetson 둘 다).
- 근거(11/10 기록 같은 장면): 박스 5.42 vs A2 5.72/프레임, 큰 박스 0.205 vs 0.286, Jetson 처리 중앙 52.6 vs 63.1ms. 개발 PC 실시간 박스 지연 중앙 0.21~0.23초(예전 노트북 Wi-Fi 깊이 물체 0.54초). `results/ipc_mode_20261111`.

큰 VLM(4B) 상황 판단은 `situation_enable:=true`로 켠다(기본 꺼짐, 온도 확인 중). 3초 간격(`situation_interval:=`), 정상/이상 기준은 설정 `jetson.situation_status`
(`amr_cable` 기본 = 사람·짐 위험 + AMR 이동 방해, 평평한 전선은 정상 / `amr` = 전선 줄 없는 11/09판). 결과는 `/vlm_live/situation`, 이상이면 IPC가 같은 내용은 한 번만 `/vlm_live/event`로 내고 결과 폴더 `events/`에 사진과 문장을 저장한다.
2B 물체 분류 거리(11/16): 3.0→4.0 m 안 이름 없는 물체를 묻는다(`src/vlm_amr_queries.py` NAME_MAX_M). 같은 993프레임에서 질문 +15%, 프레임당 +9 ms, 3~4 m에서 새로 분류된 96개 중 사람 1(멀수록 문·AMR을 "물건"으로 잘못 보는 경우가 조금 늘어남).
4B 판단 기준(11/17): `jetson.situation_status: amr_strict4`. 사람이 지금 와서 조치해야 할 때만 이상(쓰러진 사람, 흩어진 짐, 바닥의 액체, 넘어진 의자·가구, 연기·불, 기운 적재, 길을 가로지른 차단물)이고 바닥의 작은 물건 하나·전선·받침대·기둥·제자리 장비·서 있는 로봇·지나가는 사람은 정상. 11/13·11/16·11/17 시험 207장면에서 이상 32→7(누운 사람·넘어진 의자는 잡음), 쓰러짐 10·위험 14장면은 사람 모두 맞음, 차단물 2장면을 '안전용'으로 보고 놓침(길 막힘은 amr 판정이 잡음). 비교 `evaluation/run_status_compare.py`, 결과 `results/status_cmp_20261117`. 예전 기준은 설정에서 `amr_cable`로 되돌린다.
4B 설정(11/16): 판단 기준 `amr_cable`(11/17에 amr_strict4로 바뀜, 바닥에 평평하게 깔린 전선은 정상. 11/13 시험 61장면에서 전선 이상 8→4, 넘어진 사람·의자·막힘은 그대로), 묻는 방식 `jetson.situation_schedule: continuous`(앞 질문이 끝나면 바로 다음, 예전 `tick`은 3초 차례마다·바쁘면 건너뜀이라 실제 약 6초). launch `situation_schedule:=tick`으로 되돌린다.
Jetson 온도는 launch와 함께 자동 기록한다(`scripts/jetson_thermal.py`, 결과 폴더 `thermal_<시각>/thermal.jsonl`, 2초마다 온도·팬·전력, `/diagnostics` jetson_thermal, tj 95°C 경고·99°C 오류). 끄려면 `thermal_enable:=false`.
막힘 이벤트의 시작 신호는 고른다(11/25): `block_trigger` stop(기본) / path_block. launch `block_trigger:=path_block`, 환경변수 `VLM_BLOCK_TRIGGER`, 설정 `ipc.block_trigger`(launch > 환경변수 > 설정).
**정지 신호가 없는 곳(노트북·리프트형·재생 시험)은 path_block으로 켜야 막힘 이벤트가 나간다.** 10초 동안 신호를 못 받으면 경고를 한 번 낸다.
- stop: 제어의 정지 완료 신호 `/amr/safety/deceleration_stopped`·`/amr/safety/emergency_stopped`(std_msgs/Bool 10Hz, True = 실제로 멈춤, False = 다시 운전 준비됨)를 받는다(`src/blocking.StopBlockEvents`).
  - blocked: 둘 중 하나 False → True면 바로(사진 두 장). still_blocked: True가 이어지면 30초마다. cleared: 둘 다 False가 1초(`ipc.stop_clear_s`) 이어지면. 감속 → 긴급 전환이 그 1초 안이면 같은 막힘.
  - 1초(`ipc.stop_stale_s`) 넘게 안 오는 신호는 모름. 아는 True가 없고 하나라도 모름이면 새 이벤트를 내지 않는다(막힘 중이면 그대로 붙잡음). 다시 와서 True면 같은 막힘, 둘 다 False면 1초 뒤 cleared. 막힘이 아니던 중 끊겼다가 True로 돌아오면 새 막힘.
  - 켤 때 이미 멈춰 있으면 그 정지는 이벤트를 내지 않는다.
  - 거리·막은 물체는 1초 안에 온 amr 막힘 판정(CLEAR 아님)에서 가져온다. 감속·긴급 구분(stop_type)은 IPC 기록(`events/…/events.jsonl`, `stop.jsonl`)에만 남는다. 후진·센서 끊김으로 멈춘 것도 막힘으로 나간다.
  - Jetson에는 amr 메시지 대신 정지 상태로 만든 PathBlock을 `/vlm_live/path_block`으로 5Hz 보낸다(모름일 때는 마지막으로 아는 상태). Jetson 코드는 같다.
- path_block: 아래 amr 판정 방식(예전 그대로). 화면의 주의·막힘 색과 상자는 두 방식 모두 amr 판정이다.

앞길 막힘(11/13 A안, VLM·amr 합의)은 amr이 점구름으로 판정한 `/amr/vision/path_block`(amr_vision_msgs/PathBlock, 5Hz)을 IPC가 받아 이벤트로 만든다.
- amr 판정: 통로(앞 0.8 m·폭 0.9 m) 안 장애물 점 5개 이상이면 CAUTION, 그중 보이는 빈 틈 0.9 m 미만이 1초면 BLOCKED, 장애물이 카메라 사각 근처에서 사라지면 3초까지 BLOCKED 유지. 막힘 구간마다 block_id.
- IPC: 화면에 주의(노랑)·막힘(빨강)과 막은 물체(object_ids) 상자를 그리고, BLOCKED가 `ipc.block_event_s`(5초) 이어지면 `/vlm_live/event`로 blocked(사진·막은 물체 이름·2B 분류), 그 뒤 30초마다 still_blocked, 구간이 끝나면 cleared를 낸다(`src/blocking.PathBlockEvents`). 이벤트 번호는 `path-<IPC 실행 번호>-<block_id>`.
- IPC가 같은 메시지를 `/vlm_live/path_block`으로 Jetson에 중계하고, 4B 노드는 BLOCKED가 된 새 구간에서 다음 질문을 당겨 그 답을 `blocked_detail`(설명용)로 붙인다.
- amr_vision_msgs에 PathBlock이 없으면(예전 버전) 경고만 내고 막힘 이벤트 없이 동작한다. IPC·Jetson 모두 amr_vision_msgs 새 버전으로 다시 빌드해야 한다.

예전 깊이 막힘(D, 11/12, Jetson 물체 상자 방식 `scripts/jetson_block.py`)은 amr 판정으로 바뀌어 11/16 코드를 지웠다(git 053b72b까지 있음).
상대 IPC 주소가 설정 파일(`config/ipc_vlm.json`의 `jetson_peer`)과 다르면 `peer:=<IPC 주소>`를 붙인다.

### IPC

amr_detection과 카메라를 같이 쓸 때는 터미널 3개에서 순서대로 실행한다.

```bash
ros2 launch vlm_bridge camera.launch.py
ros2 launch amr_vision vision.launch.py
ros2 launch vlm_bridge ipc.launch.py
```

`ipc.launch.py` 기본값(11/13)은 이 운영 구성이다: `camera_source:=ros`, `depth_enable:=true`, `detections_enable:=true`, 깊이 물체 `objects_source` ipc(설정).
VLM만 쓸 때(IPC 프로그램이 카메라를 직접 엶)는 `ros2 launch vlm_bridge ipc.launch.py camera_source:=v4l2 depth_enable:=false detections_enable:=false`.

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
| `vlm_path` (기본) | 이름 없는 가까운 물체 카테고리(경로 질문 없음)(사람·장비는 amr·물체 노드 결과 사용) | 카테고리는 `detections_source:=objects`, 물체 노드(기본으로 켜짐) |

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
| `/vlm_live/path_block` | IPC → Jetson | 막힘 상태 (amr_vision_msgs/PathBlock): 정지 신호로 만든 것, block_trigger path_block이면 amr 판정 중계 |
| `/vlm_live/block` | Jetson → IPC | 예전 깊이 막힘 D 상태 (JSON, 기본 꺼짐) |
| `/vlm_live/event` | IPC 발행 | 4B 이상 이벤트(같은 이상은 한 번, 내용이 바뀌면 다시)와 막힘 이벤트(blocked·blocked_detail·still_blocked·cleared) |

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

## 상태 안내 LLM 노드(12/09, llm_enable)
- Jetson launch에 `llm_enable:=true`(기본 false)를 더하면 상태 안내 LLM 노드 `scripts/jetson_llm.py`가 뜬다.
  - ROS 2 액션 `/amr/llm/generate_text`(`amr_llm_msgs/action/GenerateText`)로 받는다. 이 액션은 IPC 상태 안내 노드 amr_status_voice(`llm.backend: ros_action`)가 부른다.
- 구조는 jetson_situation과 같다: 시스템 Python은 ROS, 자식 프로세스는 VLM 가상환경의 Edge-LLM이다(Qwen3-1.7B INT4, context cache).
  - 모델·엔진은 기본으로 `~/amr_status_llm/models/Qwen3-1.7B_int4_awq`·`~/amr_status_llm/engines`를 쓴다(`llm_model:=`·`llm_engines:=`로 바꿈).
- 동작
  - VLM 준비(MODEL_READY, 4B를 켰으면 SITUATION_READY까지) 뒤에 시작한다(`llm_wait_ready:=false`면 바로).
  - LLM 노드가 꺼져도 launch 전체는 끄지 않는다.
  - 로그는 화면 대신 `~/.ros/log`와 결과 폴더 `results/ipc_vlm/llm_<시각>/`(requests.jsonl·model.log·session.json)에 남긴다.
  - 두 번 켜짐은 `.cache/ipc_vlm/llm.lock`이 막는다.
- 우선순위 줄(작은 priority 먼저)을 쓰고, 대기 중인 목표는 취소하면 바로 빠진다. 생성 중인 목표는 Edge-LLM이 중간에 못 끊어 끝난 뒤 버린다.
  - 상태는 `/diagnostics` `jetson_llm`.
- 끔이면 생성 노드 목록이 예전과 같다(개발 PC 확인: jetson_vlm·objects·situation·thermal).
- 빌드: 액션 정의는 amr 저장소 `ros_ws/src/amr_llm_msgs`다. amr_vision_msgs와 같은 방식으로 같은 install에 빌드한다.
  `colcon --log-base .cache/ros2_build_log build --base-paths <amr 저장소>/ros_ws/src/amr_llm_msgs --packages-select amr_llm_msgs --build-base .cache/ros2_build --install-base ros2_install`
