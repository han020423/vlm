# 등록 물체 인식(RAG) 구조와 작업 계획

작성 2026-10-22, 같은 날 역할 분담 수정·메시지 규격 확정. 전체 계획은 승인 전이다. 구현·측정 결과는 아직 없다.

## 확정 사항 (2026-10-22)

1. **등록 사진 비교는 IPC에서 한다.**
   - 이유: IPC의 Intel GPU·NPU가 비어 있고 Jetson GPU는 VLM이 계속 사용한다. 등록 사진이 IPC에 있다. amr 추적·회피가 결과를 바로 쓸 수 있다. Jetson이 멈춰도 IPC 인식은 계속된다. Jetson에는 박스와 이름만 보내면 된다.
   - 확인 조건: 5단계 IPC 시험에서 CPU 사용률·amr Hz·온도를 측정한다.
   - 대체안: IPC 부하를 감당하지 못하면 비교 노드를 Jetson에서 실행한다. 결과 토픽 규격이 같으므로 Jetson VLM 코드는 바뀌지 않는다.
2. **장비·프로그램 사이 인식 결과는 `vision_msgs`로 주고받는다.**
   - 대상: `/amr/vision/detections`, `/vlm_live/detections` (`vision_msgs/Detection2DArray`).
   - 기존 `/amr/vision/objects`(`amr_vision_msgs/TrackedObjectArray`)는 유지한다. 추적 상태·깊이 품질 같은 amr 세부 정보용이다.
   - 이유: apt 패키지(`ros-jazzy-vision-msgs`) 설치만으로 IPC·Jetson·외부 도구가 읽을 수 있다. 자체 메시지는 받는 장비마다 소스 빌드가 필요하고, 항목을 바꾸면 양쪽을 같이 다시 빌드해야 한다. 인식 패키지가 `Detection2DArray`로 결과를 내고 세부 정보는 자체 메시지로 따로 내는 구성은 흔히 쓰인다.
   - 지킬 것: `class_id` 문자열 규칙(2장)을 바꿀 때는 이 문서를 먼저 고치고 양쪽에 알린다.
   - 설치 현황: WSL에는 설치돼 있다. Jetson에는 없다(설치 승인 필요). 실제 IPC는 `setup_ipc.sh`·amr install.sh에서 설치한다.

## 결론

- 사용자가 사진 몇 장으로 등록한 물체를 학습 없이 인식한다. 사진 비교는 VLM이 아니라 임베딩 검색이 맡는다.
- **IPC의 영상 인식은 모두 amr_detection이 맡는다.** YOLO 5종, 깊이 장애물 박스, 등록 사진 검색, 등록 갤러리·등록 도구를 포함한다. 결과는 표준 메시지 토픽 하나로 낸다.
- **이 프로젝트는 VLM 연결과 판단을 맡는다.** IPC→Jetson 영상·박스 전송(`ipc_vlm`), Jetson에서 박스 정보를 글로 VLM에 입력(`jetson_vlm`), 결과 JSON, 평가. 임베딩 모델 선정 PoC는 기존 MobileCLIP2 자료로 지원한다.
- 장비·프로그램 사이 연결은 ROS 2 표준 메시지(`sensor_msgs`, `vision_msgs`)와 원본 영상 header.stamp로 맞춘다.
- 10월 말 인터페이스는 지금 구조(RAG off)로 마무리한다. 새 기능은 모두 옵션이며 기본값은 off다. 기존 기본 실행을 바꾸지 않는다.

## 1. 전체 구조

```text
[IPC]
orbbec_camera (vlm_bridge camera.launch.py)
  /camera/color/image_raw, /camera/depth/image_raw, camera_info
        │
amr_vision (amr_detection)
  ├─ YOLO 5종 ─────────────────────────→ /amr/vision/objects      (기존, 변경 없음)
  ├─ 깊이 장애물 박스
  ├─ 장애물 crop 임베딩 → 등록 갤러리 검색
  ├─ 같은 프레임의 YOLO + 등록 물체 + 미등록 장애물 → /amr/vision/detections (신규, vision_msgs/Detection2DArray)
  └─ 등록 물체 정보 ───────────────────→ /amr/vision/registry_info (신규, 갱신 시에만)
        │
ipc_vlm (이 프로젝트, 기존)
  같은 stamp의 컬러 영상과 detections를 묶어 512px로 변환
  ├─ /vlm_live/image/compressed (기존)
  └─ /vlm_live/detections       (신규)
        │  Ethernet, domain 61
[Jetson]
jetson_vlm (이 프로젝트, 기존)
  image + detections를 stamp로 묶음, registry_info로 이름·분류 확인
  → 박스 정보를 짧은 영어 문장으로 VLM 입력 (object_context:=text, 기본 off)
  → /vlm_live/result (기존 + 박스별 결과, schema_version 2)
```

실행 위치·데이터 흐름은 처음 계획과 같다. 등록 사진 검색 코드를 amr_detection에서 만들고 관리하도록 담당만 바꿨다. 인식 결과가 한 곳에서 나오므로 VLM과 amr 추적·회피가 같은 결과를 쓸 수 있고, IPC에는 인식 묶음 하나만 설치하면 된다.

## 2. 인터페이스 (토픽 규격)

| 토픽 | 타입 | 발행 | 내용 | 주기·QoS |
|---|---|---|---|---|
| `/camera/color/image_raw` 외 | `sensor_msgs/Image`, `CameraInfo` | orbbec_camera | 640×480 컬러(RGB)·정렬 깊이. 2026-10-23부터 드라이버가 180° 돌린 정방향 영상 | 30Hz, sensor data |
| `/amr/vision/objects` | `amr_vision_msgs/TrackedObjectArray` | amr_vision | 기존과 같음 | 기존 |
| `/amr/vision/detections` | `vision_msgs/Detection2DArray` | amr_vision | 한 프레임의 YOLO·등록 물체·미등록 장애물 전체 | 5~10Hz, RELIABLE depth 1~5 |
| `/amr/vision/registry_info` | `std_msgs/String` (JSON) | amr_vision | 등록 물체 이름·분류·설명·갤러리 버전 | 갱신 시, RELIABLE + TRANSIENT_LOCAL depth 1 |
| `/vlm_live/image/compressed` | `sensor_msgs/CompressedImage` | ipc_vlm | 기존과 같음. 512px PNG | 5Hz 이하, 기존 |
| `/vlm_live/detections` | `vision_msgs/Detection2DArray` | ipc_vlm | detections를 전송 이미지 좌표로 변환 | 이미지와 같음, RELIABLE |
| `/vlm_live/result` | `std_msgs/String` (JSON) | jetson_vlm | 기존 + 박스별 결과. `schema_version` 2 | 추론마다, 기존 |

`/amr/vision/detections` 규칙:

- header는 원본 컬러 영상 header(stamp, `frame_id`)를 그대로 복사한다.
- 같은 프레임에서 YOLO·장애물·검색이 모두 끝난 뒤 한 번 발행한다. 박스가 없어도 빈 배열을 발행한다(처리 완료 표시).
- bbox는 640×480 컬러 영상 픽셀 좌표다.
- `results[0].hypothesis.class_id`
  - YOLO: `person` / `AMR` / `cart` / `forklift` / `palletjack`
  - 등록 물체: `registered:<등록 이름>`
  - 미등록 장애물: `obstacle`
- `results[0].hypothesis.score`: YOLO 신뢰도, 등록 물체 유사도, 장애물 신뢰도(없으면 1.0).
- `results[0].pose.pose.position`: 카메라 광학 좌표계 기준 가장 가까운 점(m). 깊이가 없으면 NaN.
- `Detection2D.id`: YOLO 추적은 `t<n>`(예: `t3`), 깊이 장애물·등록 물체 추적은 `o<n>`(예: `o5`), 둘 다 없으면 `f<프레임 안 번호>`(예: `f0`). 한 메시지 안에서 겹치지 않는다. 문자열로 다룬다.
  (2026-10-22 변경: 처음 규칙 "추적 ID, 없으면 프레임 안 번호"는 두 번호가 같은 프레임에서 겹쳤다. 2026-10-23 변경: 등록 비교를 장애물 추적 ID별로 기억하도록 amr에 장애물 추적 `o<n>`을 추가했다. 둘 다 amr_detection 구현에 반영됨.)
- 등록 비교는 amr의 별도 worker에서 돈다(2026-10-23). 장애물 결과는 비교를 기다리지 않고 발행되고, 등록 이름은 그 추적의 최근 비교 결과를 붙인다(`registry_label_max_age_s` 3초, `registry_recheck_s` 2초, 최대 `registry_max_rate_hz` 2Hz). `registered:<이름>`의 score는 마지막 비교의 유사도다.
- YOLO 박스와 겹치는 깊이 박스는 YOLO 항목으로 합치고 따로 넣지 않는다. 등록 검색은 YOLO가 이름을 붙이지 못한 장애물에만 한다.

`/amr/vision/registry_info` JSON 예:

```json
{"schema_version": 1, "gallery_version": "20261105_101500", "embedding_model": "<모델·버전>",
 "objects": [{"name": "blue_tugger", "category": "transport_equipment",
              "description": "blue electric tugger with a driver seat", "images": 6}]}
```

`category` 값: `transport_equipment` / `obstacle` / `fixed_equipment`. `description`은 VLM 입력에 쓰므로 영어 한 문장으로 쓴다.

등록 갤러리(IPC, amr_detection 관리):

```text
registry/
  objects/<이름>/images/*.jpg   등록 사진 원본
  objects/<이름>/meta.json      이름, 분류, 설명, 사진별 박스, 등록 시각
  index/embeddings.npy, index.json   모델 이름·버전, 파일 해시, 행 대응
```

- 등록 도구가 폴더를 고친 뒤 `std_srvs/Trigger` 서비스 `/amr/vision/registry/reload`를 부르면 실행 중인 노드가 갤러리를 다시 읽고 `registry_info`를 다시 발행한다.
- 갤러리 폴더만 복사하면 다른 IPC로 옮길 수 있다.

공통:

- domain 61. DDS는 VLM launch의 Ethernet + localhost + 공유메모리 설정과 같은 환경에서 실행한다.
- 설정값은 모두 YAML 파라미터로 둔다. 코드에 고정하지 않는다.

## 3. amr_detection에서 할 일 (전달 내용)

1. 깊이 장애물 박스
   - 기존 노드에서 이미 동기화한 컬러·정렬 깊이 쌍을 사용한다. 카메라 토픽을 새로 구독하지 않는다.
   - 처리: 거리·높이 범위 자르기 → 바닥 제거(고정 카메라 높이·기울기 기준 또는 RANSAC 수평 평면) → 유클리드 클러스터링 → 컬러 영상 박스.
   - 참고: Pires et al., Machines 2022, 10(5), 332 (1.5~5m, 7cm voxel, RANSAC ±6°). 실내 원거리에서 천장 점 문제가 있었으므로 높이 상한을 둔다.
   - YOLO와 겹치는 박스는 YOLO 항목으로 합친다.
2. 등록 물체 검색
   - YOLO가 이름을 붙이지 못한 장애물 박스를 잘라 임베딩 → 갤러리 최근접 검색 → 기준값 이상이면 `registered:<이름>`, 아니면 `obstacle`.
   - 임베딩은 OpenVINO로 실행하고 장치(CPU / Intel GPU)는 파라미터로 고른다. 모델 선택과 기준값은 이 프로젝트의 PoC 결과를 받아 정한다.
3. 등록 갤러리와 도구
   - 2장의 폴더 구조, `meta.json`, 인덱스를 관리한다.
   - 등록 CLI(이후 GUI): 사진 폴더·이름·분류·설명·박스 입력 → 갤러리 생성 → 임베딩 계산 → reload 호출.
   - 서비스 `/amr/vision/registry/reload`, 토픽 `/amr/vision/registry_info`.
4. 발행: `/amr/vision/detections`(2장 규칙). 기존 `/amr/vision/objects`는 유지한다.
5. 처리 주기: 장애물·검색은 YOLO와 분리해 5~10Hz. 넣기 전후 CPU 사용률·YOLO Hz를 기록한다.
6. 설정·배포
   - 범위·voxel·바닥 기준·최소 덩어리 크기·주기·임베딩 모델 경로·장치·기준값·갤러리 경로는 `vision.yaml` 파라미터.
   - `package.xml`에 `vision_msgs`, `std_srvs`. install.sh에 `ros-jazzy-vision-msgs`, 임베딩 모델 파일.
   - VLM과 같이 쓸 때 `start_camera` 없이 domain 61 환경에서 실행한다. 카메라 설정 변경은 vlm 프로젝트 `launch/vlm.launch.py`의 `CAMERA_ARGS`와 함께 한다.
7. 평가 자료: 장애물 박스·검색 결과를 원본 RGB·깊이와 함께 저장하는 기록 모드.
8. 하지 않는 것: Jetson 전송, VLM 입력, VLM 결과 JSON.

## 4. 이 프로젝트에서 할 일

1. 임베딩 모델 선정 PoC 지원
   - 기존 MobileCLIP2-S0(ONNX·TensorRT 자료 보유)와 DINOv2 계열을 같은 crop·같은 갤러리로 비교한다.
   - 지표: 등록 물체 검출률, 미등록 물체 오매칭률, crop당 지연(PC CPU, OpenVINO).
   - 결과물: 권장 모델, OpenVINO 변환 파일, 기준값과 근거, 평가 스크립트. amr_detection에 전달한다.
2. `ipc_vlm` 수정
   - `/amr/vision/detections`를 구독해 같은 stamp의 컬러 영상과 묶는다.
   - 기능을 켜면 detections가 있는 프레임만 Jetson으로 보낸다. 박스를 512px 좌표로 바꿔 `/vlm_live/detections` 발행. 끄면 지금과 같다.
   - IPC 화면에 박스·등록 이름 표시(선택), schema 2 결과 검사.
3. `jetson_vlm` 수정
   - `/vlm_live/image/compressed`와 `/vlm_live/detections`를 stamp로 묶는다. `/amr/vision/registry_info`를 직접 구독한다.
   - 실행 옵션 `object_context:=off|text`(기본 off). text일 때 박스 정보를 정해진 짧은 영어 문장으로 VLM 입력에 넣는다.
   - 결과 JSON에 박스별 항목을 추가하고 `schema_version` 2로 올린다. off에서는 기존 결과와 같아야 한다.
4. 평가: 확정 110장으로 `object_context` off/text 비교. 한 번에 한 변수만 바꾸고 프롬프트 전후를 제시한다. 새 시험 세트(등록 물체 포함) 결과를 따로 보고한다.
5. 배포: `setup_ipc.sh`에 `ros-jazzy-vision-msgs` 추가, 이식 묶음·가이드 갱신. Jetson에 `ros-jazzy-vision-msgs` 설치 필요(현재 미설치, 승인 후).

### 구현 현황 (2026-10-23, 배포·연동 시험 전)

- 임베딩 PoC 준비: `evaluation/registry_poc/` (README 참고). 두 모델 OpenVINO 변환·검증, amr 원본 Embedder 규격 통과, 정답 화면·평가 스크립트 동작 확인(가짜 라벨). 실제 평가는 자료 대기.
- `ipc_vlm`: `detections_enable:=true`(camera_source ros 필요). 최근 프레임을 원래 stamp로 약 1초 보관하고, `/amr/vision/detections`와 같은 stamp 프레임을 골라 박스를 512px 좌표로 바꿔 `/vlm_live/detections`를 먼저, 영상을 다음에 보낸다. 0.6초 동안 짝이 없으면 영상만 보낸다(`ipc.detections_timeout_s`).
- `jetson_vlm`: `object_context:=off|text`(기본 off), `object_context_queries`(기본 `equipment`, 쉼표로 people/path 추가). 영상 도착 후 0.15초까지 같은 `source:stamp` 박스를 기다리고 없으면 `unavailable`로 처리한다(질의 변경 없음). registry_info는 TRANSIENT_LOCAL로 구독하고 없으면 이름만 쓴다.
- 문장 형식(`src/object_context.py`): 가까운 순 최대 6개, `left|center|right [거리 m]: 이름`. 예: `Depth and object detection found (may be incomplete): center 1.6 m: registered object "our_amr" (transport equipment; in-house mobile robot); left 2.3 m: unidentified obstacle.` 박스가 없으면 `... found no obstacles in view.`
- 결과: text일 때 `schema_version` 2, `object_context`(mode, status, queries, gallery_version, text, text_sha256, objects). off일 때는 schema 1이며 질의·기록이 기존과 같다(단위 검사).
- `src/fast_queries.infer_queries`에 선택 인자 `prompt_context` 추가. 넘기지 않으면 기존과 같다. 넘긴 질의에만 `prompt_context_sha256`을 기록한다.
- 검사: Jetson 임시 복사본에서 새 단위 검사 7개 + 기존 IPC 6개 + 영상 실행기 8개 통과.
- 배포·연동 시험(2026-10-23, WSL 카메라 RGB·180° + Jetson 40W, headless). 기록: `results/ros2_launch/object_context_20261023/`.

| 시험 | 설정 | 수신 / 실패 | schema | 물체 정보 | 수집→결과 평균 / P95 | 1초 이내 |
|---|---|---|---|---|---|---|
| A 기능 off | 기본 | 54 / 0 | 1 (54) | 없음 | 694 / 805ms | 54/54 |
| B 기능 on | amr detections + `detections_enable:=true` + `object_context:=text`(equipment) | 104 / 0 | 2 (104) | ok 104, Jetson 짝 맞춤 ok 105·unavailable 0 | 880 / 989ms | 100/104 |
| C amr 없음 | B에서 amr만 끔 | 47 / 0 | 2 (47) | unavailable 47 | 746 / 778ms | 47/47 |

  - B는 A보다 수집→결과 평균이 약 190ms 늘었다. amr detections가 촬영 후 약 0.17초 뒤에 오므로 그 프레임을 기다리는 시간이 더해진다.
  - B 장면에서 프레임당 장애물 중앙값 8개(모두 obstacle). 카메라 바로 앞 0.3~0.6m 물체가 여러 박스로 잡혔다. 문장은 가까운 순 6개만 넣는다.
  - 사무실 장면이라 물체 정보가 판정에 주는 영향은 평가하지 않았다(110장·새 시험 세트 평가 필요).

## 5. 단계와 완료 기준

| 단계 | 내용 | 완료 기준 | 담당 |
|---|---|---|---|
| 0 | 10월 말 인터페이스 마무리(RAG off), 이 규격 합의 | 토픽·메시지 규격 확정 | 공통 |
| 1 | 평가 자료 준비 | 대상 물체 2~3종, 물체별 등록 사진 5~10장, 시험 사진 30장 이상, 사용자 확정 정답 | 사용자 + 공통 |
| 2 | 오프라인 PoC (PC) | 깊이 박스 검출률(amr), 임베딩 모델 선정·기준값(vlm) | 각자 |
| 3 | ROS 연동 (WSL + Jetson) | 2장 토픽으로 왕복 동작, stamp 일치율, 전체 지연 측정 | 각자 + 통합 시험 |
| 4 | VLM 반영 평가 | 110장 off/text 비교, 새 시험 세트 결과 | vlm |
| 5 | IPC 이식 | TOP800B에서 30분 이상 연속 실행. CPU·온도·Hz·지연·재부팅 기록 | 공통 |

## 6. 정해야 할 것

- 전체 계획 진행 승인.
- 1단계 대상 물체와 촬영 일정.
- 등록할 때 사용자가 박스를 지정하는 방식 허용 여부.
- `/vlm_live/result` schema 2를 ACS·TOP800B 쪽 인터페이스와 언제 맞출지.
- Jetson `ros-jazzy-vision-msgs` 설치 승인.

## 7. 위험

- IPC CPU 부담: YOLO·깊이 정렬·장애물 박스·임베딩이 같이 돈다. 임베딩은 Intel GPU 사용을 우선 검토한다(드라이버 설치 필요). 그래도 부족하면 확정 사항 1의 대체안대로 비교 노드를 Jetson에서 실행한다.
- 깊이 한계: 검정·반사 표면, 얇은 물체, 먼 물체. 붙은 물체가 한 박스로 뭉칠 수 있다.
- 비슷한 물체 오매칭: 기준값은 시험 세트에 맞춰 조정하지 않고 별도 확인 자료로 정한다.
- 1초 조건: 박스 처리 대기, 전송, VLM 입력 증가분을 측정하기 전에는 판단하지 않는다.
