# amr_detection → VLM 전달 (2026-10-22)

등록 물체 인식 계획서(`registered_object_plan_2026-10-22.md`) 3장의 amr 쪽 작업이 1차 구현됐다.
이 문서는 VLM 프로젝트가 알아야 할 인터페이스, 바뀐 점, 요청 사항을 정리한다.

- amr 전달본: `C:\Users\RND-001\prj\amr_detection\artifacts\AMR_IPC_INT8_WBF_RAG` (사용방법: `사용방법.txt`)
- amr 시험 보고: `C:\Users\RND-001\prj\amr_detection\reports\registered_object_rag_20261022\README.md`
- 시험 환경: WSL(Core Ultra 5 225) + Gemini 335L, 받침 고정(AMR 미장착). IPC·AMR 시험은 아직 없음.

## 1. 요약

| 항목 | 상태 |
|---|---|
| `/amr/vision/detections` (YOLO + 깊이 장애물 + 등록 물체) | 구현·WSL 실측 확인. 기본 off, `detections_enable:=true`로 켬 |
| `/amr/vision/registry_info`, 등록 CLI, reload 서비스 | 구현·확인. 임베딩 모델이 없어 `registry_enable`은 아직 못 켬 |
| 임베딩 모델·기준값 | **VLM PoC 결과 대기** (3장) |
| `Detection2D.id` 규칙 | **변경**: `t<추적ID>` / `f<번호>` (계획서 2장 수정함) |
| 카메라 방향 | **AMR에 180° 뒤집어 장착** → 드라이버에서 회전, 정방향 영상 발행 (3장, 2026-10-23 반영) |

## 2. 인터페이스 (VLM 쪽 구현 기준)

### `/amr/vision/detections` — `vision_msgs/Detection2DArray`

- QoS: RELIABLE, VOLATILE, KEEP_LAST depth 5. domain 61.
- 주기: 최대 10Hz(YOLO와 분리). **모든 카메라 프레임에 짝이 있지 않다.** 처리 완료 시 촬영 후 500ms가
  지난 프레임은 발행하지 않는다 → stamp로 묶을 때 detections를 무한정 기다리지 말 것.
- 박스가 없어도 빈 배열을 발행한다(처리 완료 표시).
- `header`(배열과 각 Detection2D 모두): 원본 컬러 영상 header 그대로(stamp, frame_id).
- `bbox`: 원본 `/camera/color/image_raw` 640×480 픽셀 좌표(center x/y, size_x/y, theta 0).
- `results[0]` 하나만 있다.
  - `hypothesis.class_id`: `person` / `AMR` / `cart` / `forklift` / `palletjack` / `registered:<이름>` / `obstacle`
  - `hypothesis.score`: YOLO 신뢰도 / 등록 유사도(0~1) / 장애물 1.0
  - `pose.pose.position`: 원본 카메라 광학 좌표계(x 오른쪽, y 아래, z 앞, m)의 가장 가까운 점. 깊이가 없으면 NaN.
- `id` (**변경**): 추적 ID가 있으면 `t<추적 ID>`(예: `t3`), 없으면 `f<배열 안 번호>`(예: `f0`).
  문자열로 다룰 것. 처음 규칙(숫자)은 같은 프레임에서 추적 ID와 배열 번호가 겹쳐 바꿨다.
  (2026-10-23 추가, VLM 쪽 기록) 깊이 장애물·등록 물체 추적은 `o<n>`. 등록 비교는 별도 worker로 분리됨.
  상세: amr_detection `reports/registered_object_rag_20261022/README.md` "등록 비교 worker 분리" 절.
- 같은 물체가 YOLO와 깊이에 둘 다 잡히면 YOLO 항목 하나로 합쳐 나간다. 등록 물체 검색은 YOLO가
  이름을 못 붙인 장애물에만 한다.
- 실측 예(WSL, 사람 1 + 장애물 4): `t2 person`, `f1 obstacle`, `f2 obstacle`, `f3 obstacle`, `f4 obstacle`

### `/amr/vision/registry_info` — `std_msgs/String`(JSON)

- QoS: RELIABLE + **TRANSIENT_LOCAL**, depth 1 → 늦게 구독해도 마지막 목록을 받는다(구독 쪽도 TRANSIENT_LOCAL).
- 발행 시점: 노드 시작 시, `/amr/vision/registry/reload` 후. **`registry_enable`이 꺼져 있으면 이 토픽은 아예 없다.**
- 형식:
  ```json
  {"schema_version": 1, "gallery_version": "20261022_163930",
   "embedding_model": "MobileCLIP2-S0@<버전> sha256:2d0d5431bd62",
   "objects": [{"name": "blue_tugger", "category": "transport_equipment",
                "description": "blue electric tugger with a driver seat", "images": 6}]}
  ```
- 등록 물체가 없거나 갤러리를 못 읽으면 `"gallery_version": null, "objects": []`.
- 규칙: 이름 소문자·숫자·`_`·`-` 48자 이내, `category`는 `transport_equipment` / `obstacle` / `fixed_equipment`,
  `description`은 영어 한 문장(ASCII).

### 그 밖

- `/amr/vision/objects`(기존 `amr_vision_msgs/TrackedObjectArray`): 변경 없음. 박스는 원본 영상 좌표.
- `/amr/vision/status`(DiagnosticArray): 처리 Hz·지연·장면 오류·갤러리 상태·장착값 추정 상태.
- 실행(VLM과 함께, domain 61 환경): 카메라는 VLM `camera.launch.py` 하나만. amr은
  `ros2 launch amr_vision vision.launch.py detections_enable:=true` (start_camera 없이). CAMERA_ARGS는 바꾸지 않았다.

## 3. 카메라 180° 장착 (2026-10-23 변경: 드라이버에서 회전)

- AMR에 카메라를 광학축 기준 180° 뒤집어 단다(사용자 확인). 높이 30~40cm(리프트로 변동), 수평~약간 위.
- **카메라 드라이버가 돌려서 정방향 영상을 발행한다.** `launch/vlm.launch.py` CAMERA_ARGS에
  `color_format: RGB`, `color_rotation: 180`, `depth_rotation: 180` 추가(2026-10-23, 사용자 지시로 amr 세션이 반영,
  WSL `~/vlm/launch`와 `~/vlm/ros2_install/.../launch`에도 같은 파일 복사).
  - MJPG면 드라이버가 회전을 조용히 무시한다(로그에는 "rotation: 180"). 반드시 RGB.
  - RGB는 USB 전송량이 많아(약 46MB/s) **USB 3 직결 필요**(USB 2·연장선·불량 케이블이면 장치가 안 열림).
  - 확인: `/camera/color/camera_info` k의 cx≈317.58, cy≈239.91이면 적용(미적용 321.42, 239.09).
- `/camera/color/image_raw`와 `/amr/vision/detections` 박스·위치 모두 정방향 기준 → **VLM은 돌릴 필요 없음.**
- amr `vision.yaml`은 `image_rotation_deg: 0`. 드라이버 회전을 끄면 amr도 180으로 같이 바꿔야 한다.
- 상세: `amr_detection/reports/registered_object_rag_20261022/vlm_camera_rotation_request_2026-10-23.md`

## 4. 요청: 임베딩 모델·기준값 (PoC 결과물)

받으면 amr 쪽이 `models/embedding/`에 넣고 재설치, `registry_threshold` 설정, 실제 물체 시험, 부하 측정을 한다.

**넘겨줄 것**: OpenVINO IR(`.xml`+`.bin`) 또는 `.onnx`, `embedding.json`, 기준값과 근거, 평가 스크립트.

**`embedding.json`**
```json
{"schema_version": 1, "name": "MobileCLIP2-S0", "version": "apple/MobileCLIP2-S0@3136ea5 fp32",
 "model_file": "image_encoder.xml", "input_size": 256,
 "resize": "shortest_side_center_crop", "interpolation": "area", "color_order": "RGB",
 "scale": 255.0, "mean": [0, 0, 0], "std": [1, 1, 1]}
```
- 입력: `[1,3,S,S]` 정적 크기, NCHW float32, `(x/scale - mean)/std`. 출력: `(1, D)`. amr이 L2 정규화한다.
- `resize`: `shortest_side_center_crop` 또는 `stretch`. `interpolation`: OpenCV `area` / `linear` / `cubic`.
- 모델 파일과 `embedding.json`을 합쳐 해시한다. 전처리만 바꿔도 amr 갤러리 색인을 다시 만든다.

**기준값을 amr과 같은 조건으로 정할 것** (다르면 같은 사진도 유사도가 달라진다)
- crop: 장애물 박스를 가로·세로 각 10%씩 넓혀 자르고 영상 밖은 잘라냄(`registry_crop_padding: 0.1`).
- 전처리: 위 `embedding.json` 그대로(PIL 등 다른 리사이즈를 쓰면 값이 달라질 수 있음).
- 유사도: 물체별로 등록 사진들과의 코사인 유사도 **최대값**, 1위가 기준값 이상이면 `registered:<이름>`.
- 프레임당 가까운 장애물부터 최대 4개 검색, 박스 짧은 변 24px 미만은 검색 안 함.
- 등록 사진: 박스를 주면 그 박스(+10%)를 crop, 안 주면 사진 전체.

**평가 자료로 쓸 수 있는 것: amr 기록 모드** (`record_enable:=true`, WSL `~/amr_vision_records/<세션>/`)
- 프레임마다 `<stamp>_rgb.png`, `<stamp>_depth.png`(16비트, mm), `<stamp>_scene.json`.
- **기록은 내부(정방향) 좌표다**: 영상·박스·`camera_k`가 정방향. `image_rotation_deg`, `camera_k_source` 항목 참고.
  `detections[].box_xyxy`로 바로 crop하면 실시간 검색 crop과 같은 방향이다.
- 2026-10-22 기록 약 330장(사무실, 사람·책상·의자·카트). 등록 대상 물체는 아직 없다.

**부하 참고 (모델 선택 시 고려)**
- WSL CPU에서 MobileCLIP2-S0(2스레드)는 crop 1개 약 47ms. 켜면 YOLO가 14.8 → 8.4Hz로 떨어졌다.
  (이 값은 numpy 스레드 제한을 넣기 전 측정. 제한 후 다시 잴 예정)
- IPC에서는 Intel GPU 임베딩을 먼저 시험할 예정. 부족하면 계획서 대체안대로 비교 노드를 Jetson으로 옮긴다.

## 5. VLM 쪽 작업 (계획서 4장, 변경 반영)

- [ ] 임베딩 모델 PoC → 4장 결과물 전달
- [ ] `ipc_vlm`: `/amr/vision/detections` 구독, 같은 stamp의 컬러 영상과 묶기(detections ≤10Hz, 일부 프레임은 없음),
      박스를 512px 좌표로 바꿔 `/vlm_live/detections` 발행. 기능 off면 지금과 같게. `id`는 문자열(`t…`/`f…`).
- [ ] 카메라 180°: 영상을 돌려 쓰면 박스도 같이 돌리기(3장), 또는 드라이버 회전으로 같이 결정
- [ ] `jetson_vlm`: image + detections stamp 묶기, `/amr/vision/registry_info` TRANSIENT_LOCAL 구독(없을 수 있음),
      `object_context:=text`(기본 off), 결과 JSON schema 2
- [ ] Jetson `ros-jazzy-vision-msgs` 설치(승인 필요), `setup_ipc.sh`에 추가
- [ ] 평가: 110장 off/text 비교, 등록 물체 포함 새 시험 세트

## 6. 같이 할 것

- 연동 시험(계획서 3단계): amr detections → ipc_vlm → jetson_vlm 왕복, stamp 일치율, 전체 지연.
- IPC 이식 시험(계획서 5단계): 같은 IPC에서 30분 이상, CPU·온도·Hz·지연.
- 카메라 회전을 어디서 할지 결정(3장).

## 7. 참고 수치 (WSL, 2026-10-22)

| 항목 | 값 |
|---|---|
| YOLO `/amr/vision/objects` | 14.6Hz (장애물 켜도 같음) |
| `/amr/vision/detections` | 9.9Hz (상한 10Hz) |
| 촬영 → detections 발행 | 중앙 167ms, 최대 217ms (실카메라 기록) |
| 장애물 처리 | 프레임당 약 6~8ms |
| 바닥 구분(받침 고정, 자동 장착값 추정) | 바닥 제거 97~99%, 물체 점 보존 99%대 |

- WSL에서만 약 32초 주기로 "오래된/미래 시각 프레임"이 1~2장 버려진다(WSL 시계 보정 추정, IPC에서 재확인).
- 깊이 장애물 정답 비교(검출률)는 아직 없다. 카메라가 위로 약 14° 들리면 앞 1m 안쪽의 낮은 물체는 화면에 안 들어온다.
