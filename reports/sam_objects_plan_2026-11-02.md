# Jetson 물체 나누기·등록 물체 비교 적용 계획 (SAM + 깊이 + DINOv2)

작성 2026-11-02. 계획 단계이며 승인 전이다. 구현과 실측 결과는 아직 없다.

## 결론

- Jetson에 새 노드 `jetson_objects`를 둔다. FastSAM 1회로 v5 물체 나누기와 DINOv2 등록 물체 비교를 같이 하고, 결과를 `vision_msgs/Detection2DArray`로 낸다.
- VLM 노드(`jetson_vlm`)와는 프로세스를 나눈다. 물체 노드가 멈추거나 느려져도 VLM은 그대로 돈다.
- IPC는 지금 보내는 것(컬러 512px, amr 박스, 바닥 평면)에 **깊이 영상과 카메라 정보**만 더 보낸다.
- 새 기능은 모두 옵션이고 기본값은 off다. 기존 기본 실행은 바뀌지 않는다.
- 회피는 라이다가 하므로 이 결과는 인식용이다(VLM 입력, 등록 물체 이름). 안전 판단에는 쓰지 않는다.

근거(11/02 실측, 10/30 기록 재생): Jetson에서 물체 나누기와 등록 비교를 같이 돌리면 평균 93ms, 최대 130ms다. VLM과 5Hz로 같이 돌리면 평균 111ms, 최대 152ms이고, VLM 추론은 437ms에서 453ms가 된다(`results/objects_registry_vlm_20261102/`). 등록 비교 AUC는 0.965에서 0.986이 된다(`results/registry_abc_20261102/`).

## 1. 구조

```text
[IPC]
orbbec_camera ─ 컬러·정렬 깊이·camera_info
amr_vision    ─ /amr/vision/detections (YOLO + 깊이 장애물 박스), /amr/vision/floor_plane
ipc_vlm (이 프로젝트)
  ├─ /vlm_live/image/compressed      (기존, 512px PNG)
  ├─ /vlm_live/detections            (기존, 512 좌표)
  ├─ /vlm_live/floor_plane           (기존, JSON 중계)
  ├─ /vlm_live/depth/compressed      (신규, 512 정렬 깊이 16UC1, compressedDepth png)
  └─ /vlm_live/camera_info           (신규, 512 기준으로 줄인 K)
        │ Ethernet, domain 61
[Jetson]
jetson_objects (신규, 시스템 python3 + TensorRT)
  컬러 + 깊이 + 박스 + 바닥 평면을 stamp로 묶음 (5Hz 이하)
  → FastSAM → v5 물체 나누기 → 가까운 물체 4개 DINOv2 → 갤러리 검색
  ├─ /vlm_live/objects               (신규, vision_msgs/Detection2DArray)
  └─ /diagnostics                    (신규, diagnostic_msgs, 처리 시간·상태)
jetson_vlm (기존)
  옵션 detections_source:=objects 이면 /vlm_live/detections 대신 /vlm_live/objects를 VLM 박스 정보로 씀
```

## 2. 인터페이스

| 토픽 | 타입 | 발행 | 내용 | QoS |
|---|---|---|---|---|
| `/vlm_live/depth/compressed` | `sensor_msgs/CompressedImage` | ipc_vlm | 컬러와 같은 stamp·크기(512×384)의 정렬 깊이. 형식은 표준 `compressed_depth_image_transport`(`16UC1; compressedDepth png`) | 컬러와 같음 (BEST_EFFORT depth 1) |
| `/vlm_live/camera_info` | `sensor_msgs/CameraInfo` | ipc_vlm | 512 영상 기준 K | RELIABLE + TRANSIENT_LOCAL depth 1 |
| `/vlm_live/objects` | `vision_msgs/Detection2DArray` | jetson_objects | 한 프레임의 물체 전체 | RELIABLE depth 5 |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | jetson_objects | 단계별 시간, 처리 Hz, 건너뛴 프레임, 엔진·갤러리 버전 | 1Hz |

벽 (amr 세션 구현, 11/02 형식 확정. 커밋 13b856e han020423/amr_detection main. 개발 PC WSL·테스트 PC 반영, 노트북은 SSH 안 돼 미반영):

| 토픽 | 타입 | 발행 | 내용 | QoS |
|---|---|---|---|---|
| `/amr/vision/walls` | `vision_msgs/Detection3DArray` | amr_vision | 프레임마다 벽 목록. detections 바로 다음, 같은 header. 벽이 없어도 빈 배열 | RELIABLE, VOLATILE, depth 5 |
| `/vlm_live/walls` | `vision_msgs/Detection3DArray` | ipc_vlm (예정) | 위를 영상과 같은 source:stamp header로 중계. 3D 미터 단위라 좌표 변환 없음 | 같음 |

- 켜는 조건: amr `detections_enable:=true`이고 `obstacle_wall_enable` true(기본). `walls_enable:=false`로 끔, `walls_topic`으로 이름 변경.
- 벽마다: id `w<n>`(프레임 안 번호), class_id `wall`, score = 채움 비율. bbox = 광학 좌표 벽 방향 3D 상자(center.position, center.orientation = 상자→광학 회전, size = 폭·높이·두께 약 0.15~0.2m). 평면이 끊기면 조각마다 따로.
- 판정: 깊이 점 p에 대해 q = Rᵀ(p − center), |q|가 각 축 size/2 이내면 벽.
- 주의(amr 세션): 장애물 가장 가까운 점의 약 7%가 벽 상자 안에 들었다(벽에 붙은 물체·문틀). Jetson에서는 SAM 조각이 amr 장애물 박스와 많이 겹치면 벽으로 빼지 않는 규칙을 같이 검토한다.

`/vlm_live/objects` 규칙:
- header는 원본 컬러 영상 header(stamp, frame_id)를 그대로 쓴다.
- bbox는 512 영상 픽셀 좌표다(`/vlm_live/detections`와 같다).
- `results[0].hypothesis.class_id`
  - 등록 물체: `registered:<등록 이름>` (기준값 이상)
  - 그 밖의 SAM 물체: `obstacle`
  - SAM이 못 덮은 amr 박스 남은 부분: `obstacle`
- `Detection2D.id`: SAM 물체 `s<n>`(프레임 안 번호), amr 남은 부분은 amr 원래 id(`o<n>`). 사람은 YOLO 박스 그대로 `t<n>`로 전달한다.
- `score`: 등록 물체는 유사도, 나머지는 1.0.
- `pose.position`: 물체 장애물 점 중 가까운 쪽 5% 거리의 점(카메라 광학 좌표, m).
- 이 노드는 추적을 하지 않는다. 같은 물체의 프레임 간 번호 유지는 다음 단계 일이다.

## 3. Jetson 노드 `jetson_objects`

| 항목 | 내용 |
|---|---|
| 실행 환경 | Jetson 시스템 python3(tensorrt·cv2·numpy 1.26, ROS 2 Jazzy). VLM 가상환경과 분리. 새 패키지 설치 없음 |
| 코드 | `src/objects/` 모듈(TensorRT 실행, v5 물체 나누기, 갤러리·검색)로 나눈다. 시험 코드 `evaluation/registry_poc/jetson_sam_dino.py`, `sam_depth_objects.py`, `jetson_objects_registry.py`에서 옮긴다 |
| 엔진 | FastSAM-s 640, DINOv2-S 224(배치 1~8) TensorRT FP16. ONNX는 PC에서 만들고 엔진은 Jetson trtexec로 만든다. 해시를 `model_lock.json`에 남긴다 |
| 처리 주기 | 받은 프레임 중 최신만 처리한다(밀린 프레임은 버림). 상한 5Hz |
| 설정 | YAML 파라미터: 엔진 경로, 처리 상한 Hz, 비교 개수(4), 등록 기준값, 흰 박스 비율(0.3), 사람 IoU(0.5), 높이·거리 범위, 갤러리 폴더 |
| launch | `jetson.launch.py`에 `objects_enable:=false`(기본) 추가 |

## 4. 갤러리(등록 사진)

등록 비교를 Jetson에서 하면 갤러리 특징도 Jetson에서 같은 방식(SAM 모양 안 평균)으로 만들어야 한다.
- 안 1(권장): 등록 사진 폴더는 지금처럼 IPC amr 갤러리를 원본으로 둔다. Jetson은 그 폴더를 복사해 와서 시작할 때 특징을 만든다. `/amr/vision/registry_info`의 `gallery_version`이 바뀌면 다시 받는다.
- 안 2: Jetson이 갤러리를 직접 관리한다(등록 도구를 Jetson으로 옮김).
- 지금 갤러리는 핸드폰 사진이다. 로봇 카메라 사진으로 다시 등록하는 것이 따로 필요하다(10/26 amr 시험에서 효과 확인).

## 5. 바꾸지 않는 것

- IPC amr의 YOLO, 깊이 장애물, 추적, `/amr/vision/detections`는 그대로다.
- 기본 실행(`path512_v2`, 박스 정보 없음)은 그대로다.
- 라이다 회피는 이 작업과 관계없다.

## 6. 순서와 확인 기준

| 단계 | 내용 | 확인 |
|---|---|---|
| 0 사전 확인 | ① 512px 입력으로 같은 결과가 나오는지(기록 재생, 640 대비 물체 수·AUC) ② 30분 VLM + 물체 5Hz 동시 실행(온도·스로틀링) ③ amr 벽 정보를 토픽으로 받을 수 있는지 | ①에서 AUC 차이가 크면 원본 640을 보내는 안으로 바꿈. ②에서 스로틀링이 나면 처리 Hz를 낮춤 |
| 1 IPC 송신 | ipc_vlm이 옵션일 때 깊이·camera_info를 보냄 | 전송량, IPC CPU, 컬러와 같은 stamp 확인 |
| 2 Jetson 노드 | `jetson_objects` 구현, 기록 재생으로 시험 코드와 같은 결과인지 확인 | 물체 수·박스·점수가 오프라인 결과와 같음 |
| 3 갤러리 | 안 1 또는 안 2 구현 | 갤러리 버전이 바뀌면 다시 읽음 |
| 4 VLM 연결 | `jetson_vlm`에 `detections_source:=objects` 옵션 | 기존 v1·v2 질의가 같은 형식으로 동작 |
| 5 실환경 | 노트북 + Jetson 이동 시험 | 프레임→출력 지연, VLM 영향, 온도, 물체 그림 확인 |
| 6 정리 | README·IPC 묶음(setup_ipc.sh)·모델 표 갱신, amr 쪽에 알림 | 테스트 PC·노트북에서 설치 재현 |

### 진행 기록

- 0단계 ① 512px: 완료. 결과가 640과 거의 같아 원본을 따로 보내지 않는다(`results/sim512_20261102/`).
- 0단계 ② 30분 온도: 사용자 지시로 약 8분에서 중단. 4분에 tj 86.7°C, 과전류 카운터 oc3가 시험 전 75에서 중단 시 307로 늘었다(`results/thermal30_20261102/`). 실환경 시험(5단계)에서 다시 본다.
- 0단계 ③ 벽: amr이 발행하지 않음을 확인하고 amr 세션에 발행을 요청했다(11/02).
- 1단계 IPC 송신: 완료. 테스트 PC 재생 시험에서 깊이 88/88장이 영상과 짝지어졌고 값이 무손실로 일치했다. 깊이 161KB/장, ipc_vlm CPU 약 +3%(코어 하나 기준). 실제 카메라의 컬러·깊이 stamp 차이는 5단계에서 확인한다(`results/depth_link_20261102/`).

- 2단계 Jetson 노드: 구현·기록 재생 확인 완료. 노드 = 처리 모듈 240/240, 처리 모듈 = 시험 코드 v5 240/240. 노드 안 처리 평균 179ms·최대 239ms(재생 스크립트 동시 실행)로 처리 모듈 단독(평균 87ms)보다 길다. IPC 벽 중계 88/88 확인. 실제 벽 토픽·launch 실행은 미확인(`results/node_check_20261102/`).

- 3단계 갤러리: 완료. amr `registry_info`는 amr 등록 비교를 켰을 때만 나오므로 쓰지 않고, IPC ipc_vlm이 갤러리 폴더를 직접 읽어 버전을 계산하고 사진 묶음(박스 둘레만 잘라 줄인 JPEG, 2.5MB)을 `/vlm_live/registry`로 보낸다. Jetson은 받아서 갤러리를 만들고(34장 2.25초) `/vlm_live/registry_info`를 낸다. 수정 시 재전달, 늦게 켠 노드 수신 확인(`results/registry_link_20261102/`).

- 4단계 VLM 연결: 완료. `jetson_vlm --detections-source objects`. 물체 결과가 영상보다 늦게 와서, 결과가 이미 온 가장 새 영상을 추론하도록 했다. 기록 재생(Jetson) 결과 수 149(amr 박스 기준 160), 물체 정보 149/149, 등록 이름이 문장에 들어감. 지연 평균 868ms, 1초 초과 11/149(7%). 물체 노드 처리 시간을 줄이는 것이 남은 과제(`results/vlm_objects_20261102/`).
- 물체 노드 속도 개선: 결과는 같게(240/240) 유지. FastSAM 마스크를 상자 안만 계산하도록 바꿔 노드 안 평균 179→126ms. 그러나 VLM과 함께 돌린 B2의 1초 초과는 11→10건으로 거의 그대로. VLM과 함께일 때 물체 결과 도착 평균 183ms, 그 뒤 VLM 결과까지 평균 676ms(추론 약 600ms)였다(`results/objects_speed_20261102/`).

## 7. 결정 사항 (2026-11-02 사용자)

1. 갤러리: 안 1. IPC amr 갤러리가 원본이고, Jetson은 복사해 와서 특징을 만든다.
2. IPC amr의 등록 비교(`registry_enable`)는 끈다. 10/22 "등록 비교는 IPC" 결정을 바꾸는 일이라 amr 쪽에 알린다.
3. IPC가 `/vlm_live/objects`를 구독해 등록 물체 이름을 받는다.
4. 벽 정보: amr에 벽 발행을 요청한다. 0단계 ③에서 amr은 벽을 계산하지만 토픽으로 내보내지 않는 것을 확인했다(`node.py`의 "발행하지 않은 벽"). Jetson은 받은 벽 박스와 거리 범위 안의 장애물 칸을 SAM 물체에서 뺀다(`sam_depth_objects.remove_walls`와 같은 규칙).

## 8. 위험

| 위험 | 대응 |
|---|---|
| Jetson 온도(11/02 동시 실행 최고 86.2°C), J4012 40W 비공식 | 0단계 30분 시험, 처리 Hz 조절 파라미터 |
| 512px 입력에서 작은 물체가 더 작아짐 | 0단계 비교 후 결정 |
| 정답이 Claude 대충 지정·기록 하나·AMR만 시험 | 로봇 카메라 갤러리와 검은 의자·키오스크가 찍힌 기록으로 다시 평가 |
| 어두운 책상은 SAM이 못 잡음 | amr 박스 남은 부분으로 처리(v5 그대로) |
| 프레임 간 번호가 바뀜 | 다음 단계에서 추적 추가 검토 |
