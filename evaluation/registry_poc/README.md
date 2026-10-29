# 등록 물체 검색 임베딩 PoC

MobileCLIP2-S0와 DINOv2-S14를 같은 crop·같은 갤러리로 비교해 권장 모델과 기준값을 정한다.
crop·전처리·갤러리 색인·검색은 amr_detection 원본 코드(`embedding.py`, `registry.py`)를 수정 없이 불러 쓴다(`amr_bridge.py`).

## 준비된 것 (2026-10-23)

| 모델 | 폴더 | 변환 검증 | crop당 지연 (WSL CPU 2스레드) |
|---|---|---|---|
| MobileCLIP2-S0 (512차원) | `models/embedding_poc/mobileclip2_s0/` | 10/13 내보낸 검증 입력 38개, 코사인 1.0, 최대 오차 1.4e-6 | 평균 27.9ms |
| DINOv2-S14 CLS (384차원) | `models/embedding_poc/dinov2_small/` | PyTorch 대비 고정 난수 입력 16개, 코사인 ≥0.9999999, 최대 오차 2e-5 | 평균 60.2ms |

- 각 폴더에 OpenVINO IR(`image_encoder.xml/.bin`), `embedding.json`, `conversion.json`(변환 기록)이 있다. amr `Embedder` 규격 검사를 통과했다.
- 지연은 카메라·amr·VLM 화면을 같이 실행한 상태에서 잰 값이다. 기존 amr 기록 crop 200개 기준(`results/registry_poc_20261023/check_models.json`).
- 전처리는 각 모델의 원래 방식을 따랐다. MobileCLIP2: 256, 짧은 변 맞춤 후 가운데 자르기, linear(원래 bilinear). DINOv2: 224, 같은 방식, cubic(원래 bicubic), ImageNet 평균·표준편차.
- 실시간 crop은 대개 모델 입력보다 작아서 확대된다. OpenCV `area`는 확대할 때 최근접 화소에 가깝게 동작하므로 기본값으로 쓰지 않았다. 보간 방식·crop 방식은 `--override`로 한 항목씩 비교한다.

## 순서

1. **기록**: 카메라·amr을 켜고 amr 기록 모드로 세션을 찍는다. 세션은 용도별로 나눈다.
   ```bash
   ros2 launch amr_vision vision.launch.py detections_enable:=true record_enable:=true
   ```
   - gallery: 등록할 물체를 하나씩 여러 각도·거리로 찍은 세션
   - calibration: 등록 물체와 미등록 물체가 섞인 세션(기준값용)
   - test: calibration과 다른 날·다른 배치의 세션(확인용)
2. **정답 화면 만들기**(WSL):
   ```bash
   python3 make_review.py --sessions ~/amr_vision_records/<세션>... --names our_amr chair_a --out <폴더>
   ```
   `<폴더>/review.html`을 열어 세션 용도와 crop별 정답(등록 이름 / unregistered / ignore)을 고르고 `labels.json`을 저장해 같은 폴더에 둔다.
3. **등록 정보** `objects.json`:
   ```json
   {"our_amr": {"category": "transport_equipment", "description": "in-house mobile robot with a flat top"}}
   ```
4. **평가**:
   ```bash
   python3 evaluate.py --review <폴더> --objects objects.json --out results/registry_poc_<날짜> --target-fmr 0.01
   ```
   조건별 기준값, calibration·test의 검출률·잘못된 이름 비율·놓친 비율·오매칭률을 `evaluation.json`과 crop별 CSV로 남긴다.

## 기준값 정하는 법

calibration 세션의 unregistered crop 1위 유사도에서, 목표 오매칭률(`--target-fmr`, 기본 1%) 이하가 되는 최소값을 기준값으로 한다(얼굴 인식 등에서 쓰는 목표 오매칭률 방식). test 세션에는 그 값을 그대로 적용하고 결과로 기준값을 고치지 않는다.

## 1차 결과 (2026-10-23, 보정 세션 하나, 시험 세션 없음)

- 갤러리: 핸드폰 사진 30장(`data/registry_photos_20261023/`, our_amr·black_chair·kiosk 각 10장, 사용자가 박스 지정).
- 평가 crop: WSL 실시간 시연 중 `live_monitor.py`가 1초마다 저장한 Gemini 프레임의 amr 장애물 박스. amr 추적 ID 묶음별로 사용자가 정답을 골랐다(`results/registry_poc_20261023/review_live1/labels.json`). black_chair 366, our_amr 7, unregistered 729, ignore 43, kiosk 0.
- 결과(`results/registry_poc_20261023/eval_live1_phone/`, 목표 오매칭률 1%):

| 모델 | 기준값 | 등록 물체 검출률 | 오매칭률 | 잘못된 이름 | 의자 / AMR 검출률 | 미등록 유사도 중앙값 / 최대 | 맞는 등록 유사도 중앙값 |
|---|---|---|---|---|---|---|---|
| MobileCLIP2-S0 | 0.689 | 37.8% | 0.96% | 0% | 38.5% / 0/7 | 0.59 / 0.70 | 0.68 |
| DINOv2-S14 | 0.436 | 95.4% | 0.96% | 0.27% | 96.2% / 4/7 | 0.27 / 0.50 | 0.60 |

- 해석: MobileCLIP2는 미등록 물체와 등록 물체의 유사도가 붙어 있어(0.59 vs 0.68) 오매칭을 1%로 막으면 대부분 놓친다. DINOv2는 간격이 넓다(0.27 vs 0.60).
- 한계: 기준값을 같은 세션에서 정하고 같은 세션으로 쟀다(별도 시험 세션 없음). 장면·카메라가 거의 고정이고 같은 물체가 반복된다. AMR 7장·키오스크 0장이라 두 물체의 결과는 판단 근거가 아니다. 권장 모델·기준값 확정 전에 배치를 바꾼 시험 세션이 필요하다.

## 아직 안 한 것

- 실제 등록 물체 자료가 없어 모델 비교·기준값은 미산출이다. 동작 시험은 임시 폴더에서 가짜 라벨로만 했고 결과로 쓰지 않는다.
- Intel GPU 지연(WSL에서는 GPU가 보이지 않음)과 실제 IPC(225H) 지연.
