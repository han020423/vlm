# 탐지 결과 반영 규칙 초안 (late fusion)

작성 2026-10-26. 승인 전 초안이다. 구현·측정은 하지 않았다. 숫자 기준값은 모두 정해야 할 값이다.

## 결론

- VLM 질의(path512_v2)는 바꾸지 않는다. VLM 판단과 amr 탐지 결과를 **규칙으로 합친 최종 상태**를 따로 낸다.
- 규칙은 **안전 쪽으로만 올린다.** 탐지기가 사람·장비·막힘을 찾으면 최종 상태를 올리고, 탐지기가 못 찾았다고 VLM의 판단을 내리지는 않는다(탐지기도 놓칠 수 있음).
- 결과에는 VLM 원래 값, 탐지 근거, 최종 값, 적용 규칙을 모두 남긴다. 어느 쪽 판단인지 항상 알 수 있게 한다.
- 탐지 결과가 없으면(amr 정지·늦음) 최종 상태 = VLM 상태이고 "탐지 없음"으로 표시한다.
- 실행 옵션 `fusion:=off|rules`(기본 off)로 둔다. 기존 `object_context`(프롬프트 넣기)와는 따로 켜고 끈다.

## 근거

- VLM은 영상과 글이 다를 때 글을 따라가는 경향이 있다(Words or Vision, CVPR 2025). 글에만 있는 물체를 영상에 있다고 답하기도 한다(EMNLP 2025). 프롬프트에 넣으면 탐지 오류가 판단에 그대로 섞일 수 있다.
- 결과 단계 결합(decision-level / late fusion)은 각 모델을 그대로 두고 한쪽 결과가 빠져도 처리하기 쉬워 흔히 쓰인다. 실내 로봇 안전 연구도 탐지기 결과에 깊이 기반 안전 거리 규칙을 붙였다.
- 우리 실측: summary 추가형에 고정 상태를 글로 줬을 때 21%가 모순(10/20). path512_v2는 110장 기준으로 검증된 프롬프트다.
- 역할 분담: 사람(YOLO)·장애물 거리(깊이)는 탐지기가 VLM보다 근거가 분명하다. VLM은 장면 전체 문맥(통로가 이어지는지 등)을 본다.

## 입력

| 입력 | 내용 |
|---|---|
| VLM 상태 | people·equipment: `present` / `not_observed` / `unknown`, path: `clear` / `blocked_suspected` |
| amr 탐지 (`/vlm_live/detections`, 같은 프레임) | class_id(person·AMR·cart·forklift·palletjack·`registered:<이름>`·obstacle), score, 박스, 카메라 기준 가장 가까운 점(x 오른쪽, y 아래, z 앞, m) |
| 등록 정보 (`registry_info`) | 등록 물체의 분류(transport_equipment / obstacle / fixed_equipment) |

## 규칙

### 사람 (people)

| 규칙 | 조건 | 최종 |
|---|---|---|
| P1 | person 탐지가 있고 score ≥ **P_SCORE** | `present` (근거: 탐지) |
| P2 | 그 밖 | VLM 값 그대로 |

VLM `present` + 탐지 없음 → `present` 유지(VLM). VLM `unknown` + 탐지 있음 → `present`.

### 운반장비 (equipment)

| 규칙 | 조건 | 최종 |
|---|---|---|
| E1 | AMR·cart·forklift·palletjack 탐지 score ≥ **E_SCORE** | `present` (근거: YOLO) |
| E2 | `registered:<이름>`이고 그 물체 분류가 `transport_equipment` | `present` (근거: 등록 물체) |
| E3 | 그 밖 | VLM 값 그대로 |

등록 분류가 `obstacle`(의자 등)·`fixed_equipment`(키오스크 등)인 물체는 장비로 세지 않는다.

### 경로 (path)

| 규칙 | 조건 | 최종 |
|---|---|---|
| R1 | 종류와 상관없이 탐지(장애물·사람·장비·등록 물체)의 가장 가까운 점이 **진행 통로 안**: `|x| ≤ CORRIDOR_HALF_W`, `MIN_Z ≤ z ≤ BLOCK_Z` | `blocked_suspected` (근거: 깊이) |
| R2 | 그 밖 | VLM 값 그대로 |

- VLM `blocked_suspected` + 통로 안 탐지 없음 → `blocked_suspected` 유지. 깊이로 "막힘"을 "열림"으로 바꾸는 규칙은 넣지 않는다(검은·반사 물체, 얇은 물체는 깊이에 안 잡힐 수 있음).
- 진행 통로는 카메라 정면 기준 직선 근사다. 실제 계획 경로·회전은 반영하지 않는다(AMR 주행 SW 영역).

### 공통

- 탐지 결과가 없으면(`object_context`/`fusion` 상태 unavailable): 최종 = VLM, `fusion.status = "no_detections"`.
- 박스 짧은 변 24px 미만, 깊이 없음(NaN) 탐지는 경로 규칙에 쓰지 않는다(사람·장비 규칙에는 쓴다).

## 결과 JSON (schema 2에 추가)

```json
"states": {"people": "not_observed", "equipment": "not_observed", "path": "clear"},
"fused_states": {"people": "not_observed", "equipment": "present", "path": "blocked_suspected"},
"fusion": {
  "mode": "rules", "version": "fusion_rules_v1", "status": "ok",
  "params": {"P_SCORE": 0.5, "E_SCORE": 0.5, "CORRIDOR_HALF_W": 0.45, "MIN_Z": 0.3, "BLOCK_Z": 1.5},
  "applied": [{"field": "equipment", "rule": "E2", "evidence": ["o12"]},
              {"field": "path", "rule": "R1", "evidence": ["o12"]}]
}
```

- `states`는 지금처럼 VLM 값이다(기존 사용처 영향 없음). 최종 판단은 `fused_states`.
- ACS·TOP800B에 어느 값을 넘길지는 인터페이스 확정 때 정한다.

## 정해야 할 값

| 값 | 뜻 | 초안 | 필요한 정보 |
|---|---|---|---|
| P_SCORE | 사람으로 인정할 YOLO 신뢰도 | 0.5 | amr YOLO 기본 confidence는 0.25. 오탐과 놓침 사이 균형 |
| E_SCORE | 장비로 인정할 YOLO 신뢰도 | 0.5 | 위와 같음 |
| CORRIDOR_HALF_W | 진행 통로 반폭(m) | 0.45 | **AMR 폭**(+여유). 카메라가 AMR 중심에 있는지 |
| MIN_Z | 너무 가까운 점 무시(m) | 0.3 | 카메라 최소 측정 거리, 차체가 보이는지 |
| BLOCK_Z | 이 거리 안의 통로 물체 = 막힘(m) | 1.5 | **AMR 속도·정지 거리**. ACS가 원하는 경고 거리 |

## 평가 방법

1. 사람·장비·경로 정답이 있는 Gemini 기록이 필요하다(110장에는 깊이·amr 탐지가 없다). `live_monitor.py` 기록에 사용자가 장면 정답을 붙인다.
2. 같은 프레임에서 `fusion` off/rules를 비교한다. 항목별 정확도, 경로 차단 검출률, 열린 통로를 막힘으로 잘못 본 비율을 같이 본다.
3. 규칙을 한 번에 하나씩 켜서 각 규칙의 효과를 따로 본다(P → E → R 순).
4. 110장에서는 YOLO 규칙(P1·E1)만 따로 확인할 수 있다(amr YOLO를 정지 영상에 돌려야 함).

## 구현 위치

- Jetson `jetson_vlm`: 같은 프레임의 VLM 결과와 detections가 이미 함께 있다(object_context 연동으로 짝 맞춤 확인). 규칙은 순수 함수 모듈(`src/fusion_rules.py`)로 만들어 단위 검사한다.
- 파라미터는 설정 파일(`config/ipc_vlm.json`의 jetson 항목)과 launch 인자로 둔다.
- 등록 물체 프롬프트 넣기(`object_context`)는 설명 문장 쪽 실험으로 남긴다.
