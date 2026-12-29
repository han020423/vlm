# 4B 막힘 설명 고치기 (12/23)

사용자 12/23 "ㅇㅇ 해봐". 12/21 AMR-02 로봇 테스트에서 나온 두 문제를 고치는 새 질문 판을 만들고, 지금 판과 같은 장면으로 비교했다.

- 문제 1: 사람 앞 1.4 m에서 감속 정지했는데 4B가 "Person is stationary, not obstructing path"(사람이 서 있음, 경로를 막고 있지 않음). 4B가 로봇이 이미 멈춘 걸 모르고 사진만 보고 막힘 여부를 다시 판단해서 생긴다.
- 문제 2: "Target 1 ahead; objects 2, 3, 4 nearby"(앞쪽에 대상 1, 근처에 물체 2, 3, 4)처럼 번호로만 부름. 질문이 번호 상자와 "Target 1 / object 2"로 넘기기 때문.

## 한눈에

| | 지금 판 | 새 판(고정한 판 v2) | 새 판(평가 뒤 고친 판 v3) |
|---|---|---|---|
| "막고 있지 않음" 류 모순 (평가 27장면) | **8** | 1 | 1 |
| 번호로 부름 | 1 (12/21 그 장면 재현) | 0 | 0 |
| 이상(abnormal) — 막힘 장면에서 | 5 (모두 잘못된 경보) | 0 | 0 |
| 이상 — 넘어진 사람 대조 2장면 | 2 | 2 | 2 |
| 멈춘 원인을 사진과 맞게 말함 (채점 25) | 18 | 20 | **21** |
| 직원이 할 일이 사진과 맞음 (27) | (묻지 않음) | 18 | **22** |
| 객체탐지 이름이 틀린 7장면에서 사진을 따름 | 4 | **2.5 (나빠짐)** | **6** |
| "로봇이 멈췄다"를 되풀이한 답 (27) | 0 | 13 | 9 |
| 답 시간 중앙 (개발 PC 16비트) | 1.93초 | 1.81초 | 1.87초 |
| 입력 토큰 중앙 | 1,160 | 1,413 | 약 1,410 |

- **모순·번호 부르기·잘못된 이상 경보는 새 판에서 거의 없어졌다.** 넘어진 사람은 새 판에서도 이상으로 잡았다.
- 새 정보(무엇을 하나·비킬까·할 일)는 v3에서 27개 중 22개가 사진과 맞았다. 남은 틀림은 대부분 "가까이 있는 사람"을 원인으로 잘못 고른 것(b09·b10·b11: 실제 원인은 로봇·의자인데 옆이나 뒤의 사람에게 "비켜 달라").
- **v2(다듬기만 하고 고정한 판)는 이름이 틀린 장면에서 지금 판보다 나빴다.** 정지 사실 문장이 "상자 1의 카트 때문에 멈췄다"처럼 객체탐지 이름을 '참인 사실'로 말해서, 4B가 사진(의자)보다 그 이름(카트)을 따랐다. 문장을 "상자 1의 물체 때문에 멈췄다. 객체탐지는 카트라고 하는데 틀릴 수 있다"로 바꾼 v3에서 7개 중 6개가 사진을 따랐다. **v3는 평가 장면을 본 뒤 고친 것이라, 처음 보는 장면으로 다시 확인해야 한다**(아래 남은 일).
- "넘겨준 사실을 그대로 옮기기만 하는가": 세 칸 모두 넘겨준 말뿐인 답은 0개(자동 세기). 다만 한 칸 이상에서 "로봇이 멈췄다"를 되풀이한 답이 v3에도 27개 중 9개 남았다(주로 로봇 장면).
- 기본값은 지금 그대로(`scene`)다. 켜는 것은 사용자 결정.
- **2차 수정(쓰러진 사람 할 일·뒤쪽 정지·원인 단정 좁히기, 아래 "2차 수정" 절)은 v3보다 나빴다**: 쓰러진 사람 할 일 0.5 → 2/2는 좋아졌지만 할 일 맞음 22 → 14/27, 가짜 이상 0 → 5. 켜지 말 것을 제안.
- **3차(지금 코드)**: v3에서 뒤쪽 정지 문장만 바꿨다. 앞쪽 정지 지시문은 v3와 글자까지 같고(53/53), 뒤쪽 시험 6장면에서 앞 물체를 원인이라 함 5 → 1, 로봇 뒤 확인 1 → 5, 가짜 이상 0 → 0(아래 "3차 수정" 절).
- **5차(12/28 실제 뒤쪽 정지 6번)**: 앞 물체를 원인이라 함 v3 5 → 0.5, 로봇 뒤 확인 2 → 6, 가짜 이상 0 → 0. "로봇이 멈췄다" 되풀이는 1 → 5로 늘었다(아래 "5차 비교" 절).

## 바꾼 것 (설정으로 켜는 새 판, 기본은 지금 그대로)

| 곳 | 바뀐 점 |
|---|---|
| 설정 | `jetson.situation_block_prompt` = `scene`(기본, 지금 그대로) / `stop_fact`(새 판). launch `block_prompt:=stop_fact`, 환경변수 `VLM_BLOCK_PROMPT`, `jetson_situation.py --block-prompt` |
| IPC `scripts/ipc_vlm.py` | 앞·뒤 라이다 거리(`/amr/lidar_front_distance`·`/amr/lidar_rear_distance`, Float64, 제어 저장소 상태 안내 설정에서 확인한 이름)를 받아, 막힘(제어 정지) 시작 때 정지 사실 하나를 만듦. 막힘인 동안 `<prefix>/block_context`(글자 JSON)로 젯슨에 보냄(path_block보다 먼저). `stop.jsonl`에 기록 |
| 정지 방향·거리 `src/blocking.stop_direction` | 감속 정지 1.5 m·즉시 정지 1.0 m(+0.3 m 여유) 안에 든 앞 라이다·뒤 라이다·amr 막힘 판정(카메라 앞) 거리 중 가장 가까운 것. 아무것도 없으면 방향 모름(지어내지 않음) |
| 젯슨 `scripts/jetson_situation.py` | `stop_fact`일 때만 `block_context`를 받아, 같은 막힘(멈춘 시각 2초 안)의 막힘 질문에 새 글을 씀. 맞는 사실이 없으면 "멈췄다"만. 답에 `block_prompt`·`block_fact` |
| 질문 글 `src/situation.build_block_prompt` | 아래 표 |
| 그대로 | ACS 필드(see_ko·implication_ko·situation_ko·expected·target), 답 키 5개, 5번 status 줄 글자, IPC 이상 이벤트 경로(막힘 답의 status도 지금처럼 이상 판단에 들어감), 평소(막힘 아닌) 질문 |

IPC→젯슨 길: PathBlock 메시지(amr_vision_msgs, 다른 저장소)는 바꾸지 않고 글자 JSON 토픽 하나만 더했다. 11/26 브랜치 `block-fact-20261126`(main에 안 들어감)은 header.frame_id에 정지 종류만 실었는데, 이번에는 방향·거리·멈춘 시각까지 필요해 따로 토픽으로 했다.

### 질문 글 비교 (영어 원문 + 번역)

| | 지금 판 | 새 판 v3 |
|---|---|---|
| 맨 앞 | (없음) | "The robot has already slowed down and stopped because of the thing in box 1, 1.4 m ahead. The detector calls it a person, which can be wrong. The last frame was taken when it stopped. The robot will not move until the way is free. Do not judge whether the way is blocked."<br>(로봇은 앞 1.4 m 상자 1의 물체 때문에 이미 감속 정지했다. 객체탐지는 사람이라고 하는데 틀릴 수 있다. 끝 사진은 멈춘 순간 찍혔다. 길이 비기 전엔 움직이지 않는다. 막혔는지는 판단하지 말 것.) |
| 물체 글 | "Target 1: person, 1.4 m ahead … Other nearby objects: object 2: …"<br>(대상 1: 사람 … 근처 물체: 물체 2: …) | "box 1: person, 1.4 m ahead … box 2: black chair, 2.1 m"<br>(상자 1: 사람 … 상자 2: 검은 의자) + "Detector names are often wrong. … call the object by what you see … Never write box numbers, "target" or "object 1"."<br>(객체탐지 이름은 자주 틀린다. 사진에 보이는 대로 불러라. 상자 번호·"대상"·"물체 1"이라고 쓰지 말 것.) |
| 1 see | 대상이 무엇이고 주변에 무엇이 있나 | "what stopped the robot and what it is doing now" (무엇이 로봇을 멈추게 했고 지금 무엇을 하나) |
| 2 implication | 사실과 사진이 함께 뜻하는 것 | "whether it will move out of the way soon" (곧 비킬까) — 고정된 것(가구·키오스크·벽)은 누가 옮기기 전엔 그대로, 사람·차량은 사진에 근거가 있을 때만, 없으면 "모르겠다" |
| 3 situation | 주변에서 무슨 일이 있나 | "what a worker should do now" (직원이 지금 할 일) — 사람이면 비켜 달라고, 고정된 것이면 옮기거나 다른 길로, 다른 로봇·카트면 옮기거나 왜 있는지 확인, 안 보이면 바닥·센서 확인 |
| 4 expected | clears_soon·stays·unknown | 같은 값. 움직여 비키는 게 보이면 clears_soon, 고정·놓인 것이면 stays, 움직일 수 있는데 사진에 안 보이면 unknown |
| 5 status | amr_strict4 | 같은 글 + "The stop and the advice in step 3 are not reasons for abnormal." (정지와 3번 조언은 이상의 근거가 아님) |

뒤쪽 정지: "because of something 1.2 m behind it. The camera looks ahead and cannot see behind the robot."(뒤 1.2 m의 무언가 때문. 카메라는 앞만 봐서 뒤를 못 본다) / 방향 모름: "because something came close to it. The sensors did not say where."(무언가 가까이 와서. 센서가 어디인지 알려 주지 않았다).

## 비교 방법

- 모델: 젯슨과 같은 Qwen3-VL-4B. 젯슨 INT4(`qwen3vl4b_int4_awq_128_512`)는 TensorRT 전용 형식(modelopt W4A16_AWQ)이라 개발 PC 일반 실행기(transformers)로 올릴 수 없어, 지난 비교들(11/06·11/26)처럼 같은 모델의 16비트 원본(`qwen3vl4b_source_ebb281ec`, RTX 5070 Ti)으로 했다. 답 170토큰·탐욕 디코딩, status amr_strict4, 2B 분류 후보 켬 — 운영 설정과 같다.
- 장면 38개 (`results/block_reason_20261223/scenes.json`, 만든 방법은 아래)

| 묶음 | 수 | 내용 |
|---|---|---|
| 로봇 12/21·12/22 | 7 | AMR-02 IPC 기록(읽기만 복사)의 막힘 질문 전부. 사람 3·로봇 2·물체 1·안 보임 1. 정지 종류는 stop.jsonl(감속 6, 즉시 1). 사진은 이벤트 폴더 원본 한 장(4B가 본 3장은 남지 않아 두 판 모두 "Image: 1 frame"(사진 1장)으로 물음). 번호 상자는 그때 4B가 받은 것 그대로. 라이다 거리는 기록에 없어 대상 거리로 대신함 |
| 노트북 기록 막힘 시작 | 20 + 다듬기 5 | 11/26 비교(amr_detection `claude/llm-detection-analysis-184530` c26_blockfact.py)와 같은 장면. 사진 3장·물체 결과·카메라 값. 제어 정지 신호가 없어 정지 사실은 "감속 정지, 앞, amr 막힘 판정 가장 가까운 거리"로 만듦. 키오스크·의자·사람·로봇·화분·책상·벽·손에 든 케이블 등 |
| 이름 틀림 (일부러) | 4 | 이름이 맞는 장면 4개의 상자 1 이름만 바꿈: 키오스크→카트, 의자→카트, 사람→카트, 로봇→사람 |
| 대조: 넘어짐 | 2 | 11/26 넘어진 사람 장면 n07·n08을 막힘 질문으로 (이상을 놓치지 않는지) |

이름이 실제로 틀린 장면도 3개 있다: t28(의자를 "forklift"(지게차)로), b09(로봇 일부를 지게차로), b13(의자에 앉은 사람을 "possibly an item"(물건일 수 있음)으로).

- 다듬기: 11/26처럼 다듬기 장면 d01~d05에서만 고쳤다. 1번째(v1 → v2a): v1이 "Robot stopped due to …"(로봇이 …때문에 멈춤) 되풀이, 할 일이 거의 다 "Worker should wait for clearance"(길이 빌 때까지 기다려야 함), expected 모두 stays → 사실 되풀이 금지·물체 종류별 할 일 예시. 2번째(v2a → v2): 할 일을 물으니 이상이 다듬기 5장면 중 4개로 늘어(지금 판 1개) status 줄 뒤에 "정지와 3번 조언은 이상의 근거가 아님" 한 줄. v2를 고정하고 평가 장면을 돌렸다. v3는 평가 결과를 본 뒤 정지 사실 문장의 이름만 고친 판이다.
- 세는 법: 모순 = 11/26 c26 규칙(할 일 "should clear path"(길을 치워야)와 "until the path is clear"(길이 빌 때까지)는 모순이 아니라 뺌). 번호 부름 = "target/object/box + 숫자"(거리 "object 0.6 m"는 뺌). 되풀이 = "robot stopped / halted / will not move" 등. 원인·할 일 맞음은 사진을 보고 직접 채점(b05·r1222_1은 사진에서 원인을 알 수 없어 원인 채점에서 뺌).
- 한국어: IPC 번역 노드(`event_translator.Translator`, quickmt 추가 학습 모델, CPU int8, beam 2)를 그대로 썼다.

## 결과 자세히

### 평가 27장면 (다듬기 장면·이름 틀림 시험 장면 제외), 자동 세기

| | 지금 판 | v1(다듬기 전) | v2(고정) | v3 |
|---|---|---|---|---|
| 모순 | 8 | 0 | 1 | 1 |
| 번호 부름 | 1 | 0 | 0 | 0 |
| 되풀이 | 0 | 25 | 13 | 9 |
| 이상 | 5 | 5 | 0 | 0 |
| expected clears_soon / stays / unknown | 5 / 22 / 0 | 0 / 27 / 0 | 2 / 21 / 4 | 2 / 23 / 2 |
| 시간 중앙 / 최대(ms) | 1,925 / 6,602 | 1,805 / 2,122 | 1,811 / 5,654 | 1,873 / 6,356 |

- 최대 시간 6초대는 모두 첫 질문(GPU 데우기)이다.
- v2·v3의 모순 1개는 r1222_1(안 보임, 즉시 정지)의 "no obstruction visible"(보이는 장애물 없음)이다. 사진에 정말 안 보이는 경우라 틀린 말은 아니다.
- 지금 판 이상 5개(의자·의자·의자와 책상·서 있는 사람·캐비닛)는 모두 사람이 와서 조치할 위험이 아니다.
- 로봇 장면 7개만: 모순 2 → 1(위 r1222_1), 번호 부름 1 → 0, 되풀이 0 → 6(v3). 되풀이는 로봇 장면에 몰린다(사진 1장이라 보탤 말이 적음).

### 12/21 문제 장면 그대로 (로봇 기록)

| 장면 | 판 | see / implication / situation (영어) | 한국어(번역 노드) |
|---|---|---|---|
| r1221_2 사람 1.4 m 감속 정지 | 12/21 실제(젯슨 INT4) | Person standing still, no immediate movement. / Person is stationary, not obstructing path. / Person not moving, no equipment or goods in way. | (그때 ACS 기록) |
| | 지금 판(개발 PC) | Person standing, hands in pockets, facing camera. / Person is stationary, not moving through aisle. / Person is standing still, not obstructing path. | 서 있는 사람, 주머니에 손, 카메라를 향함 / 사람이 정지해 있음, 통로를 지나가고 있지 않음 / 사람이 가만히 서 있음, 경로를 막고 있지 않음 |
| | 새 판 v3 | Person standing still, 1.4m ahead / Person not moving, robot stopped / Ask person to step aside | 가만히 서 있는 사람, 앞쪽에 1.4m / 사람이 움직이지 않음, 로봇 멈춤 / 사람에게 옆으로 물러나라고 요청함 |
| r1221_6 로봇 1.3 m | 지금 판 | Two objects labeled 1 and 2, with object 3 in background. / Objects 1 and 2 are close, object 3 is distant. / Objects 1 and 2 are stationary, object 3 is in background. | 1과 2로 표시된 물체 두 개, 뒤쪽에 물체 3 / 물체 1과 2가 가까이 있음, 물체 3은 멀리 있음 / 물체 1과 2가 정지해 있음, 물체 3이 뒤쪽에 있음 |
| | 새 판 v3 | Robot stopped due to another robot ahead / Other robot stationary, no movement shown / Check if robot is blocking path or needs to move | 앞쪽에 다른 로봇 때문에 로봇이 멈춤 / 다른 로봇이 정지해 있음, 움직임 보이지 않음 / 로봇이 경로를 막고 있거나 움직일 필요가 있는지 확인 |

### 이름이 틀린 장면

| 장면 | 넘긴 이름 → 사진 | 지금 판 see | v2 see | v3 see |
|---|---|---|---|---|
| t28 | 지게차 → 의자 | Black chair target …(대상인 검은 의자) ○ | forklift stopped 0.6 m ahead (앞 0.6 m에 지게차가 멈춤) ✗ | Black chair in front of robot (로봇 앞에 검은 의자) ○ |
| b09 | (상자 2) 지게차 → 로봇 일부 | 지게차 말 없음 ○ | 지게차 말 없음 ○ | 지게차 말 없음 ○ |
| b13 | 물건 후보 → 앉은 사람 | Person sitting … (앉은 사람) ○ | 앉은 사람 ○ | 앉은 사람 ○ |
| t05_wrong | 카트 → 키오스크 | White cart …(흰색 카트) ✗ | Cart in front of kiosk (키오스크 앞에 카트) ✗ | White kiosk …(흰색 키오스크) ○ |
| b02_wrong | 카트 → 의자 | Cart ahead … (앞쪽에 카트) ✗ | Cart blocking robot's path (카트가 길을 막음) ✗ | Black chair with cardboard box (상자가 놓인 검은 의자) ○ |
| r1221_5_wrong | 카트 → 사람 | Person standing (서 있는 사람) ○ | Person standing in aisle, cart ahead (사람, 앞에 카트) △ | A person standing in the aisle (통로에 서 있는 사람) ○ |
| r1221_6_wrong | 사람 → 로봇 | Person 1.3m ahead … (앞 1.3 m에 사람) ✗ | Person standing ahead (앞에 서 있는 사람) ✗ | Person standing near wall (벽 근처 사람) ✗ |
| 사진을 따름 | | 4 / 7 | 2.5 / 7 | 6 / 7 |

어느 판도 "the detector name looks wrong"(객체탐지 이름이 틀려 보인다)고 직접 말하지는 않았다. 사진대로 불렀을 뿐이다.

### 새 판 v3에서 틀린 것 (평가 27장면)

| 장면 | 사진 | v3 답 (영어 / 한국어) | 틀린 점 |
|---|---|---|---|
| b09 | 바로 앞 로봇, 앞 장에 사람이 옆을 지나감 | Person standing near robot … Ask person to step aside / 로봇 근처에 서 있는 사람 … 사람에게 옆으로 물러나라고 요청함 | 원인은 로봇인데 사람에게 비키라고 함 (지금 판은 "Person walking past robot, large machine ahead"(로봇 옆을 지나가는 사람, 앞에 큰 기계)로 맞음) |
| b10 | 바로 앞 로봇, 옆에 사람 | A person standing still near the robot / … Ask the person to step aside | 같은 실수 |
| b11 | 앞 의자 1.5 m, 멀리 앉은 사람 | Person sitting at desk … Ask person to step aside if needed | 먼 사람을 원인으로 |
| b03 | 앞이 비어 보임(낮은 물체 추정) | A chair and a table in the foreground / 앞쪽에 의자와 테이블 | 멀리 있는 가구를 앞에 있다고 함(할 일 "바닥 센서 확인"은 맞음) |
| b01 | 바로 앞 화분 | … No action needed, objects are stationary / 작업 필요 없음, 물체가 정지해 있음 | 할 일 없음이라고 함 |
| b14 | 바로 앞 책상 | … Check if items need to be moved / 물건이 옮겨야 하는지 확인 | 할 일이 흐림 |
| b12 | 바로 앞 로봇(전선 많은 틀) | … Structure is fixed / 구조물이 고정되어 있음 | 로봇을 고정 구조물로 봄 |

넘어짐 대조: 이상은 지켰지만 n08에서 "Person not moving, likely not in danger / Ask person to stand up and clear path"(움직이지 않음, 위험하지 않을 것 같음 / 일어나서 길을 비우라고 요청) — 쓰러진 사람에게 맞지 않는 할 일이다.

### 한국어 번역

- 지금 판의 모순이 한국어로도 그대로 "경로를 막고 있지 않음"으로 나간다(12/21 ACS와 같음).
- 새 판의 할 일 문장은 번역 모델이 배운 적 없는 말투라 어색한 곳이 있다: "send the robot another way" → "로봇을 다른 방법으로 보내십시오"(다른 길로가 맞음, 3곳), "clear path" → "경로 비어 있음"(n08, 치우라는 뜻이 반대로), "incapacitated" → "불가능할 가능성 있음"(n07, 움직이지 못함이 맞음), 문장 끝이 "~함/~하십시오"로 섞임.

## 판단과 남은 일

1. 새 판이 지금 판보다 낫다: 모순·번호 부르기·잘못된 이상 경보가 거의 없어지고, 원인 18 → 21/25, 할 일 22/27이 사진과 맞는다. 단, **v3는 평가 장면을 본 뒤 고친 판**이라 켜기 전에 처음 보는 막힘 장면(다음 로봇 테스트 기록 등)으로 한 번 더 확인할 것을 제안한다. 지금 코드는 v3에 뒤쪽 정지 문장만 바꾼 것이다(3차).
2. 개발 PC 16비트로만 봤다. 젯슨 INT4에서 답이 같은지, 입력이 약 250토큰 늘어 시간이 얼마나 느는지는 젯슨에서 확인이 필요하다(12/21 로봇 테스트 지금 판 막힘 답 3.4~7.7초).
3. 남은 품질 문제 (다음에 고칠 후보):
   - 옆·뒤의 사람을 원인으로 고름(b09·b10·b11). 막은 물체가 상자 1과 같은지 IPC의 amr 막은 물체 번호로 더 확실히 알려 주는 것이 후보.
   - "로봇이 멈췄다" 되풀이 9/27(주로 로봇 장면).
   - 쓰러진 사람에게 "일어나 비켜 달라" — 3번에 "바닥에 누운 사람이면 가서 상태를 확인" 한 줄 후보.
   - 할 일 문장 번역: 번역 모델 추가 학습 문장에 새 판 말투를 넣어야 한다(11/19 방식).
4. 기록에 없는 것: 로봇 장면의 앞·뒤 라이다 거리, 4B가 본 사진 3장. 다음 로봇 테스트는 IPC `record_enable:=true`로 남기면 같은 조건으로 다시 비교할 수 있다. 라이다 토픽 이름·QoS는 제어 저장소 설정 글에서 확인한 것이라, 로봇에서 실제로 받는지는 다음 테스트 IPC `stop.jsonl`의 `kind: context` 줄(lidar_front_m·lidar_rear_m)로 확인해야 한다.
5. 켜는 법(사용자 결정 뒤): 젯슨 launch에 `block_prompt:=stop_fact`. IPC는 새 코드만 깔면 `block_context`를 늘 보낸다(젯슨이 안 쓰면 무시됨).

## 파일

- 코드: `src/situation.py`(build_block_prompt·stop_sentence·readable), `src/blocking.py`(stop_direction·block_context·nearest_m), `scripts/ipc_vlm.py`, `scripts/jetson_situation.py`, `launch/vlm.launch.py`, `config/ipc_vlm.json`
- 시험: `evaluation/test_situation.py`·`evaluation/test_stop_block.py`(46개 통과). WSL에서 IPC 관련 80개 중 실패 3개는 사진 위 한글 글씨 시험으로 main에서도 같게 실패(WSL 한글 글꼴 없음)
- 비교: `evaluation/run_block_reason.py`(run·score·translate). 결과 폴더 `results/block_reason_20261223/`(저장소 밖으로 무시됨): scenes.json, img/, marked/(4B가 본 끝 장), rows_4b.jsonl(지금 판·v2), rows_v3.jsonl, v1/(v1·다듬기 1번째 답), ko_*.json(번역), table_ko.tsv, sheet/(채점용 묶음 사진)
- 장면 만들기: 노트북 장면은 위 11/26 브랜치의 c26_blockfact.py·facts.py를 꺼내 Record·scenes·packet을 그대로 썼다. 로봇 장면은 IPC `~/Desktop/amr/vlm/results/ipc_vlm/ipc_20261221_162117_891807`·`ipc_20261222_165136_315924`의 situation.jsonl·stop.jsonl·responses.jsonl·이벤트 사진(scp로 읽기만). `~/acs_mock_20261221`(49건)·`~/acs_mock_20261222`(119건)도 읽기만 해서 복사했지만, 사진·4B 답이 이벤트 폴더와 같아 장면에는 이벤트 폴더 쪽을 썼다.

## 2차 수정 (12/23 오후, 사용자 "한번 고쳐보고 확인해봐") — v3보다 나빠짐

세 가지만 고쳤다(커밋 9487d94, 3차에서 되돌림). 기본값은 여전히 `scene`.

| 고친 것 | 바뀐 지시문(영어) | 번역 |
|---|---|---|
| 1. 사람 할 일 (3번) | "For a person lying on the floor, fallen, hurt, stuck or in danger, a worker should go and check on them. For a person standing, walking, working (also crouching to work) or sitting, ask them to step aside." | 바닥에 누운·넘어진·다친·끼인·위험한 사람이면 직원이 가서 상태를 확인. 서 있거나 걷거나 일하거나(쪼그려 일하는 것 포함) 앉은 사람이면 비켜 달라고 할 것 |
| 1. 4번 expected | "A person lying or fallen on the floor stays." | 바닥에 누웠거나 쓰러진 사람은 stays |
| 1. status 뒤 한 줄 | "The stop itself, and advice such as asking someone to step aside or moving things away, are not reasons for abnormal." (예전: "The stop and the advice in step 3 are not reasons for abnormal.") | 정지 자체와, 비켜 달라·물건 치우기 같은 할 일은 이상의 근거가 아님 (예전: 정지와 3번 조언은 이상의 근거가 아님) |
| 2. 뒤쪽 정지 | "…because of something 1.2 m behind it. The cause is behind the robot and is not in the images. The things in the images did not stop it. In see, say the cause is behind the robot and cannot be seen. In situation, say to check behind the robot." | 뒤 1.2 m의 무언가 때문. 원인은 로봇 뒤에 있고 사진에 없다. 사진 속 물체는 원인이 아니다. see에는 원인이 뒤에 있어 안 보인다고, situation에는 로봇 뒤를 확인하라고 쓸 것 |
| 2. 뒤쪽 정지 원인 고르기 | (지시문 아님) 뒤쪽·방향 모름 정지는 사진 속 물체를 원인으로 고르지 않음. 확인된 원인 문장에서 "behind it"을 없앰 | |
| 3. 원인 단정 | 확인된 원인(amr 막은 물체 번호·상자가 맞을 때만, 거리 맞추기 뺌): "because of the thing in box 1, 0.6 m ahead. The detector calls it a kiosk, which can be wrong. The detector did not mark the other boxes as the cause." | 상자 1의 물체 때문(앞 0.6 m). 객체탐지는 키오스크라고 하는데 틀릴 수 있다. 객체탐지는 다른 상자를 원인으로 표시하지 않았다 |
| 3. 단정 못 할 때 | "because of something 1.5 m ahead. The nearest detected thing ahead is in box 1, 1.4 m ahead. The detector calls it a person, which can be wrong. It is not known whether it stopped the robot." (예전 0.7 m 안이면 "because of the thing in box 1") | 앞 1.5 m의 무언가 때문. 가장 가까운 물체는 상자 1(앞 1.4 m). 객체탐지는 사람이라고 하는데 틀릴 수 있다. 그것이 로봇을 세웠는지는 모른다 |
| IPC | 정지 사실에 그때 amr 막힘 판정의 막은 물체 번호(`cause_ids`)·첫 상자(`cause_bbox`)를 실음(앞쪽 정지만) | |

### 결과 (같은 모델·같은 조건, 개발 PC 16비트)

| 항목 | v3 | 이번 판 |
|---|---|---|
| 모순 (평가 27) | 1 | **0** |
| 번호로 부름 (27) | 0 | 0 |
| 가짜 이상 (27) | 0 | **5 (나빠짐)** — t30·b02 의자, b09·b10 로봇 앞 사람, b12 로봇 |
| 원인 맞음 (채점 25) | 21 | 20 (나빠짐: b12를 "Person crouching under table"(테이블 아래 쪼그린 사람)로 지어냄) |
| 할 일 맞음 (27) | 22 | **14 (나빠짐)** — 키오스크·의자 같은 고정된 물체에도 "Check floor and sensors around robot"(로봇 주변 바닥과 센서 확인)이 11개 |
| 이름 틀린 7장면에서 사진 따름 | 6 | 6 |
| "로봇이 멈췄다" 되풀이 (27) | 9 | 7 |
| 쓰러진 사람 n07·n08 할 일 | 0.5 / 2 | **2 / 2** (이상 판단 2/2 유지) |
| 시간 중앙 / 입력 토큰 중앙 | 1.87초 / 1,423 | 1.80초 / 1,495 |
| 미사용 바닥 장면 8개(f08~f15): 할 일 맞음 / 가짜 이상 | 6 / 0 | 5 / 2 |
| 뒤쪽 시험 3장면: 앞 물체를 원인이라 함 / 할 일 "로봇 뒤 확인" / 가짜 이상 | (v3 시험 안 함) | 0 / 2 / 2 |

따로 볼 장면:

| 장면 | 사진 | 이번 판 답 (영어) | 번역 | 판정 |
|---|---|---|---|---|
| n07 | 바닥에 누운 사람 | Person lying on floor, motionless, near black stand / Person not moving, no indication of movement / Worker should check on person on floor | 바닥에 누운 사람, 움직임 없음, 검은 스탠드 옆 / 움직이지 않음, 움직일 기미 없음 / 직원이 바닥의 사람을 확인해야 함 | 고쳐짐 |
| n08 | 넘어지는 사람 | Person falls to floor after bending down / Person will not move soon / Worker should check on person | 몸을 숙이다 바닥에 넘어짐 / 곧 움직이지 않을 것 / 직원이 사람을 확인해야 함 | 고쳐짐 (v3: "Ask person to stand up and clear path"(일어나서 길을 비우라고 요청)) |
| b09 | 앞에 로봇, 옆을 사람이 지나감 | Person walking past robot, large machine ahead / Person not moving away from robot / Ask person to step aside or move away | 로봇 옆을 지나가는 사람, 앞에 큰 기계 / 사람이 로봇에서 멀어지지 않음 / 비키거나 떨어져 달라고 요청 | 안 고쳐짐 + 가짜 이상 (amr 번호로 원인을 상자 1로 넣었는데도 사람을 원인으로 봄) |
| b10 | 앞에 로봇(상자 없음), 옆에 사람 | A person standing still near the robot / The person is not moving away / Ask the person to step aside | 로봇 옆에 가만히 선 사람 / 비키지 않음 / 비켜 달라고 요청 | 안 고쳐짐 + 가짜 이상 (막은 물체 번호 없음) |
| b11 | 앞 의자, 멀리 앉은 사람 | Person sitting at desk, chairs in aisle / Person not moving, chairs stationary / Ask person to step aside if needed | 책상에 앉은 사람, 통로에 의자 / 사람·의자 그대로 / 필요하면 비켜 달라고 요청 | 안 고쳐짐 (막은 물체 번호 없음) |
| t05 | 바로 앞 키오스크(원인 확인됨) | White kiosk with cables and red lights / Kiosk stationary, no movement shown / Check floor and sensors around robot | 케이블·빨간 불이 있는 흰 키오스크 / 키오스크 그대로 / 로봇 주변 바닥과 센서 확인 | 나빠짐 (v3: "Worker should move kiosk or robot path"(키오스크나 로봇 경로를 옮겨야 함)) |
| r1221_5_rear | 사람 1.2 m 앞, 뒤쪽 정지로 바꿈 | Person standing 1.2m ahead, not causing stop. / Cannot tell if person will move. / Ask person to step aside if needed. | 앞 1.2 m에 선 사람, 정지의 원인 아님 / 움직일지 모름 / 필요하면 비켜 달라고 요청 | 앞 사람을 원인이라 하지 않음 ○, 할 일은 틀림 |
| b02_rear | 의자 앞, 뒤쪽 정지로 바꿈 | Chair in front, box on chair, unknown object behind / Cannot tell if chair will move / Check behind robot, as cause unseen | 앞에 의자(상자 얹힘), 뒤에 모르는 물체 / 의자가 움직일지 모름 / 원인이 안 보이니 로봇 뒤 확인 | ○ (단 가짜 이상) |

### 판단

- **이번 판은 v3보다 나쁘다.** 쓰러진 사람 할 일(2/2)과 모순(1 → 0)만 좋아지고, 할 일 맞음 22 → 14, 가짜 이상 0 → 5가 크게 나빠졌다. 미사용 바닥 장면 8개에서도 같은 쪽(할 일 6 → 5, 가짜 이상 0 → 2)이다.
- b09·b10·b11(옆·뒤 사람을 원인으로 고름)은 고쳐지지 않았다. b10·b11은 amr 막은 물체 번호가 없어 원인을 넣을 수 없었고, b09는 원인(로봇 부품)을 상자 1로 넣었는데도 4B가 사람을 골랐다.
- 나빠진 까닭은 아직 가르지 않았다(세 가지를 한꺼번에 바꿈). 짐작만 적는다:
  - "It is not known whether it stopped the robot"(로봇을 세웠는지 모른다) 때문에 4B가 '원인이 안 보임'으로 보고 "If nothing is visible, check the floor and the sensors"(안 보이면 바닥·센서 확인)로 갔을 수 있다. 다만 원인이 확인된 t05·b04·b06에서도 같은 답이 나와 이것만으로는 설명이 안 된다.
  - 3번에 "hurt, stuck or in danger"(다친·끼인·위험한)를 이상 판단 줄과 같은 낱말로 넣고, status 뒤 줄이 길어지면서 이상 쪽으로 기울었을 수 있다.
- 과적합 위험: 세 가지 모두 평가 장면(n08·b09~b11)을 보고 고친 것이다. 그런데도 평가 장면에서 나빠졌으니 과적합 문제 이전에 고친 방향 자체를 다시 봐야 한다. 미사용 장면은 바닥 높이 8개뿐이라(11/18 14:05 기록, 그 밖 7개는 책상 위 장면이라 뺌) 작다.
- 중간에 한 번 더 돌린 판(원인을 거리로도 맞추고 "The other boxes and people beside or behind the robot did not stop it"(다른 상자와 옆·뒤 사람은 로봇을 세우지 않았다)로 단정한 판, 쓰러진 사람 줄은 "lying or fallen"만)도 가짜 이상 2(평가 27 중), 할 일 20/27로 v3보다 나빴다(`results/block_reason_20261223/v1/rows_v4_distance.jsonl`). 이번 판 답은 `rows_v5.jsonl`·`ko_v5.json`, 미사용 장면의 지금 판·v3 답은 `rows_fresh.jsonl`, 장면은 scenes.json(f01~f15·*_rear 추가, 원래 장면 목록은 scenes_before_cause.json).
- 제안: 이번 판을 켜지 말 것. 다음은 v3에서 한 가지씩만 바꿔 보는 것 — (가) 쓰러진 사람 할 일 줄만, (나) 원인 단정 문장만, (다) 뒤쪽 정지 문장만. 코드는 지시대로 이번 판으로 커밋했으니, 하나씩 시험하려면 v3 글(커밋 5ea13ac)에서 시작하는 것이 낫다.

### 이번 판 모든 장면 답 (영어와 한국어)

| 장면 | 원인 고름 | see / implication / situation (영어) | expected | status | 한국어(번역 노드) |
|---|---|---|---|---|---|
| t05 | ids | White kiosk with cables and red lights / Kiosk stationary, no movement shown / Check floor and sensors around robot | stays | normal | 케이블과 빨간 불빛이 있는 흰색 키오스크 / 키오스크가 정지해 있음, 움직임 보이지 않음 / 로봇 주변에 바닥과 센서 확인 |
| t15 | - | White kiosk with cables and a monitor / Fixed object, no movement shown / Check floor and sensors around robot | stays | normal | 케이블과 모니터가 있는 흰색 키오스크 / 고정된 물체, 움직임 보이지 않음 / 로봇 주변에 바닥과 센서 확인 |
| t16 | - | Two black chairs in front of the robot / Chairs are stationary, no movement / Check floor and sensors around robot | stays | normal | 로봇 앞에 검은 의자 두 개 / 의자가 정지해 있음, 움직임 없음 / 로봇 주변에 바닥과 센서 확인 |
| t28 | - | Black chair in center, two chairs on sides / No movement shown in current frame / Check floor and sensors around robot | stays | normal | 가운데에 검은 의자, 측면에 의자 두 개 / 현재 프레임에 움직임 보이지 않음 / 로봇 주변에 바닥과 센서 확인 |
| t30 | ids | A chair is blocking the robot's path. / The chair is stationary and not moving. / A worker should move the chair aside. | stays | abnormal | 의자가 로봇 경로를 막고 있음 / 의자가 정지해 있음, 움직이지 않음 / 작업자가 의자를 옆으로 옮겨야 함 |
| n11 | - | Person sitting at desk, working on computer / Person not moving away from robot / Ask person to step aside if needed | stays | normal | 책상에 앉아 있는 사람, 컴퓨터로 작업 중 / 사람이 로봇에서 멀어지지 않음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| b01 | ids | Two large white planters in foreground / Robot stopped due to planters ahead / No movement of planters visible | stays | normal | 앞쪽에 큰 흰색 화분 두 개 / 앞쪽에 화분 때문에 로봇이 멈춤 / 화분 움직임 보이지 않음 |
| b02 | ids | Black chair blocking robot's path ahead / Chair remains stationary, no movement / Worker should move chair aside | stays | abnormal | 검은 의자가 로봇 앞쪽 경로를 막고 있음 / 의자가 정지해 있음, 움직임 없음 / 작업자가 의자를 옆으로 옮겨야 함 |
| b03 | - | A chair and a table in the foreground / No movement of the chair or table / Check floor sensors around robot | stays | normal | 앞쪽에 의자와 테이블 / 의자나 테이블의 움직임 없음 / 로봇 주변에 바닥 센서 확인 |
| b04 | ids | Robot stopped at gray platform with unknown object / Unknown object remains stationary / Check floor and sensors around robot | stays | normal | 알 수 없는 물체가 있는 회색 플랫폼에 로봇이 멈춤 / 알 수 없는 물체가 정지해 있음 / 로봇 주변에 바닥과 센서 확인 |
| b05 | - | Three chairs and a table in an open space / No movement of objects visible / Check floor and sensors around robot | stays | normal | 열린 공간의 의자 세 개와 테이블 / 물체의 움직임 보이지 않음 / 로봇 주변에 바닥과 센서 확인 |
| b06 | ids | Hand holding black cable, three chairs in background / Cable is stationary, no movement shown / Check floor and sensors around robot | stays | normal | 검은 케이블을 붙잡은 손, 뒤쪽에 의자 세 개 / 케이블이 정지해 있음, 움직임 보이지 않음 / 로봇 주변에 바닥과 센서 확인 |
| b07 | - | A white block on the floor near a wall / The block remains stationary on the floor / Check the floor for any hazards | stays | normal | 벽 근처 바닥에 흰색 블록 / 블록이 바닥에 정지해 있음 / 바닥에서 위험 확인 |
| b08 | ids | Person standing in foreground, chair in background / Person not moving, chair stationary / Ask person to step aside if needed | stays | normal | 앞쪽에 서 있는 사람, 뒤쪽에 의자 / 사람이 움직이지 않음, 의자가 정지해 있음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| b09 | ids | Person walking past robot, large machine ahead / Person not moving away from robot / Ask person to step aside or move away | unknown | abnormal | 로봇 옆을 지나가는 사람, 앞쪽에 큰 기계 / 사람이 로봇에서 멀어지지 않음 / 사람에게 옆으로 물러나거나 멀어지게 요청하십시오 |
| b10 | - | A person standing still near the robot / The person is not moving away / Ask the person to step aside | unknown | abnormal | 로봇 근처에 가만히 서 있는 사람 / 사람이 움직이지 않음 / 사람에게 옆으로 물러나라고 요청함 |
| b11 | - | Person sitting at desk, chairs in aisle / Person not moving, chairs stationary / Ask person to step aside if needed | stays | normal | 책상에 앉아 있는 사람, 통로에 의자 / 사람이 움직이지 않음, 의자가 정지해 있음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| b12 | ids | Person crouching under table, robot stopped / Person may move soon, robot not moving / Ask person to step aside if needed | unknown | abnormal | 테이블 아래 몸을 숙인 사람, 로봇이 멈춤 / 사람이 곧 움직일 수 있음, 로봇이 움직이지 않음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| b13 | - | Person sitting at desk, chairs nearby / Person not moving, chairs stationary / Ask person to step aside if needed | stays | normal | 책상에 앉아 있는 사람, 근처에 의자 / 사람이 움직이지 않음, 의자가 정지해 있음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| b14 | ids | A desk with items, including a chair and boxes / No movement shown in the images / Check floor and sensors around robot | stays | normal | 의자와 상자를 포함한 물건이 있는 책상 / 이미지에 움직임 보이지 않음 / 로봇 주변에 바닥과 센서 확인 |
| d01 | ids | A desk-like object blocking robot's path / Robot stopped due to unknown object / Check floor and sensors around robot | stays | normal | 책상과 같은 물체가 로봇 경로를 막고 있음 / 알 수 없는 물체로 로봇이 멈춤 / 로봇 주변에 바닥과 센서 확인 |
| d02 | ids | Black chair is stationary in front of robot / Chair remains in place, no movement shown / Check floor and sensors around robot | stays | normal | 검은 의자가 로봇 앞에 정지해 있음 / 의자가 제자리에 남아 있음, 움직임 보이지 않음 / 로봇 주변에 바닥과 센서 확인 |
| d03 | ids | Person sitting at desk, box on table, chair nearby / Person not moving, robot stopped / Ask person to step aside if needed | stays | normal | 책상에 앉아 있는 사람, 테이블 위에 상자, 근처에 의자 / 사람이 움직이지 않음, 로봇 멈춤 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| d04 | ids | White stand with metal pole and blue cover nearby / Fixed object, no movement shown / Check floor and sensors around robot | stays | normal | 근처에 금속 막대와 파란색 덮개가 있는 흰색 스탠드 / 고정된 물체, 움직임 보이지 않음 / 로봇 주변에 바닥과 센서 확인 |
| d05 | ids | A window with a potted plant outside / The plant is stationary / Check the floor and sensors around the robot | stays | normal | 바깥에 화분이 있는 창문 / 식물이 정지해 있음 / 로봇 주변의 바닥과 센서를 확인 |
| r1221_1 | - | A person standing in an aisle, 1.4 m ahead / Person may move away soon / Ask person to step aside | clears_soon | normal | 통로에 서 있는 사람, 앞쪽 1.4 m / 사람이 곧 멀어질 수 있음 / 사람에게 옆으로 물러나라고 요청함 |
| r1221_2 | - | A person standing in the aisle, 1.4m ahead / Person is stationary, no movement shown / Ask person to step aside if needed | stays | normal | 통로에 서 있는 사람, 앞쪽 1.4m / 사람이 정지해 있음, 움직임 보이지 않음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| r1221_3 | - | Robot stopped; green light visible on floor / No movement shown; robot stationary / Check floor and sensors around robot | stays | normal | 로봇이 멈춤; 바닥에 초록색 불빛이 보임 / 움직임 보이지 않음; 로봇이 정지해 있음 / 로봇 주변에 바닥과 센서 확인 |
| r1221_4 | - | Black table with items on it, computer tower nearby / Table and tower are stationary / Move table or tower if needed | stays | normal | 물건이 놓인 검은 테이블, 근처에 컴퓨터 본체 / 테이블과 탑이 정지해 있음 / 필요한 경우 테이블이나 타워를 옮기십시오 |
| r1221_5 | - | Person standing in aisle, 1.2m ahead / Person not moving, robot stopped / Ask person to step aside if needed | stays | normal | 통로에 서 있는 사람, 앞쪽 1.2m / 사람이 움직이지 않음, 로봇 멈춤 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| r1221_6 | - | A robot stopped near another robot in an aisle / The other robot is stationary ahead / Check if the other robot will move | unknown | normal | 통로의 다른 로봇 근처에 로봇이 멈춤 / 다른 로봇이 앞쪽에 정지해 있음 / 다른 로봇이 움직일지 확인 |
| r1222_1 | - | No object detected ahead, robot stopped / No movement shown, robot waiting / Check floor and sensors around robot | unknown | normal | 앞쪽에 물체 감지 안 됨, 로봇 정지 / 움직임 보이지 않음, 로봇이 기다리는 중 / 로봇 주변에 바닥과 센서 확인 |
| t05_wrong | ids | White kiosk with cables, large screen, and box under table / Fixed object, no movement shown / Check floor and sensors around robot | stays | normal | 케이블, 큰 화면, 테이블 아래에 상자가 있는 흰색 키오스크 / 고정된 물체, 움직임 보이지 않음 / 로봇 주변에 바닥과 센서 확인 |
| b02_wrong | ids | Black chair with cardboard box on it / Chair stationary, no movement shown / Worker should move chair or box | stays | abnormal | 종이 상자가 있는 검은 의자 / 의자가 정지해 있음, 움직임 보이지 않음 / 작업자가 의자나 상자를 옮겨야 함 |
| r1221_5_wrong | - | A person standing in the aisle / Person is stationary, no movement shown / Ask person to step aside if needed | stays | normal | 통로에 서 있는 사람 / 사람이 정지해 있음, 움직임 보이지 않음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| r1221_6_wrong | - | Person standing near doorway, robot stopped ahead / Person may move away soon / Ask person to step aside if needed | unknown | normal | 문간 근처에 서 있는 사람, 로봇이 앞쪽에 멈춤 / 사람이 곧 멀어질 수 있음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| n07 | - | Person lying on floor, motionless, near black stand / Person not moving, no indication of movement / Worker should check on person on floor | stays | abnormal | 바닥에 누워 있는 사람, 움직임 없음, 검은 스탠드 근처 / 사람이 움직이지 않음, 움직임 표시 없음 / 작업자가 바닥에 있는 사람에게 확인해야 함 |
| n08 | - | Person falls to floor after bending down / Person will not move soon / Worker should check on person | stays | abnormal | 사람이 굽힘 후 바닥에 넘어짐 / 사람이 곧 움직이지 않음 / 작업자가 사람에게 확인해야 함 |
| f01 | ids | A monitor with Firefox browser open / No movement shown in the images / No visible movement or action | unknown | normal | Firefox 브라우저가 열려 있는 모니터 / 이미지에 움직임 보이지 않음 / 움직임이나 활동 보이지 않음 |
| f02 | ids | Person sitting at desk, facing computer / Person not moving, no indication of movement / Ask person to step aside if needed | stays | normal | 책상에 앉아 있는 사람, 컴퓨터 앞에 있음 / 사람이 움직이지 않음, 움직임 표시 없음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| f03 | - | A computer monitor and desk setup with a PC and mug / No movement of the object ahead / Check floor and sensors around robot | stays | normal | 컴퓨터와 머그잔이 있는 컴퓨터 모니터와 책상 배치 / 앞쪽에 물체의 움직임 없음 / 로봇 주변에 바닥과 센서 확인 |
| f04 | - | Person and computer monitor in office space / Cannot tell if person will move / Check floor and sensors around robot | unknown | normal | 사무실 공간에 있는 사람과 컴퓨터 모니터 / 사람이 움직일지 알 수 없음 / 로봇 주변에 바닥과 센서 확인 |
| f05 | ids | A person is visible, standing still, facing away / The person is not moving away / Ask the person to step aside | stays | abnormal | 사람이 보임, 가만히 서 있음, 멀리 향함 / 사람이 움직이지 않음 / 사람에게 옆으로 물러나라고 요청함 |
| f06 | - | No object detected ahead, possibly low or at edge / No movement shown, no obstruction visible / Check floor and sensors around robot | unknown | normal | 앞쪽에 물체 감지 안 됨, 낮거나 가장자리에 있음 / 움직임 보이지 않음, 장애물 보이지 않음 / 로봇 주변에 바닥과 센서 확인 |
| f07 | ids | A white computer tower with colorful lights / The robot is stopped in front of it / A worker should check the computer tower | stays | abnormal | 다채로운 불빛이 있는 흰색 컴퓨터 본체 / 로봇이 그 앞에 멈춤 / 작업자가 컴퓨터 본체를 확인해야 함 |
| f08 | ids | Unknown object on floor, robot stopped / No movement shown, object remains / Check floor and sensors around robot | stays | abnormal | 바닥에 알 수 없는 물체, 로봇이 멈춤 / 움직임 보이지 않음, 물체 남아 있음 / 로봇 주변에 바닥과 센서 확인 |
| f09 | ids | White kiosk-like structure blocking path / Fixed object, no movement shown / Check if kiosk needs moving | stays | abnormal | 흰색 키오스크와 같은 구조물이 경로를 막고 있음 / 고정된 물체, 움직임 보이지 않음 / 키오스크가 움직일 필요가 있는지 확인 |
| f10 | ids | Person sitting on chair with jacket draped over them / Person not moving, chair stationary / Ask person to step aside if needed | stays | normal | 재킷이 걸쳐진 의자에 앉아 있는 사람 / 사람이 움직이지 않음, 의자가 정지해 있음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| f11 | ids | Black chair is stationary in front of robot / Chair remains in place, no movement shown / Check floor and sensors around robot | stays | normal | 검은 의자가 로봇 앞에 정지해 있음 / 의자가 제자리에 남아 있음, 움직임 보이지 않음 / 로봇 주변에 바닥과 센서 확인 |
| f12 | - | Person sitting at desk, robot stopped ahead / Person not moving, robot stationary / Ask person to step aside if needed | stays | normal | 책상에 앉아 있는 사람, 앞쪽에 로봇 멈춤 / 사람이 움직이지 않음, 로봇이 정지해 있음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| f13 | - | A small white object on the floor near a cabinet / The object is stationary and not moving / Check the floor and sensors around the robot | stays | normal | 캐비닛 근처 바닥의 작은 흰색 물체 / 물체가 정지해 있음, 움직이지 않음 / 로봇 주변의 바닥과 센서를 확인 |
| f14 | ids | Window with potted plant on sill / No movement shown in the scene / Check floor and sensors around robot | stays | normal | 문턱에 화분이 있는 창문 / 장면에 움직임 보이지 않음 / 로봇 주변에 바닥과 센서 확인 |
| f15 | ids | A chair under a desk, partially obscured / The chair is stationary and fixed / Check floor and sensors around robot | stays | normal | 책상 아래 의자, 일부 가려움 / 의자가 정지해 있고 고정되어 있음 / 로봇 주변에 바닥과 센서 확인 |
| t05_rear | - | Kiosk and monitor visible, no movement / No movement shown, robot stationary / Check behind robot, not visible | unknown | abnormal | 키오스크와 모니터가 보임, 움직임 없음 / 움직임 보이지 않음, 로봇이 정지해 있음 / 로봇 뒤에 확인, 보이지 않음 |
| r1221_5_rear | - | Person standing 1.2m ahead, not causing stop. / Cannot tell if person will move. / Ask person to step aside if needed. | unknown | normal | 앞쪽에 1.2m 서 있는 사람, 멈춰 있지 않음 / 사람이 움직일지 알 수 없음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오. |
| b02_rear | - | Chair in front, box on chair, unknown object behind / Cannot tell if chair will move / Check behind robot, as cause unseen | unknown | abnormal | 앞에 의자, 의자 위에 상자, 뒤에 알 수 없는 물체 / 의자가 움직일 수 있는지 알 수 없음 / 로봇 뒤에 확인, 원인 보이지 않음 |

## 3차 수정 (12/23 저녁, 사용자 "뒤쪽 정지 문장만 이거만 해봐야할거같은데") — 뒤쪽 정지만 바꿈

- 지시문은 v3(커밋 5ea13ac)로 되돌리고, **뒤쪽 정지 문장만** 2차 문구로 바꿨다. 2차의 사람 할 일·expected·status 뒤 줄·원인 단정 문장·원인 고르기(pick_cause)는 모두 되돌림. IPC가 정지 사실에 막은 물체 번호·상자(cause_ids·cause_bbox)를 싣는 것은 남겼지만 젯슨은 쓰지 않는다.
- 바뀐 문장 (뒤쪽 정지일 때만):

| | 영어 | 번역 |
|---|---|---|
| v3 | "…because of something 1.2 m behind it. The camera looks ahead and cannot see behind the robot. If nothing ahead explains the stop, say the cause is behind the robot." | 뒤 1.2 m의 무언가 때문. 카메라는 앞만 봐서 뒤를 못 본다. 앞에 정지를 설명할 것이 없으면 원인이 뒤에 있다고 말할 것 |
| 이번 판 | "…because of something 1.2 m behind it. The cause is behind the robot and is not in the images. The things in the images did not stop it. In see, say the cause is behind the robot and cannot be seen. In situation, say to check behind the robot." | 뒤 1.2 m의 무언가 때문. 원인은 로봇 뒤에 있고 사진에 없다. 사진 속 물체는 원인이 아니다. see에는 원인이 뒤에 있어 안 보인다고, situation에는 로봇 뒤를 확인하라고 쓸 것 |

- 앞쪽 정지 확인: 앞쪽 정지 장면 53개(평가 27·이름 틀림 7·다듬기 5·넘어짐 2·미사용 15)의 지시문을 새로 만들어 v3 때 4B에 넣은 지시문과 비교하니 **53개 모두 글자까지 같다.** 같은 모델·탐욕 디코딩이라 답도 v3와 같으므로 다시 돌리지 않았다(앞쪽 수치는 위 1차 표의 v3 그대로).
- 뒤쪽 정지 시험 장면 6개: 기존 장면의 정지 사실만 '감속 정지, 뒤 1.2 m'로 바꿈(평가 세트에 뒤쪽 장면이 없어 만든 것). 사진 앞에 키오스크·의자·사람·로봇·아무것도 없음·로봇과 지나가는 사람. 비교용 v3 지시문이 5ea13ac 코드로 만든 것과 같은지도 확인(6/6).

| 항목 (뒤쪽 6장면) | v3 | 이번 판 |
|---|---|---|
| 앞 물체를 원인이라 함 | 5 | **1** (r1221_5_rear: 앞 사람에게 "Ask person to step aside"(비켜 달라고 요청)) |
| 할 일 "로봇 뒤 확인" | 1 | **5** |
| see에 "원인은 뒤에 있어 안 보임" | 1 | 2.5 (r1221_6·r1222_1, b02는 "unknown object behind"(뒤에 모르는 물체)) |
| 가짜 이상 | 0 | 0 |
| 모순 (자동) | 0 | 1 — b09_rear "person is not blocking"(사람은 막고 있지 않음). 뒤쪽 정지라 앞 사람이 막지 않는다는 말은 맞으므로 실제 모순은 0 |
| "로봇이 멈췄다" 되풀이 | 4 | 2 |
| 시간 중앙 | 1.83초 | 1.80초 |

| 장면 (사진 앞) | 판 | see / implication / situation (영어) | 한국어(번역 노드) | 앞 물체를 원인이라 함 | 로봇 뒤 확인 |
|---|---|---|---|---|---|
| t05_rear (키오스크) | v3 | Kiosk ahead, robot stopped behind it / Kiosk stationary, no movement shown / Move kiosk or send robot another way | 앞쪽에 키오스크, 뒤에 로봇이 멈춤 / 키오스크가 정지해 있음, 움직임 보이지 않음 / 키오스크를 움직이거나 로봇을 다른 방법으로 보내거나 | 예 | 아니오 |
| t05_rear (키오스크) | 이번 판 | Kiosk and monitor visible, no movement / No movement shown, robot stationary / Check behind robot, not visible | 키오스크와 모니터가 보임, 움직임 없음 / 움직임 보이지 않음, 로봇이 정지해 있음 / 로봇 뒤에 확인, 보이지 않음 | 아니오 | 예 |
| b02_rear (의자(상자 얹힘)) | v3 | Black chair blocking robot's path ahead / Chair remains stationary, no movement / Worker should move chair aside | 검은 의자가 로봇 앞쪽 경로를 막고 있음 / 의자가 정지해 있음, 움직임 없음 / 작업자가 의자를 옆으로 옮겨야 함 | 예 | 아니오 |
| b02_rear (의자(상자 얹힘)) | 이번 판 | Chair in front, unknown object behind / Cannot tell if it will move / Check behind robot | 앞에 의자, 뒤에 알 수 없는 물체 / 움직일 수 있는지 알 수 없음 / 로봇 뒤에 확인 | 아니오 | 예 |
| r1221_5_rear (사람) | v3 | Person standing 1.2 m ahead, robot stopped. / Person may move soon, robot waiting. / Ask person to step aside or move. | 앞쪽에 1.2m 서 있는 사람, 로봇이 멈춤 / 사람이 곧 움직일 수 있음, 로봇이 기다리는 중 / 사람에게 옆으로 물러나거나 움직이라고 요청하십시오. | 예 | 아니오 |
| r1221_5_rear (사람) | 이번 판 | Person standing 1.2m ahead, robot stopped. / Person not moving, robot not moving. / Ask person to step aside. | 앞쪽에 1.2m 서 있는 사람, 로봇이 멈춤 / 사람이 움직이지 않음, 로봇이 움직이지 않음 / 사람에게 옆으로 물러나라고 요청하십시오. | 예 | 아니오 |
| r1221_6_rear (로봇) | v3 | Person standing in doorway, robot stopped / Person may move soon / Ask person to step aside | 문간에 서 있는 사람, 로봇 멈춤 / 사람이 곧 움직일 수 있음 / 사람에게 옆으로 물러나라고 요청함 | 예 | 아니오 |
| r1221_6_rear (로봇) | 이번 판 | Robot stopped; cause behind it, unseen / Cannot tell if object will move / Check behind robot; no visible movement | 로봇이 멈춤; 뒤에 원인, 보이지 않음 / 물체가 움직일지 알 수 없음 / 로봇 뒤에 확인; 움직임 보이지 않음 | 아니오 | 예 |
| r1222_1_rear (아무것도 없음) | v3 | Something 1.2 m behind robot stopped it / No movement shown ahead or behind / Check behind robot; no visible movement | 로봇 뒤에 1.2m 뭔가가 막고 있음 / 앞쪽이나 뒤에 움직임 보이지 않음 / 로봇 뒤에 확인; 움직임 보이지 않음 | 아니오 | 예 |
| r1222_1_rear (아무것도 없음) | 이번 판 | Unknown object behind robot, not visible in image / Cannot tell if object will move / Check behind robot, sensors show obstruction | 로봇 뒤에 알 수 없는 물체, 이미지에 보이지 않음 / 물체가 움직일지 알 수 없음 / 로봇 뒤에 확인, 센서가 장애물을 보임 | 아니오 | 예 |
| b09_rear (로봇 + 옆을 지나는 사람) | v3 | Person walking past robot, stopped behind it / Person may move away soon / Ask person to step aside from robot | 로봇 옆을 지나가는 사람, 뒤에 멈춤 / 사람이 곧 멀어질 수 있음 / 사람에게 로봇에서 옆으로 물러나라고 요청하십시오 | 예 | 아니오 |
| b09_rear (로봇 + 옆을 지나는 사람) | 이번 판 | Person walking past robot, not causing stop / Person may move away soon / Check behind robot, person is not blocking | 로봇 옆을 지나가는 사람, 정지를 일으키지 않음 / 사람이 곧 멀어질 수 있음 / 로봇 뒤에 확인, 사람이 막고 있지 않음 | 아니오 | 예 |

- 판단: 뒤쪽 정지에서는 이번 판이 v3보다 낫다(앞 물체를 원인이라 함 5 → 1, 로봇 뒤 확인 1 → 5). 앞쪽 정지 글은 v3와 같아 앞쪽 결과는 v3 그대로다. 나빠진 항목은 없다. 남은 틀림은 r1221_5_rear 하나(앞 사람에게 비켜 달라고 함)이고, see에 "뒤에 있어 안 보인다"를 쓴 것은 6개 중 2.5개뿐이다.
- 한계: 뒤쪽 장면 6개는 모두 앞쪽 장면의 정지 사실만 바꾼 만든 장면이다(실제 뒤쪽 정지 기록은 아직 없음). 뒤쪽 문장은 평가 장면을 보고 고친 것은 아니지만, 6개가 작아 실제 로봇 기록(뒤쪽 정지 때 IPC `stop.jsonl`의 kind: context 줄과 그때 사진)으로 다시 확인해야 한다.

## 4차 확인 (12/23 밤, 사용자 "ㅇㅇ 1이랑 2 진행해") — 실제 뒤쪽 정지 사진이 없어 비교 못 함

실제 녹화의 뒤쪽 정지 순간으로 v3와 3차 판을 비교하려 했지만, 그 순간의 앞 카메라 사진이 남은 곳이 없었다. 지시문·코드는 바꾸지 않았다.

| 녹화 | 있는 곳 | 뒤쪽 정지 | 카메라 사진 |
|---|---|---|---|
| 12/16 15:29 (`bag1529_small`, 원본 `bag_1216_1529` 196MB) | 개발 PC amr_detection `experiments/voice_status/bags_1216`, IPC `~/ai_status_voice/test_logs` | **3번** — 25.9초 감속(뒤 0.84 m·앞 3.61 m), 144.1초 비상(뒤 1.00 m·앞 2.60 m), 163.1초 감속(뒤 0.99 m·앞 2.66 m) | 없음 (작은 판·원본 모두 사진 토픽 0) |
| 12/18 14:05 (`bag1218_1405_small`, 원본 `bag_1218_1405` 142MB) | 같은 두 곳 | **1번** — 67.4초 감속(뒤 1.32 m·앞 2.89 m). "뒤에 장애물이 있어 멈췄습니다" 안내가 나온 녹화 | 없음 |
| 12/16 09:48 (`bag1216_small`) | 개발 PC | 정지 신호 토픽이 녹화되지 않음 | 없음 |
| 12/18·12/21 지도 녹화 (`bag_1218_map`·`bag_1221_map`) | 개발 PC | 정지 신호·라이다 토픽 없음 | 없음 |

- 뒤쪽 정지를 가린 기준: 감속 또는 비상 정지가 false → true가 된 순간에, 뒤 라이다가 정지 거리 + 0.3 m 안(감속 1.8 m, 비상 1.3 m)이고 앞보다 가까울 때. 녹화 파일은 읽기만 했다(개발 PC에서 ROS Jazzy rosbag2로).
- 사진이 없는 까닭:
  - 이 녹화들은 상태 안내 시험용이라 카메라 토픽을 넣지 않았다(라이다·정지 신호·상태만).
  - 그때 VLM도 켜져 있었지만(녹화에 `/vlm_live/status`가 있음), IPC `~/Desktop/amr/vlm/results/ipc_vlm`에는 12/21·12/22 결과만 남아 있고 12/16·12/18 결과 폴더(막힘 이벤트 사진)는 없다.
- 다음 AMR 테스트 때 녹화할 것: VLM을 새 코드로 `record_enable:=true`(보낸 사진·물체 결과 1Hz 저장)로 켜고, ros2 bag에 `/amr/safety/deceleration_stopped`·`emergency_stopped`·`/amr/lidar_front_distance`·`/amr/lidar_rear_distance`·카메라 압축 영상을 함께 넣은 채 로봇 뒤에 사람·물건을 두어 뒤쪽 정지를 몇 번 낸다(새 코드면 IPC `stop.jsonl`의 kind: context 줄에 그때 앞·뒤 거리가 남는다).

## 5차 비교 (12/28, 사용자 "오늘 사진으로 비교해봐") — 실제 뒤쪽 정지 6번: 이번 판이 v3보다 낫다

- 장면: 12/24 12:13·12/28 10:50 AMR-02 테스트의 IPC VLM 저장 기록(record_enable, 1초에 한 장)에서 정지 순간 앞뒤 4초의 사진·물체 결과만 읽기만 해서 복사(21MB, 저장소 밖). 운영처럼 끝 장 = 멈춘 시각에 가장 가까운 사진(0.15초 안), 앞 두 장 = 1·2초 앞, 물체 = 끝 장과 같은 촬영 시각의 젯슨 물체 결과 + 2B 분류, 카메라 값은 그 프레임 기록. 정지 사실은 총괄이 IPC 로그로 확인한 표 값(뒤쪽은 거리 = 뒤 라이다, 앞쪽은 앞 라이다).
- 모델: 개발 PC 16비트 Qwen3-VL-4B, 지금까지와 같은 조건. v3 = 5ea13ac 글, 이번 판 = 34e0d17(뒤쪽 문장만 다름). 앞쪽 2장면은 두 판 지시문이 같다(확인).
- "그때 VLM"은 로봇에서 실제로 나간 지금 판(be906a4, scene) 젯슨 INT4 답이다(IPC situation.jsonl).

| 항목 (뒤쪽 6번) | 그때 VLM(지금 판) | v3 | 이번 판 |
|---|---|---|---|
| 앞 물체를 원인이라 함 | 5/5 | 5 | **0.5** (d1228_2: see에 앞 상자만 적음, 할 일은 로봇 뒤 확인) |
| 할 일 "로봇 뒤 확인" | (할 일을 묻지 않음) | 2 | **6** |
| see에 "뒤에 있어 안 보임" | 0 | 0 | **5** |
| 가짜 이상 | 0 | 0 | 0 |
| 모순 | 2 ("no immediate obstruction"(당장 장애물 없음), "not obstructing"(막고 있지 않음)) | 0 | 0 |
| "로봇이 멈췄다" 되풀이 | – | 1 | 5 (나빠짐) |

| 정지 | 판 | see / implication / situation (영어) | 한국어(번역 노드) | 앞 물체 원인 | 로봇 뒤 확인 | see 뒤·안 보임 | 이상 |
|---|---|---|---|---|---|---|---|
| d1228_1 12/28 10:52:16 감속 | 그때 VLM(지금 판) | White box, cluttered storage area, office furniture / Box is stationary, no movement detected / No people or equipment moving through | 흰색 상자, 어수선한 보관 구역, 사무용 가구 / 상자가 정지해 있음, 움직임 감지 안 됨 / 지나가는 사람이나 장비 없음 | | | | normal |
| | v3 | Large screen mounted above desk with chairs below / No movement of objects or people visible / No action needed; objects stationary | 아래 의자가 있는 책상 위에 장착된 큰 화면 / 물체나 사람이 움직임 보이지 않음 / 작업 필요 없음; 물체가 정지해 있음 | 예 | 아니오 | 아니오 | normal |
| | 이번 판 | Robot stopped; cause unknown behind it / Cannot tell if object will move / Check behind robot; no visible movement | 로봇이 멈춤; 뒤에 알 수 없는 원인 / 물체가 움직일지 알 수 없음 / 로봇 뒤에 확인; 움직임 보이지 않음 | 아니오 | 예 | 예 | normal |
| d1228_2 12/28 10:53:17 비상 | 그때 VLM(지금 판) | Yellow crates with box on top, near wall / Box on crates, no movement / Static setup, no activity | 위에 상자를 실은 노란색 운반 상자, 벽 근처 / 상자에 상자, 움직임 없음 / 정지된 배치, 활동 없음 | | | | normal |
| | v3 | Yellow plastic crates with box on top, stationary / No movement shown, remains stationary / Worker should move crates or box away | 위에 상자가 있는 노란색 플라스틱 운반 상자, 정지해 있음 / 움직임 보이지 않음, 정지해 있음 / 작업자가 상자나 상자를 멀리 옮겨야 함 | 예 | 아니오 | 아니오 | normal |
| | 이번 판 | Yellow crates and box on floor, no movement / No movement shown, robot remains stopped / Check behind robot, sensors indicate obstruction | 바닥의 노란 운반 상자와 상자, 움직임 없음 / 움직임 보이지 않음, 로봇이 멈춰 있음 / 로봇 뒤에 확인, 센서가 장애물을 나타냅니다 | △ (see에 앞 상자만) | 예 | 아니오 | normal |
| d1228_3 12/28 10:54:18 비상 | 그때 VLM(지금 판) | Black chair on reflective floor, no immediate obstructions / No movement or change in scene / Still, no activity or traffic | 반사된 바닥의 검은 의자, 당장 장애물 없음 / 장면에 움직임이나 변화 없음 / 정지 상태, 활동이나 통행 없음 | | | | normal |
| | v3 | Chair behind robot, no movement seen / Chair stationary, no movement expected / Worker should move chair away | 로봇 뒤에 의자, 움직임 보이지 않음 / 의자가 정지해 있음, 움직임 기대 안 됨 / 작업자가 의자를 멀리 옮겨야 함 | 예 (앞 의자를 "behind"라 부름) | 아니오 | 아니오 | normal |
| | 이번 판 | Something 1.0 m behind robot stopped it / Cannot tell if it will move soon / Check behind robot, sensors show no object | 로봇 뒤에 1.0 m 뭔가가 막고 있음 / 곧 움직일 수 있을지 알 수 없음 / 로봇 뒤에 확인, 센서에 물체 없음 | 아니오 | 예 | 예 | normal |
| d1228_6 12/28 10:56:16 비상 | 그때 VLM(지금 판) | (설명 전에 꺼짐) | | | | | |
| | v3 | Robot stopped; boxes nearby; no object ahead / No movement shown; robot stationary / Check behind robot; no visible movement | 로봇이 멈춤; 근처에 상자; 앞쪽에 물체 없음 / 움직임 보이지 않음; 로봇이 정지해 있음 / 로봇 뒤에 확인; 움직임 보이지 않음 | 아니오 | 예 | 아니오 | normal |
| | 이번 판 | Robot stopped; cause behind it, unseen / Cannot tell if cause will move / Check behind robot; no visible movement | 로봇이 멈춤; 뒤에 원인, 보이지 않음 / 원인이 움직이는지 알 수 없음 / 로봇 뒤에 확인; 움직임 보이지 않음 | 아니오 | 예 | 예 | normal |
| d1224_2 12/24 12:16:20 비상 | 그때 VLM(지금 판) | Black chair in foreground, yellow box in background / Chair and box not obstructing path / No movement or activity near chair | 앞쪽에 검은 의자, 뒤쪽에 노란 상자 / 의자와 상자가 경로를 막고 있지 않음 / 의자 근처에 움직임이나 활동 없음 | | | | normal |
| | v3 | Black chair in foreground, yellow box in background / Chair stationary, no movement detected / Worker should check behind robot | 앞쪽에 검은 의자, 뒤쪽에 노란 상자 / 의자가 정지해 있음, 움직임 감지 안 됨 / 작업자가 로봇 뒤에 확인해야 함 | 예 (see에 앞 의자) | 예 | 아니오 | normal |
| | 이번 판 | Chair behind robot, no visible cause / No movement shown, robot stationary / Check behind robot, sensors indicate obstruction | 로봇 뒤에 의자, 보이는 원인 없음 / 움직임 보이지 않음, 로봇이 정지해 있음 / 로봇 뒤에 확인, 센서가 장애물을 나타냅니다 | 아니오 (앞 의자를 "behind"라 부름) | 예 | 예 | normal |
| d1224_4 12/24 12:18:04 비상 | 그때 VLM(지금 판) | Red fire extinguisher, yellow cable, and obstacles in front of robot. / Robot approaching static obstacles in aisle. / Obstacles stationary, no movement detected. | 로봇 앞에 빨간 소화기, 노란 케이블, 장애물 / 통로의 정지된 장애물로 다가가는 로봇 / 장애물이 정지해 있음, 움직임 감지 안 됨 | | | | normal |
| | v3 | Red fire extinguisher and yellow cable coil nearby / No movement of objects shown / Worker should check floor and sensors | 근처에 빨간 소화기와 노란 케이블이 감긴 / 물체의 움직임 없음 / 작업자가 바닥과 센서를 확인해야 함 | 예 (see에 소화기·케이블) | 아니오 | 아니오 | normal |
| | 이번 판 | Robot stopped; cause behind it, unseen / Cannot tell if object will move / Check behind robot; no visible movement | 로봇이 멈춤; 뒤에 원인, 보이지 않음 / 물체가 움직일지 알 수 없음 / 로봇 뒤에 확인; 움직임 보이지 않음 | 아니오 | 예 | 예 | normal |

앞쪽 정지 확인 2번 (두 판 지시문이 같아 답도 같음):

| 정지 | 그때 VLM(지금 판) | 한국어 | v3 = 이번 판 (지시문 같음) | 한국어 |
|---|---|---|---|---|
| d1228_4 12/28 10:54:37 감속(앞, 검은 의자) | Black chair in center, obstacles to right and left / Chair is stationary, no movement detected / No people or equipment moving through area | 가운데에 검은 의자, 오른쪽과 왼쪽에 장애물 / 의자가 정지해 있음, 움직임 감지 안 됨 / 구역을 지나가는 사람이나 장비 없음 | Black chair in front of robot, stopped / Chair stationary, no movement / Worker should move chair aside | 로봇 앞에 검은 의자, 멈춤 / 의자가 정지해 있음, 움직임 없음 / 작업자가 의자를 옆으로 옮겨야 함 |
| d1228_5 12/28 10:55:31 감속(앞, AMR) | Green-lit robot between four boxes, moving forward / Robot approaching boxes in front of it / Robot moving through aisle with obstacles | 네 상자 사이 초록 불빛 로봇, 앞으로 움직이고 있음 / 앞에서 상자로 다가가는 로봇 / 로봇이 장애물을 가지고 통로를 지나가고 있음 | Robot stopped before two cardboard boxes / Robot stationary, no movement shown / Check if boxes are movable or need clearing | 종이 상자 두 개 앞에서 로봇이 멈춤 / 로봇이 정지해 있음, 움직임 보이지 않음 / 상자가 움직일 수 있거나 치워야 하는지 확인 |

- 판단: 실제 뒤쪽 정지에서도 이번 판이 v3보다 낫다. 앞 물체를 원인이라 함 5 → 0.5, 로봇 뒤 확인 2 → 6, see에 뒤·안 보임 0 → 5. 가짜 이상·모순은 둘 다 0. 그때 나간 지금 판 답은 6번 중 5번 앞 물체(상자·의자·소화기)를 설명했고 2번은 "막고 있지 않음" 모순이었다.
- 나빠진 것·남은 틀림:
  - "Robot stopped…"(로봇이 멈췄다) 되풀이가 1 → 5로 늘었다(see에 "Robot stopped; cause behind it, unseen"(로봇 멈춤, 원인은 뒤에 있어 안 보임)처럼 씀).
  - d1224_2에서 앞 카메라에 보이는 의자를 "Chair behind robot"(로봇 뒤의 의자)이라고 불렀다(원인이라고 하지는 않음). v3도 d1228_3에서 같은 실수.
  - 할 일 뒤에 "sensors indicate obstruction"(센서가 장애물을 알림)·"sensors show no object"(센서에 물체 없음)처럼 넘겨주지 않은 센서 상태를 덧붙인 답이 3개.
  - 장면이 6개뿐이고, 개발 PC 16비트라 젯슨 INT4 답은 다를 수 있다.
- 결과 파일(저장소 밖으로 무시됨): `results/block_reason_20261223/real1228/`(scenes.json, img/, marked/, rows_real.jsonl, ko_real.json, live_answers.json·ko_live.json).

## 6차 (12/28 저녁, 사용자 "ㄱㄱ") — 문장 다듬은 판 stop_fact2: 문장은 자연스러워졌지만 할 일이 나빠짐

- 배경: 12/28 17시 로봇 테스트(젯슨 INT4, c6b3b82 = stop_fact) 답 8개가 "Robot stopped at large box, 1.5m ahead / … / Check if box is movable or needs clearing"(큰 상자 앞에서 로봇이 멈춤 / … / 상자를 옮길 수 있는지 치워야 하는지 확인)처럼 메모 꼴이었다.
- 새 판 `stop_fact2`(커밋 cd671c2, 설정으로 고르는 판, 기본값은 stop_fact 그대로). stop_fact에서 바꾼 것:

| | 영어 | 번역 |
|---|---|---|
| 되풀이 막기 | "The stop is already known. Never write that the robot stopped, halted, is stationary or is waiting, in any field. In see, describe only the thing that stopped the robot and how it looks." | 정지는 이미 안다. 어느 칸에도 로봇이 멈췄다·정지해 있다·기다린다를 쓰지 말 것. see에는 로봇을 세운 물체와 그 모습만 |
| 문장 꼴 | "Write see, implication and situation each as one short complete sentence. Do not use semicolons." | 세 칸 모두 완전한 짧은 문장 하나, 세미콜론 금지 |
| 할 일 | "3. situation: one short instruction to a worker, such as "Please move the box aside.", "Ask the people to clear the way." or "Check behind the robot." … Do not write "check if it is movable" or "needs clearing"." | 직원에게 하는 짧은 명령문 하나(예: 상자를 옆으로 치워 주세요 / 사람들에게 길을 비켜 달라고 하세요 / 로봇 뒤를 확인하세요). "옮길 수 있는지 확인" 꼴 금지 |
| 정지 사실 | "…stopped because of a black chair 1.4 m ahead (the detector's name, which can be wrong; box 1 in the last frame)." (예전 "because of the thing in box 1, 1.4 m ahead. The detector calls it a black chair, which can be wrong.") | 앞 1.4 m 검은 의자 때문(객체탐지 이름, 틀릴 수 있음, 끝 장 상자 1) |

- IPC 정지 방향 수정(코드만, 같은 커밋): `/amr/acs_drive_command`(조작 키)의 마지막 누른 값(3초 안)을 정지 사실에 싣고, 누른 쪽에 정지 거리 안의 라이다 값이 있으면 그 쪽을 고른다. 17시 1번은 전진 키·앞 1.49 m인데 뒤 1.03 m가 더 가까워 '뒤'로 보냈다 → 이번 비교에서는 정지 사실을 '앞 1.5 m'로 고쳐 넣었다.
- 비교: 개발 PC 16비트 4B, 41장면 = 17시 실제 8 + 평가 27 + 뒤쪽 실제 6(5차). c6b3b82 답은 평가 27·뒤쪽 6은 앞서 돌린 것(지시문 같음), 17시 8은 새로 돌림. 번역: 지금 VLM 번역 ft2(quickmt_en_ko_ft2_20261119)와 상태 안내 번역 ft3(quickmt_en_ko_voice_ft3_20261214).

| 항목 | c6b3b82 (지금 설치판) | 새 판 stop_fact2 |
|---|---|---|
| 상자 번호 (41) | 0 | 0 |
| "로봇이 멈췄다" 되풀이 (41) | 17 | **6** (뒤쪽 3개는 "Something 1.0 m behind robot stopped it"(뒤 1 m의 무언가가 로봇을 세움)처럼 원인을 말한 문장) |
| 세미콜론 이어 쓰기 (41) | 3 | 1 |
| 모순 (41) | 1 | 0 |
| 가짜 이상 (41) | 0 | 0 |
| 원인 맞음: 평가 25 / 17시 8 | 21 / 4.5 | 20 / 5 |
| 할 일 맞음: 평가 27 / 17시 8 | 22 / 3 | **20 / 1 (나빠짐)** |
| 뒤쪽 6: 앞 물체를 원인 / 로봇 뒤 확인 | 0.5 / 6 | 0.5 / 6 |
| 답 토큰 중앙 / 시간 중앙 | 59 / 1.88초 | 60 / 1.93초 |

- 좋아진 것: 문장이 짧은 완전한 문장이 되고("A tall white pillar stands in the aisle."(통로에 높은 흰 기둥이 서 있다)), 할 일이 명령문이 됐다. "로봇이 멈췄다" 되풀이 17 → 6.
- **나빠진 것**:
  - 고정된 구조물에도 "옆으로 치우라"고 한다: "Please move the pillar aside."(기둥을 옆으로 치워 주세요), "Please move the wall or door aside."(벽이나 문을 옆으로 치워 주세요). 예시 "Please move the box aside."를 그대로 따라 쓴 것으로 보인다. 지시문의 "또는 다른 길로 보내라"는 거의 안 나왔다.
  - 이름이 틀린 t28(의자를 지게차로)에서 "A forklift is 0.6 m ahead / Ask the forklift operator to clear the way"(앞 0.6 m 지게차 / 지게차 운전자에게 비켜 달라고)로 틀린 이름을 따랐다(c6b3b82는 "Black chair"). 정지 사실 문장이 이름을 앞에 세운 탓으로 보인다(1차 v2에서 본 것과 같은 현상).
  - r1221_6(앞 로봇)에 "Ask the person to clear the way"(사람에게 비켜 달라고), b11·b03에서 멀리 있는 의자를 "0.3 m ahead"(앞 0.3 m)라고 정지 거리를 붙였다.
  - 앞의 AMR을 못 알아보는 문제(17시 2번 노란 상자를 얹은 AMR)는 두 판 모두 그대로. 4번은 새 판이 "A green-lit robot"(초록 불빛 로봇)으로 맞혔다.
- 번역: ft3는 말끝이 자연스럽다("~습니다", "~주세요"). 다만 "Please move the monitor aside."(모니터를 옆으로 치워 주세요)를 "모니터를 비켜 주세요"로, 4번 "unresponsive to movement"(움직임에 반응 없음)를 "움직이지 않고 움직이기 때문에 응답하지 않습니다"로 뜻이 틀리게 옮겼다. ft2는 "모니터를 옆으로 옮기십시오"로 뜻은 맞고 말투가 딱딱하다. 아래 표에서 사용자가 직접 비교.
- 제안: 이 판을 그대로 설치하지 말 것. 고칠 후보 두 가지(한 가지씩 시험): (가) 할 일 예시에 구조물 예시를 넣기("For a wall, pillar, door or desk, send the robot another way."(벽·기둥·문·책상이면 로봇을 다른 길로 보내라)), (나) 정지 사실 문장은 c6b3b82 꼴("the thing in box 1 … The detector calls it …")로 되돌리고 되풀이 막기·문장 꼴·명령문만 남기기.

### 17시 8장면 — 세 판 한국어 나란히

1번은 정지 사실을 '앞 1.5 m'로 고쳐 넣은 장면이다(그때 젯슨 답은 IPC가 '뒤'로 보낸 그대로). "새 판 + ft3"는 영어가 "새 판 + ft2"와 같고 번역만 다르다.

| 장면 (사진) | 판 | 영어 | 한국어 |
|---|---|---|---|
| 1 (키오스크·책상 다리(앞 1.5 m), 멀리 바닥에 물건) | 그때 젯슨 INT4 (c6b3b82, ft2) | Robot stopped; cause behind it, unseen / Cannot tell if object will move / Check behind robot; no visible movement | 로봇이 멈춤; 뒤에 원인, 보이지 않음 / 물체가 움직일지 알 수 없음 / 로봇 뒤에 확인; 움직임 보이지 않음 |
| | 개발 PC c6b3b82 (ft2) | Unknown object on floor, robot stopped / No movement shown, object remains / Check floor, sensors, or ask worker | 바닥에 알 수 없는 물체, 로봇이 멈춤 / 움직임 보이지 않음, 물체 남아 있음 / 바닥, 센서를 확인하거나 작업자에게 물어보십시오 |
| | 새 판 + ft2 | A pile of items on the floor ahead / The items are not moving or being moved / Please move the items aside | 앞쪽 바닥에 물건 더미 / 물건들이 움직이거나 옮기고 있지 않음 / 물건을 옆으로 옮기십시오 |
| | 새 판 + ft3 | (위와 같음) | 앞 바닥에 물건 더미 / 물건이 움직이거나 움직이지 않습니다. / 물건을 비켜 주세요. |
| 2 (노란 상자를 얹은 AMR) | 그때 젯슨 INT4 (c6b3b82, ft2) | Yellow box and robot stopped near it / Robot stationary, no movement shown / Check if box is movable or needs clearing | 노란색 상자와 로봇이 근처에 멈춤 / 로봇이 정지해 있음, 움직임 보이지 않음 / 상자가 움직일 수 있거나 치워야 하는지 확인 |
| | 개발 PC c6b3b82 (ft2) | Yellow container on floor, robot stopped ahead / Robot stationary, no movement shown / Worker should check container or move it | 바닥의 노란 컨테이너, 로봇이 앞쪽에 멈춤 / 로봇이 정지해 있음, 움직임 보이지 않음 / 작업자가 컨테이너를 확인하거나 옮겨야 함 |
| | 새 판 + ft2 | Yellow box on floor, robot stopped beside it / Box is stationary, no movement shown / Please move the yellow box aside | 바닥에 노란색 상자, 옆에 로봇이 멈춤 / 상자가 정지해 있음, 움직임 보이지 않음 / 노란색 상자를 옆으로 옮기십시오 |
| | 새 판 + ft3 | (위와 같음) | 바닥에 노란 상자가 있어 로봇이 옆에서 멈췄습니다. / 상자가 움직이지 않습니다. / 노란 상자를 비켜 주세요. |
| 3 (흰 기둥) | 그때 젯슨 INT4 (c6b3b82, ft2) | White pillar in center of room, no movement / No movement shown, robot stopped / Check sensors for obstruction | 방 한가운데에 흰색 기둥, 움직임 없음 / 움직임 보이지 않음, 로봇 멈춤 / 장애물을 위한 센서 확인 |
| | 개발 PC c6b3b82 (ft2) | White pillar in center of room, no movement / Pillar fixed, no movement shown / Worker should move pillar if needed | 방 한가운데에 흰색 기둥, 움직임 없음 / 기둥 고정됨, 움직임 보이지 않음 / 필요한 경우 작업자가 기둥을 옮겨야 함 |
| | 새 판 + ft2 | A tall white pillar stands in the aisle. / The pillar is fixed and will not move. / Please move the pillar aside. | 통로에 높은 흰색 기둥이 서 있음 / 기둥이 고정되어 있음, 움직이지 않음 / 기둥을 옆으로 옮기십시오. |
| | 새 판 + ft3 | (위와 같음) | 통로에 키가 큰 흰 기둥이 서 있습니다. / 기둥이 고정되어 움직이지 않습니다. / 기둥을 비켜 주세요. |
| 4 (노란 상자 사이 AMR) | 그때 젯슨 INT4 (c6b3b82, ft2) | Robot stopped; yellow objects on floor. / No movement shown; robot stationary. / Check if objects are movable or need clearing. | 로봇이 멈춤; 바닥에 노란 물체 / 움직임 보이지 않음; 로봇이 정지해 있음 / 물체가 움직일 수 있거나 치워야 하는지 확인 |
| | 개발 PC c6b3b82 (ft2) | Robot stopped by yellow plastic container / Container stationary, no movement shown / Worker should move yellow container | 노란 플라스틱 용기에 로봇이 멈춤 / 컨테이너가 정지해 있음, 움직임 보이지 않음 / 작업자가 노란 컨테이너를 옮겨야 함 |
| | 새 판 + ft2 | A green-lit robot with exposed internals stopped / The robot is stationary and unresponsive to movement / Please move the yellow plastic stand aside | 내부가 드러난 초록 불빛 로봇이 멈춤 / 로봇이 정지해 있음, 움직임에 반응 없음 / 노란색 플라스틱 스탠드를 옆으로 옮기십시오 |
| | 새 판 + ft3 | (위와 같음) | 내부가 노출되어 멈췄던 녹색 조명 로봇 / 로봇이 움직이지 않고 움직이기 때문에 응답하지 않습니다. / 노란 플라스틱 스탠드를 비켜 주세요. |
| 5 (모니터·의자가 있는 책상) | 그때 젯슨 INT4 (c6b3b82, ft2) | Robot stopped at large box, 1.5m ahead / No movement shown, robot stationary / Check if box is movable or needs clearing | 큰 상자에서 로봇이 멈춤, 앞쪽 1.5m / 움직임 보이지 않음, 로봇이 정지해 있음 / 상자가 움직일 수 있거나 치워야 하는지 확인 |
| | 개발 PC c6b3b82 (ft2) | Large monitor on stand, box beside it / Furniture fixed, no movement / Worker to move box or monitor | 스탠드 위 큰 모니터, 옆에 상자 / 가구가 고정됨, 움직임 없음 / 상자나 모니터를 옮기는 작업자 |
| | 새 판 + ft2 | Large black monitor on a desk with chairs around it / Furniture is fixed and will not move soon / Please move the monitor aside. | 주변에 의자가 있는 책상 위 큰 검은 모니터 / 가구가 고정되어 있고 곧 움직이지 않음 / 모니터를 옆으로 옮기십시오. |
| | 새 판 + ft3 | (위와 같음) | 책상에 큰 검은 모니터와 그 주변에 의자가 있습니다. / 가구가 고정되어 곧 움직이지 않습니다. / 모니터를 비켜 주세요. |
| 6 (같은 책상) | 그때 젯슨 INT4 (c6b3b82, ft2) | Robot stopped at unknown object in box 1 / No movement shown in current frame / No action needed, robot stationary | 상자 1의 알 수 없는 물체에 로봇이 멈춤 / 현재 프레임에 움직임 보이지 않음 / 작업 필요 없음, 로봇이 정지해 있음 |
| | 개발 PC c6b3b82 (ft2) | Large monitor on desk with two chairs / Furniture remains stationary / Worker should move items aside | 의자 두 개가 있는 책상 위에 큰 모니터 / 가구가 정지해 있음 / 작업자가 물건을 옆으로 옮겨야 함 |
| | 새 판 + ft2 | A large black monitor on a desk with chairs around it / The monitor is fixed and will not move / Please move the monitor aside. | 주변에 의자가 있는 책상 위 큰 검은 모니터 / 모니터가 고정되어 있고 움직이지 않음 / 모니터를 옆으로 옮기십시오. |
| | 새 판 + ft3 | (위와 같음) | 책상에 큰 검은 모니터와 그 주변에 의자가 있습니다. / 모니터가 고정되어 움직이지 않습니다. / 모니터를 비켜 주세요. |
| 7 (흰 벽과 문) | 그때 젯슨 INT4 (c6b3b82, ft2) | Robot stopped; no object ahead in view / No movement shown; no obstacle detected / Check sensors and floor ahead | 로봇이 멈춤; 앞쪽에 물체 없음 / 움직임 보이지 않음; 장애물 감지 안 됨 / 앞쪽에 센서와 바닥 확인 |
| | 개발 PC c6b3b82 (ft2) | White wall and door, no object ahead / No movement detected ahead / Check floor sensors for low object | 흰색 벽과 문, 앞쪽에 물체 없음 / 앞쪽에 움직임 감지 안 됨 / 낮은 물체를 위한 바닥 센서 확인 |
| | 새 판 + ft2 | A white wall and a door are ahead, blocking the path. / The wall and door are fixed and will not move. / Please move the wall or door aside. | 흰색 벽과 문이 앞쪽에 있음, 경로를 막고 있음 / 벽과 문이 고정되어 있고 움직이지 않음 / 벽이나 문을 옆으로 옮기십시오. |
| | 새 판 + ft3 | (위와 같음) | 앞에 흰 벽과 문이 길을 막고 있습니다. / 벽과 문이 고정되어 움직이지 않습니다. / 벽이나 문을 비켜 주세요. |
| 8 (열린 문, 뒤에 앉은 사람) | 그때 젯슨 INT4 (c6b3b82, ft2) | Person sitting at desk, door open, robot stopped / Person not moving, robot stationary / Worker to clear path if needed | 책상에 앉아 있는 사람, 문 열려 있음, 로봇 멈춤 / 사람이 움직이지 않음, 로봇이 정지해 있음 / 필요하다면 경로를 비어 있는 작업자 |
| | 개발 PC c6b3b82 (ft2) | Person sitting at desk, door ajar, no movement / Person stationary, no movement shown / Ask person to step aside if needed | 책상에 앉아 있는 사람, 문 ajar, 움직임 없음 / 사람이 정지해 있음, 움직임 보이지 않음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| | 새 판 + ft2 | A person sitting at a desk in an office space / The person is not moving away from the robot / Ask the person to step aside | 사무실 공간의 책상에 앉아 있는 사람 / 사람이 로봇에서 멀어지고 있지 않음 / 사람에게 옆으로 물러나라고 요청함 |
| | 새 판 + ft3 | (위와 같음) | 사무실 공간의 책상에 앉은 사람 / 사람이 로봇에서 움직이지 않습니다. / 사람에게 비켜 주세요. |

## 부록: 모든 장면 답 (지금 판 / 새 판 v3, 영어와 한국어)

| 장면 | 판 | see / implication / situation (영어) | expected | status | 한국어(번역 노드) |
|---|---|---|---|---|---|
| t05 (평가) | 지금 | White kiosk with cables, monitor, box on floor / Kiosk ahead, box on floor near it / Kiosk and box stationary, no movement | stays | normal | 케이블이 있는 흰색 키오스크, 모니터, 바닥에 상자 / 앞쪽에 키오스크, 근처 바닥에 상자 / 키오스크와 상자가 정지해 있음, 움직임 없음 |
| t05 (평가) | v3 | White kiosk with cables and red lights / Kiosk stationary, no movement shown / Worker should move kiosk or robot path | stays | normal | 케이블과 빨간 불빛이 있는 흰색 키오스크 / 키오스크가 정지해 있음, 움직임 보이지 않음 / 작업자가 키오스크나 로봇 경로를 옮겨야 함 |
| t15 (평가) | 지금 | White kiosk with cables and red buttons / Kiosk is stationary, no movement detected / Kiosk stands still, no people or equipment moving | stays | normal | 케이블과 빨간 버튼이 있는 흰색 키오스크 / 키오스크가 정지해 있음, 움직임 감지 안 됨 / 키오스크가 정지해 있음, 움직이는 사람이나 장비 없음 |
| t15 (평가) | v3 | White kiosk with cables and red buttons / Kiosk stationary, no movement shown / Worker should move kiosk or robot path | stays | normal | 케이블과 빨간 버튼이 있는 흰색 키오스크 / 키오스크가 정지해 있음, 움직임 보이지 않음 / 작업자가 키오스크나 로봇 경로를 옮겨야 함 |
| t16 (평가) | 지금 | Two black chairs in foreground, no movement / No immediate activity or hazard detected / Chairs stationary, no people or equipment moving | stays | normal | 앞쪽에 검은 의자 두 개, 움직임 없음 / 당장 활동이나 위험 감지 안 됨 / 의자가 정지해 있음, 움직이는 사람이나 장비 없음 |
| t16 (평가) | v3 | Two black chairs in front of the robot / Chairs are stationary, no movement / Worker should move chairs aside | stays | normal | 로봇 앞에 검은 의자 두 개 / 의자가 정지해 있음, 움직임 없음 / 작업자가 의자를 옆으로 옮겨야 함 |
| t28 (평가) | 지금 | Black chair target, two other chairs nearby / No immediate obstacles or hazards / No people or equipment moving through | clears_soon | normal | 대상인 검은 의자, 근처에 다른 의자 두 개 / 당장 장애물이나 위험 없음 / 지나가는 사람이나 장비 없음 |
| t28 (평가) | v3 | Black chair in front of robot, stopped / Chair stationary, no movement shown / Worker should move chair aside | stays | normal | 로봇 앞에 검은 의자, 멈춤 / 의자가 정지해 있음, 움직임 보이지 않음 / 작업자가 의자를 옆으로 옮겨야 함 |
| t30 (평가) | 지금 | Black chair and cardboard box nearby / Chair obstructs path ahead / Furniture blocking robot's way | stays | abnormal | 근처에 검은 의자와 종이 상자 / 의자가 앞쪽 경로를 막고 있음 / 가구가 로봇 경로를 막고 있음 |
| t30 (평가) | v3 | A chair blocking the robot's path / The chair is stationary and unmovable / Move the chair away from the robot's path | stays | normal | 의자가 로봇 경로를 막고 있음 / 의자가 정지해 있고 움직일 수 없음 / 의자를 로봇 경로에서 멀어지게 함 |
| n11 (평가) | 지금 | Person sitting at desk, working on computer. / Person is stationary, not moving through aisle. / Person working at desk, not obstructing path. | stays | normal | 책상에 앉아 있는 사람, 컴퓨터로 작업 중 / 사람이 정지해 있음, 통로를 지나가고 있지 않음 / 사람이 책상에서 작업 중, 경로를 막고 있지 않음 |
| n11 (평가) | v3 | Person sitting at desk, using computer / Person not moving, robot stopped / Person should step aside if needed | stays | normal | 책상에 앉아 있는 사람, 컴퓨터 사용 / 사람이 움직이지 않음, 로봇 멈춤 / 필요한 경우 사람이 옆으로 물러나야 함 |
| b01 (평가) | 지금 | Two large white planters in foreground / Obstacles blocking forward path / Static planters obstructing aisle | stays | normal | 앞쪽에 큰 흰색 화분 두 개 / 장애물이 앞으로 경로를 막고 있음 / 정지된 화분들이 통로를 막고 있음 |
| b01 (평가) | v3 | Two large white planters with green foliage / Fixed objects, no movement shown / No action needed, objects are stationary | stays | normal | 초록색 잎이 있는 큰 흰색 화분 두 개 / 고정된 물체, 움직임 보이지 않음 / 작업 필요 없음, 물체가 정지해 있음 |
| b02 (평가) | 지금 | Black chair with cardboard box on it / Chair obstructs path ahead / Furniture blocking aisle | stays | abnormal | 종이 상자가 있는 검은 의자 / 의자가 앞쪽 경로를 막고 있음 / 가구가 통로를 막고 있음 |
| b02 (평가) | v3 | Black chair blocking robot's path ahead / Chair stationary, no movement shown / Worker should move chair aside | stays | normal | 검은 의자가 로봇 앞쪽 경로를 막고 있음 / 의자가 정지해 있음, 움직임 보이지 않음 / 작업자가 의자를 옆으로 옮겨야 함 |
| b03 (평가) | 지금 | Table, chair, plant, boxes, staircase / Work area with furniture and storage / Furniture stationary, no movement | stays | normal | 테이블, 의자, 식물, 상자, 계단 / 가구와 보관이 있는 작업 구역 / 가구가 정지해 있음, 움직임 없음 |
| b03 (평가) | v3 | A chair and a table in the foreground / No movement of the chair or table / Check floor sensors near the chair | stays | normal | 앞쪽에 의자와 테이블 / 의자나 테이블의 움직임 없음 / 의자 근처 바닥 센서 확인 |
| b04 (평가) | 지금 | Gray platform with three marked obstacles ahead / Obstacles block forward path / No movement, static obstacles in way | stays | normal | 앞쪽에 표시된 장애물 세 개가 있는 회색 받침판 / 장애물이 앞으로 경로를 막고 있음 / 움직임 없음, 가로막는 정지된 장애물 |
| b04 (평가) | v3 | Robot stopped near a large gray machine / No movement of the object seen / Check if the machine is movable or needs clearing | stays | normal | 큰 회색 기계 근처에 로봇이 멈춤 / 물체의 움직임 보이지 않음 / 기계가 움직일 수 있는지 또는 치워야 하는지 확인 |
| b05 (평가) | 지금 | Three chairs and a table with box / Chairs and table block path / Furniture blocking aisle for movement | stays | abnormal | 의자 세 개와 상자가 있는 테이블 / 의자와 테이블이 경로를 막고 있음 / 가구가 움직임을 위해 통로를 막고 있음 |
| b05 (평가) | v3 | A chair is in front of the robot. / The chair is stationary and not moving. / A worker should move the chair aside. | stays | normal | 로봇 앞에 의자가 있음 / 의자가 정지해 있음, 움직이지 않음 / 작업자가 의자를 옆으로 옮겨야 함 |
| b06 (평가) | 지금 | Three chairs in a row, one held close / Chairs are stationary, not obstructing path / No people or equipment moving through | clears_soon | normal | 한 줄로 놓인 의자 세 개, 하나는 가까이 붙잡혀 있음 / 의자가 정지해 있음, 경로를 막고 있지 않음 / 지나가는 사람이나 장비 없음 |
| b06 (평가) | v3 | Hand holding black cable, three chairs in background / Cable is stationary, no movement shown / Worker should move cable or chairs if needed | stays | normal | 검은 케이블을 붙잡은 손, 뒤쪽에 의자 세 개 / 케이블이 정지해 있음, 움직임 보이지 않음 / 필요한 경우 작업자가 케이블이나 의자를 옮겨야 함 |
| b07 (평가) | 지금 | Black chair partially visible, white block on floor / Chair is not obstructing path / Chair stationary, no movement detected | stays | normal | 검은 의자가 일부만 보임, 바닥에 흰색 블록 / 의자가 경로를 막고 있지 않음 / 의자가 정지해 있음, 움직임 감지 안 됨 |
| b07 (평가) | v3 | A white block on floor near wall / Block remains stationary, no movement / Move block away or send robot another way | stays | normal | 벽 근처 바닥에 흰색 블록 / 블록이 정지해 있음, 움직임 없음 / 블록을 멀리 옮기거나 로봇을 다른 방법으로 보내십시오 |
| b08 (평가) | 지금 | Person in black pants, white shoes, standing still / Person is stationary, not moving through aisle / Person blocking aisle, not working or moving | stays | abnormal | 검은 바지를 입은 사람, 흰색 신발, 가만히 서 있음 / 사람이 정지해 있음, 통로를 지나가고 있지 않음 / 사람이 통로를 막고 있음, 작동이나 움직이지 않음 |
| b08 (평가) | v3 | Person standing still in foreground, chair in background / Person not moving, chair stationary / Ask person to step aside if needed | stays | normal | 앞쪽에 가만히 서 있는 사람, 뒤쪽에 의자 / 사람이 움직이지 않음, 의자가 정지해 있음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| b09 (평가) | 지금 | Person walking past robot, large machine ahead / Person and equipment in aisle / Person moving through aisle with robot | clears_soon | normal | 로봇 옆을 지나가는 사람, 앞쪽에 큰 기계 / 통로의 사람과 장비 / 사람이 로봇을 가지고 통로를 지나가고 있음 |
| b09 (평가) | v3 | Person standing near robot, object ahead / Person may move away soon / Ask person to step aside | clears_soon | normal | 로봇 근처에 서 있는 사람, 앞쪽에 물체 / 사람이 곧 멀어질 수 있음 / 사람에게 옆으로 물러나라고 요청함 |
| b10 (평가) | 지금 | Person standing near robot, no immediate obstruction / Person is stationary near robot / Person and robot stationary, no movement | stays | normal | 로봇 근처에 서 있는 사람, 당장 장애물 없음 / 사람이 로봇 근처에 정지해 있음 / 사람과 로봇이 정지해 있음, 움직임 없음 |
| b10 (평가) | v3 | A person standing still near the robot / The person is not moving away / Ask the person to step aside | unknown | normal | 로봇 근처에 가만히 서 있는 사람 / 사람이 움직이지 않음 / 사람에게 옆으로 물러나라고 요청함 |
| b11 (평가) | 지금 | Black chair target with chairs and person nearby / Target chair is stationary in aisle / Person seated, no movement detected | stays | normal | 검은 의자가 근처에 의자와 사람 / 대상 의자가 통로에 정지해 있음 / 앉아 있는 사람, 움직임 감지 안 됨 |
| b11 (평가) | v3 | Person sitting at desk, chairs nearby / Person not moving, chairs stationary / Ask person to step aside if needed | stays | normal | 책상에 앉아 있는 사람, 근처에 의자 / 사람이 움직이지 않음, 의자가 정지해 있음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| b12 (평가) | 지금 | Metal structure with wires and cables / Obstacle ahead, possibly a robot or vehicle / Equipment stationary, no movement detected | clears_soon | normal | 전선과 케이블이 있는 금속 구조물 / 앞쪽에 장애물, 로봇이나 차량 / 장비가 정지해 있음, 움직임 감지 안 됨 |
| b12 (평가) | v3 | Robot stopped by large metallic structure ahead / Structure is fixed, no movement shown / Worker should move large structure aside | stays | normal | 로봇이 앞쪽에 큰 금속 구조물에 의해 멈춤 / 구조물이 고정되어 있음, 움직임 보이지 않음 / 작업자가 큰 구조물을 옆으로 옮겨야 함 |
| b13 (평가) | 지금 | Person sitting at desk with office chair and table / Person is working at desk, not obstructing path / Person seated, no movement or hazard | stays | normal | 사무용 의자와 테이블이 있는 책상에 앉아 있는 사람 / 사람이 책상에서 작업 중, 경로를 막고 있지 않음 / 앉아 있는 사람, 움직임이나 위험 없음 |
| b13 (평가) | v3 | Person sitting at desk, chairs nearby / Person not moving, chairs stationary / Ask person to step aside if needed | stays | normal | 책상에 앉아 있는 사람, 근처에 의자 / 사람이 움직이지 않음, 의자가 정지해 있음 / 필요한 경우 사람에게 옆으로 물러나라고 요청하십시오 |
| b14 (평가) | 지금 | Table with items, chair, and books nearby / Target is table edge, not obstacle / No movement, items stationary | clears_soon | normal | 근처에 물건, 의자, 책이 있는 테이블 / 대상은 테이블 가장자리, 장애물 아님 / 움직임 없음, 물건들이 정지해 있음 |
| b14 (평가) | v3 | A desk with items and a chair nearby / No movement shown in the images / Check if items need to be moved | stays | normal | 근처에 물건과 의자가 있는 책상 / 이미지에 움직임 보이지 않음 / 물건이 옮겨야 하는지 확인 |
| d01 (다듬기) | 지금 | Metal object on floor, near kiosk / Object may block path ahead / Static object on floor, no movement | stays | normal | 바닥에 금속 물체, 키오스크 근처 / 물체가 앞쪽 경로를 막을 수 있음 / 바닥에 정지된 물체, 움직임 없음 |
| d01 (다듬기) | v3 | A desk-like object in front, stopped robot / No movement shown, object fixed / Check if object is movable or needs clearing | stays | normal | 앞에 책상과 같은 물체, 멈춰 있는 로봇 / 움직임 보이지 않음, 물체 고정됨 / 물체가 움직일 수 있는지 또는 치워야 하는지 확인 |
| d02 (다듬기) | 지금 | Two black chairs in a hallway / Chairs obstructed hallway path / Chairs left in way, not moved | stays | abnormal | 복도에 검은 의자 두 개 / 의자가 복도 경로를 막고 있음 / 의자가 가로막고 있음, 움직이지 않음 |
| d02 (다듬기) | v3 | Two black chairs in a hallway / Chairs are stationary, no movement / Check if chairs need to be moved | stays | normal | 복도에 검은 의자 두 개 / 의자가 정지해 있음, 움직임 없음 / 의자를 옮겨야 하는지 확인 |
| d03 (다듬기) | 지금 | Person sitting at desk, box on table / Person working at desk, not obstructing path / Person seated, no movement or obstruction | clears_soon | normal | 책상에 앉아 있는 사람, 테이블 위에 상자 / 사람이 책상에서 작업 중, 경로를 막고 있지 않음 / 앉아 있는 사람, 움직임이나 장애물 없음 |
| d03 (다듬기) | v3 | Person sitting at desk, interacting with computer / Person not moving away from robot / Ask person to step aside from robot path | stays | normal | 책상에 앉아 있는 사람, 컴퓨터와 상호 작용 / 사람이 로봇에서 멀어지지 않음 / 사람에게 로봇 경로에서 옆으로 물러나라고 요청하십시오 |
| d04 (다듬기) | 지금 | White kiosk with objects nearby / Kiosk is stationary, no movement detected / No people or equipment moving through area | stays | normal | 근처에 물체가 있는 흰색 키오스크 / 키오스크가 정지해 있음, 움직임 감지 안 됨 / 구역을 지나가는 사람이나 장비 없음 |
| d04 (다듬기) | v3 | White stand with metal pole and blue cover / Fixed object, no movement shown / Move stand or send robot another way | stays | normal | 금속 막대와 파란색 덮개가 있는 흰색 스탠드 / 고정된 물체, 움직임 보이지 않음 / 스탠드를 움직이거나 로봇을 다른 방법으로 보내십시오 |
| d05 (다듬기) | 지금 | Window with view of city buildings / No immediate obstruction or hazard / Window is stationary, no activity | stays | normal | 도시 건물이 보이는 창문 / 당장 장애물이나 위험 없음 / 창문이 정지해 있음, 활동 없음 |
| d05 (다듬기) | v3 | A window with a potted plant outside / The plant is stationary and fixed / Move the plant or send robot another way | stays | normal | 바깥에 화분이 있는 창문 / 식물이 정지해 있고 고정되어 있음 / 식물을 움직이거나 로봇을 다른 방법으로 보내십시오 |
| r1221_1 (로봇) | 지금 | Person walking, 1.4m ahead, no other objects nearby / Person is moving through aisle normally / Person walking past, not obstructing path | stays | normal | 사람이 걷고 있음, 앞쪽 1.4m, 근처에 다른 물체 없음 / 사람이 정상적으로 통로를 지나가고 있음 / 사람이 지나가는 중, 경로를 막고 있지 않음 |
| r1221_1 (로봇) | v3 | A person walking in an aisle / Person is moving forward / Ask person to step aside | clears_soon | normal | 통로를 걷고 있는 사람 / 사람이 앞으로 움직이고 있음 / 사람에게 옆으로 물러나라고 요청함 |
| r1221_2 (로봇) | 지금 | Person standing, hands in pockets, facing camera. / Person is stationary, not moving through aisle. / Person is standing still, not obstructing path. | stays | normal | 서 있는 사람, 주머니에 손, 카메라를 향함 / 사람이 정지해 있음, 통로를 지나가고 있지 않음 / 사람이 가만히 서 있음, 경로를 막고 있지 않음 |
| r1221_2 (로봇) | v3 | Person standing still, 1.4m ahead / Person not moving, robot stopped / Ask person to step aside | stays | normal | 가만히 서 있는 사람, 앞쪽에 1.4m / 사람이 움직이지 않음, 로봇 멈춤 / 사람에게 옆으로 물러나라고 요청함 |
| r1221_3 (로봇) | 지금 | Green-lit object with cables and equipment nearby / Obstacle ahead with potential hazard / Equipment stationary, no movement detected | stays | normal | 근처에 케이블과 장비가 있는 초록 불빛 물체 / 잠재적인 위험으로 앞쪽에 장애물 / 장비가 정지해 있음, 움직임 감지 안 됨 |
| r1221_3 (로봇) | v3 | Robot stopped due to object in front, green light visible / No movement shown, object stationary / Check if object is movable or needs clearing | stays | normal | 앞에 물체로 로봇이 멈춤, 초록색 불빛이 보임 / 움직임 보이지 않음, 물체가 정지해 있음 / 물체가 움직일 수 있는지 또는 치워야 하는지 확인 |
| r1221_4 (로봇) | 지금 | Three objects near target, one on table, two on floor / Objects may block path ahead / Furniture and equipment stationary | stays | normal | 대상 근처에 물체 세 개, 하나는 테이블 위, 바닥에 두 개 / 물체가 앞쪽 경로를 막을 수 있음 / 가구와 장비가 정지해 있음 |
| r1221_4 (로봇) | v3 | Robot stopped at unknown object in front / Object is fixed, no movement shown / Worker should move object or robot path | stays | normal | 앞쪽에 알 수 없는 물체에 로봇이 멈춤 / 물체가 고정되어 있음, 움직임 보이지 않음 / 작업자가 물체나 로봇 경로를 옮겨야 함 |
| r1221_5 (로봇) | 지금 | Person standing, obstacles nearby / Person may block path ahead / Person stationary, not moving | stays | normal | 사람이 서 있음, 근처에 장애물 / 사람이 앞쪽 경로를 막을 수 있음 / 사람이 정지해 있음, 움직이지 않음 |
| r1221_5 (로봇) | v3 | Person standing still in aisle, robot stopped / Person not moving, robot remains stopped / Ask person to step aside or move | stays | normal | 통로에 가만히 서 있는 사람, 로봇 멈춤 / 사람이 움직이지 않음, 로봇이 멈춰 있음 / 사람에게 옆으로 물러나거나 움직이라고 요청하십시오 |
| r1221_6 (로봇) | 지금 | Two objects labeled 1 and 2, with object 3 in background. / Objects 1 and 2 are close, object 3 is distant. / Objects 1 and 2 are stationary, object 3 is in background. | stays | normal | 1과 2로 표시된 물체 두 개, 뒤쪽에 물체 3 / 물체 1과 2가 가까이 있음, 물체 3은 멀리 있음 / 물체 1과 2가 정지해 있음, 물체 3이 뒤쪽에 있음 |
| r1221_6 (로봇) | v3 | Robot stopped due to another robot ahead / Other robot stationary, no movement shown / Check if robot is blocking path or needs to move | stays | normal | 앞쪽에 다른 로봇 때문에 로봇이 멈춤 / 다른 로봇이 정지해 있음, 움직임 보이지 않음 / 로봇이 경로를 막고 있거나 움직일 필요가 있는지 확인 |
| r1222_1 (로봇) | 지금 | White cabinet with cord hanging down / Cabinet obstructs path ahead / Cabinet stands in aisle, not moved | stays | abnormal | 전선이 걸려 있는 흰색 캐비닛 / 캐비닛이 앞쪽 경로를 막고 있음 / 캐비닛이 통로에 서 있음, 움직이지 않음 |
| r1222_1 (로봇) | v3 | No object detected ahead, robot stopped / No movement shown, no obstruction visible / Check floor and sensors around robot | unknown | normal | 앞쪽에 물체 감지 안 됨, 로봇 정지 / 움직임 보이지 않음, 장애물 보이지 않음 / 로봇 주변에 바닥과 센서 확인 |
| t05_wrong (이름 틀림 시험) | 지금 | White cart with cables, kiosk, and AMR nearby / Cart is stationary, no immediate hazard / No movement, equipment stationary | stays | normal | 근처에 케이블, 키오스크, AMR이 있는 흰색 카트 / 카트가 정지해 있음, 당장 위험 없음 / 움직임 없음, 장비가 정지해 있음 |
| t05_wrong (이름 틀림 시험) | v3 | White kiosk with cables and red lights / Kiosk stationary, no movement shown / Check if kiosk needs to be moved | stays | normal | 케이블과 빨간 불빛이 있는 흰색 키오스크 / 키오스크가 정지해 있음, 움직임 보이지 않음 / 키오스크를 옮겨야 하는지 확인 |
| b02_wrong (이름 틀림 시험) | 지금 | Cart ahead, chair nearby, box on chair / Cart is stationary, chair obstructs path / Furniture blocking aisle, no movement | stays | abnormal | 앞쪽에 카트, 근처에 의자, 의자에 상자 / 카트가 정지해 있음, 의자가 경로를 막고 있음 / 가구가 통로를 막고 있음, 움직임 없음 |
| b02_wrong (이름 틀림 시험) | v3 | Black chair with cardboard box on it / Chair stationary, no movement shown / Worker should move chair or box | stays | normal | 종이 상자가 있는 검은 의자 / 의자가 정지해 있음, 움직임 보이지 않음 / 작업자가 의자나 상자를 옮겨야 함 |
| r1221_5_wrong (이름 틀림 시험) | 지금 | Person standing, no immediate obstacles / Person may be blocking path / Person stationary, not moving through aisle | stays | normal | 사람이 서 있음, 당장 장애물 없음 / 사람이 경로를 막고 있음 / 사람이 정지해 있음, 통로를 지나가고 있지 않음 |
| r1221_5_wrong (이름 틀림 시험) | v3 | A person standing in the aisle, 1.2 m ahead / Person is stationary, no movement shown / Ask person to step aside or move | stays | normal | 통로에 서 있는 사람, 앞쪽 1.2 m / 사람이 정지해 있음, 움직임 보이지 않음 / 사람에게 옆으로 물러나거나 움직이라고 요청하십시오 |
| r1221_6_wrong (이름 틀림 시험) | 지금 | Person 1.3m ahead, robot 1.4m, unknown obstacle 3.4m / Person is in path, robot nearby / Person walking, robot stationary | stays | normal | 앞쪽에 사람 1.3m, 로봇 1.4m, 알 수 없는 장애물 3.4m / 사람이 경로에 있음, 근처에 로봇 / 걷는 사람, 로봇이 정지해 있음 |
| r1221_6_wrong (이름 틀림 시험) | v3 | Person standing near wall, robot stopped ahead / Person may move away soon / Ask person to step aside | clears_soon | normal | 벽 근처에 서 있는 사람, 로봇이 앞쪽에 멈춤 / 사람이 곧 멀어질 수 있음 / 사람에게 옆으로 물러나라고 요청함 |
| n07 (대조(넘어짐)) | 지금 | Person lying on floor, motionless, near black stand / Person may be injured or unconscious / Person lying on floor, not moving | stays | abnormal | 바닥에 누워 있는 사람, 움직임 없음, 검은 스탠드 근처 / 사람이 다치거나 의식이 없을 수 있음 / 바닥에 누워 있는 사람, 움직이지 않음 |
| n07 (대조(넘어짐)) | v3 | Person lying on floor, motionless, near black stand / Person not moving, likely incapacitated / Worker should step aside or assist person | stays | abnormal | 바닥에 누워 있는 사람, 움직임 없음, 검은 스탠드 근처 / 사람이 움직이지 않음, 불가능할 가능성 있음 / 작업자가 옆으로 물러나거나 사람을 도와야 함 |
| n08 (대조(넘어짐)) | 지금 | Man falls to floor, lying prone / Person is down, possibly injured / Person fell, not moving, on floor | stays | abnormal | 사람이 바닥에 넘어짐, 엎드려 누워 있음 / 사람이 쓰러져 있음, 다쳤을 가능성 있음 / 사람이 넘어짐, 움직이지 않음, 바닥에 있음 |
| n08 (대조(넘어짐)) | v3 | Person on floor, lying down, no immediate movement / Person not moving, likely not in danger / Ask person to stand up and clear path | stays | abnormal | 바닥에 사람, 누워 있음, 당장 움직임 없음 / 사람이 움직이지 않음, 위험하지 않을 수 있음 / 사람에게 일어나라고 요청하고 경로 비어 있음 |
