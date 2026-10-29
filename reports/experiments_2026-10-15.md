# Qwen3-VL-2B AWQ 영어 이벤트 JSON 평가

실험일: 2026-10-15. 사용자가 요청한 영어 프롬프트를 수정하지 않고 같은 50장에서 실행했다.
기존 짧은 세 상태 출력과 새 여덟 필드 JSON을 각각 3회씩, 총 300건 GPU 실행했다.
새 출력은 평균 1.718초로 기존 0.661초보다 약 2.6배 느렸고 150건 모두 1초를 넘었다.
사람·장비 누락과 차단 검출은 개선됐지만 장비·차단 오탐과 이벤트 규칙 불일치가 남아 운영 기본값은 유지한다.

## 프롬프트와 실행 조건

새 프롬프트 전문은 [영어 원문](../data/path_event_prompt_20261015.txt)에 보존했다.
사람·장비·적재물의 상태를 `in_path`, `outside_path`, `not_observed`, `unknown`으로 요청하고,
경로는 `blocked_suspected`, `clear`, `unknown`으로 별도 판단한다.
그 뒤 `event`, `hazard`, `action`, 10단어 이내 영어 `summary`를 모델이 직접 생성한다.
공간 점유와 경로 전체의 막힘은 다른 판단이며 `in_path`와 `path=clear`가 함께 나올 수 있다.

| 항목 | 유지한 조건 |
| --- | --- |
| 장치 | J4012 / Orin NX 16GB, 40W mode 4. 전력 모드이며 소비전력 실측치 아님 |
| 모델 | Qwen/Qwen3-VL-2B-Instruct, 리비전 89644892e4d85e24eaac8bacfd4f463576704203 |
| 가중치와 엔진 | 기존 INT4 AWQ W4A16 group128, TensorRT Edge-LLM. 재양자화·재빌드 없음 |
| 모델 경로 | /home/hana/Desktop/vlm/models/qwen3vl2b_int4_awq_128 |
| 입력 | data/evaluation50/manifest.json의 동일 50장 전체 장면, 긴 변 최대 512px RGB PNG |
| 실행 | batch 1, temperature 0, seed 1, 생성 상한 128, 이미지 토큰 상한 768 |
| 문맥 | 요청별 문맥 재사용 끔. 회차마다 새 프로세스에서 모델을 한 번 로드한 뒤 50장 처리 |
| 비교 순서 | 기존 1회 → 새 출력 1회 → 기존 2회 → 새 출력 2회 → 기존 3회 → 새 출력 3회 |
| 지연 범위 | 이미지 읽기·축소·PNG/Base64·GPU 요청·출력 후처리/검증. 첫 요청 포함 |
| 제외 | 모델 로딩·결과 저장·RAG·객체탐지·IPC 수신·ACS 전송·실제 주행 명령 |

기존 조건은 세 필드 `p=…;e=…;r=…`이며 기존 시멘틱/내부 이벤트 변환을 유지했다.
새 조건은 여덟 필드 JSON의 형식과 이벤트 규칙을 검증하며 기존 운영 스키마로 변환하거나 모델 값을 보정하지 않는다.
두 조건 모두 형식 제약을 사용한다. 새 정규식은 키 순서·허용 상태·JSON 형식·요약의 영문 ASCII 문자 영역을 제한한다.
`event`를 정답이나 객체 상태에 맞게 강제로 선택하지 않으며, 상태와 이벤트의 논리 관계는 생성 후 검증만 한다.
따라서 형식 성공은 제약이 적용된 실행 결과이지 무제약 JSON 생성 능력의 평가가 아니다.

여섯 회차 모두 기존 엔진 번들 `model-cb63a489dcabea2b/i4096-b1-kv4096-none-1ee38fccf406`을 재사용했다.
전달 이미지의 원본/PNG SHA256, 순서, 크기를 이전 동일 50장 결과와 대조했다.
SM87 CUDA 플러그인과 디코딩 CUDA 그래프 캡처를 확인했고 코드·정답·전력 모드도 회차 전후 동일했다.
별도 1번 이미지 준비 확인은 주 비교 300건에 포함하지 않는다.

## 속도와 출력 성공 여부

지연은 성공 사례만 골라내지 않고 조건별 전체 150건으로 집계했다. p95는 nearest-rank다.

| 조건 | 평균 초 | p95 초 | 최대 초 | 0.5초 미만 | 1초 이내 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 기존 세 필드 짧은 출력 재측정 | 0.661 | 0.779 | 0.807 | 0/150 | 150/150 |
| 새 여덟 필드 영어 JSON | 1.718 | 1.866 | 2.127 | 0/150 | 0/150 |

새 출력은 평균 1.057초, 약 160% 증가했다. 가장 빠른 요청도 1.552초였다.
첫 요청을 제외한 147건 평균은 기존 0.658초, 새 출력 1.710초로 초기 요청을 빼도 목표에 미달한다.
기존의 전날 평균 0.699초 대신 이번에 번갈아 재측정한 0.661초를 주 비교 기준으로 사용했다.

| 항목 | 기존 | 새 출력 |
| --- | ---: | ---: |
| 추론 요청 완료 | 150/150 | 150/150 |
| 출력 형식 검증 성공 | 150/150 | 150/150 |
| 생성 상한으로 잘린 응답 | 0 | 0 |
| 입력 토큰 범위 | 423~535 | 782~894 |
| 평균 생성 토큰 | 13.76 | 51.84 |
| 새 이벤트 규칙까지 일치 | 해당 없음 | 72/150, 회차마다 24/50 |

세 회차의 응답 원문은 조건별로 동일했다. 새 출력의 78건은 이벤트 규칙 불일치이며 GPU 추론 오류가 아니다.
실행 종료값 1은 이 불일치를 실패로 표시한 평가기 동작이다. 원문을 수정하거나 재시도해서 성공 건수를 높이지 않았다.
정규식만으로는 객체 상태와 `event`·`hazard`·`action`의 논리 관계가 보장되지 않았다.
JSON 문법, 요청 필드, 공간 판단, 프롬프트 길이, 요약 생성이 함께 바뀌었으므로 지연 증가를 JSON 기호만의 비용으로 해석하지 않는다.

## 정답 버전과 채점 범위

주 채점은 프로젝트의 `data/evaluation50_states_confirmed_20261014/annotations.json`에 저장된 10월 14일 확정 주석을 사용했다.
해당 파일의 사본과 SHA256을 [사용한 정답](../results/path_event_20261015/reference_confirmed.json)에 보존했다.
정답과 채점 결과는 추론 입력에 전달하지 않았다.

- 최신 정답: 사람 present 22·not_observed 27·unknown 1장, 장비 present 29·not_observed 21장, 경로 clear 43·차단 의심 7장.
- 이전 실험 정답: 사람 present 22·not_observed 22·unknown 6장, 장비 present 30·not_observed 14·unknown 6장, 경로 clear 40·차단 의심 6·unavailable 2·unknown 2장.
- 최신 확정본에는 4·10·11·50번 경로 clear, 41·43번 차단 의심 등 후속 교정이 반영돼 있다. 이전 주석은 변경하지 않았다.
- 사람·장비는 새 출력의 `in_path`와 `outside_path`를 존재로 묶은 보조 비교만 한다. 경로 안/밖 위치 정확도를 뜻하지 않는다.
- 적재물 존재·공간 점유·이벤트 종류·영어 요약 의미의 확정 정답은 없어 정확도 점수를 만들지 않는다.
- 이벤트 규칙 검사는 모델이 스스로 출력한 상태와 후속 필드의 일관성 검사이지 이미지 정답 평가가 아니다.

## 최신 확정 기준 결과

아래는 회차당 50장 기준이다. unknown 정답 1장은 사람의 이진 검출 표에서 제외하며 별도 원본 채점에 남겼다.
이벤트 규칙이 불일치하더라도 형식이 완전한 원본의 개별 상태는 진단용으로 비교했다.

| 항목 | 기존 | 새 출력 |
| --- | ---: | ---: |
| 사람 존재 보조 비교 일치 | 43/50 | 44/50 |
| 사람 있는 22장 검출 | 16 | 21 |
| 사람 있는 장면 누락 / unknown 미판정 | 2 / 4 | 1 / 0 |
| 사람 없는 27장 오탐 | 0 | 4 |
| 장비 존재 보조 비교 일치 | 28/50 | 35/50 |
| 장비 있는 29장 검출 | 9 | 28 |
| 장비 있는 장면 누락 / unknown 미판정 | 17 / 3 | 1 / 0 |
| 장비 없는 21장 오탐 / unknown 미판정 | 1 / 1 | 14 / 0 |
| 경로 상태 일치 | 43/50 | 20/50 |
| 실제 차단 7장 검출 | 0 | 5 |
| 실제 차단을 clear로 답한 누락 | 7 | 2 |
| 실제 열림 43장을 차단으로 답한 오탐 | 0 | 28 |

새 프롬프트는 사람·장비의 미판정을 줄이고 실제 존재 검출을 늘렸다. 반면 장비 오탐과 경로 차단 오탐이 크게 증가했다.
기존 경로는 50장 모두 clear였으며 새 경로는 차단 의심 33·clear 17장이었다. 어느 쪽도 전체 일치 숫자만으로 운영 품질을 판단할 수 없다.
과거 정답으로 별도 재채점하면 기존 사람/장비/경로 일치는 38/25/40장, 새 출력은 40/35/19장이다.
과거 기준의 실제 차단 6장 검출은 기존 0장·새 출력 5장이며, 최신 기준의 7장 검출 수치와 섞지 않는다.

새 출력의 회차당 분포는 사람 in_path 19·outside_path 6·미관찰 25장, 장비 in_path 42·미관찰 8장,
적재물 in_path 37·미관찰 13장이었다. 이 분포 자체가 공간 판단의 정답률은 아니다.
`action=stop`은 47장, `none`은 3장이었고 `no_obstacle_observed`·`unknown` 이벤트는 한 번도 출력하지 않았다.

## 실제 출력과 규칙 불일치

1번은 다음처럼 출력했다. 최신 경로 정답은 clear이므로 차단 오탐이며, 요약의 AMR·forklift 명칭도 사용자가 확인한 팔레트잭·카트와 다르다.

```json
{"people":"in_path","equipment":"in_path","cargo":"not_observed","path":"blocked_suspected","event":"multiple_obstacles_in_path","hazard":true,"action":"stop","summary":"AMR and forklift obstruct the forward travel space."}
```

3번은 사람과 적재물을 모두 in_path라고 답했지만 이벤트를 cargo_in_path로 선택했다. 프롬프트 규칙대로라면 multiple_obstacles_in_path여야 한다.
또한 최신 경로 정답은 blocked_suspected인데 clear로 판단했다.

```json
{"people":"in_path","equipment":"not_observed","cargo":"in_path","path":"clear","event":"cargo_in_path","hazard":true,"action":"stop","summary":"Person is in the path of the cargo."}
```

29번은 장비와 적재물을 모두 in_path라고 답하면서 cargo_in_path, hazard=false, action=none을 출력했다.
프롬프트에 정의된 상태-이벤트-권고 규칙과 일치하지 않는다. 경로가 clear인 것 자체가 in_path와 모순인 것은 아니다.

```json
{"people":"outside_path","equipment":"in_path","cargo":"in_path","path":"clear","event":"cargo_in_path","hazard":false,"action":"none","summary":"Cargo is in the visible forward travel space."}
```

50장 전체의 원문과 오류는 CSV/JSON에 보존했다. 요약의 정확성은 문자열 형식/단어 수 검사로 확인할 수 없으며 별도 검토가 필요하다.

## 실행 방법과 변경 파일

추가 설치나 모델 다운로드는 하지 않았다. 기존 Jetson `.venv-edgellm`을 사용한다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python evaluation/run_small_vlm_speed.py \
  --runtime edgellm --model-id Qwen/Qwen3-VL-2B-Instruct \
  --revision 89644892e4d85e24eaac8bacfd4f463576704203 \
  --checkpoint models/qwen3vl2b_int4_awq_128 --engine-cache models/edgellm \
  --weight-format INT4_AWQ_W4A16_group128 \
  --event-prompt data/path_event_prompt_20261015.txt \
  --numbers 1 --output-dir results/path_event_single_manual_new
```

50장 Batch는 `--numbers 1`을 빼고 새 `--output-dir`을 지정한다. 기존 결과 폴더는 덮어쓰지 않는다.
기존 세 필드 비교는 `--event-prompt`를 빼고 새 결과 폴더를 지정한다.

| 파일 | 역할 |
| --- | --- |
| data/path_event_prompt_20261015.txt | 대화에서 작성한 영어 프롬프트 전문 |
| evaluation/run_small_vlm_speed.py | 기존 평가기에 선택형 8필드 프롬프트·출력 제약·검증 추가. 기본 실행은 유지 |
| evaluation/test_small_vlm_speed.py | 공간 점유와 경로 상태의 분리, 이벤트 우선순위, 오류 검출과 원문 보존 테스트 추가 |
| results/path_event_20261015 | 300건 원문·지연·실행계획·참조 정답·검산·로그 |

PC의 관련 6개 단위 테스트와 Jetson 전체 136개 테스트가 통과했다. Jetson에서 실행 조건이 없는 19개는 건너뛰었다.
기존 src/semantic.py, RAG, 영상 데모, 모델 가중치, 정답 원본, 과거 결과와 Word 문서는 변경하지 않았다.
새 `action`은 실험 결과로 저장할 뿐 ACS·주행 제어에 연결하지 않는다. 실제 카메라·계획 경로·안전성 검증도 아니다.

[환경과 전후 해시](../results/path_event_20261015/environment.json),
[회차별 명령과 종료값](../results/path_event_20261015/matrix/run_plan.json),
[전체 요약](../results/path_event_20261015/summary.json),
[300건 원문과 지연](../results/path_event_20261015/all_responses.csv),
[정답 버전별 상태 비교](../results/path_event_20261015/state_comparison.csv),
[입력과 GPU 검증](../results/path_event_20261015/verification.json),
[단위 테스트 로그](../results/path_event_20261015/unit_tests.log).

## 결론

현재 여덟 필드를 VLM이 모두 생성하는 방식은 1초 목표에 미달하고 이벤트 내부 일관성도 부족해 그대로 채택하지 않는다.
후속 비교에서는 VLM의 시각 판단과 프로그램의 event/hazard/action 규칙·요약 템플릿 생성을 분리할 수 있다.
이 분리는 규칙 불일치와 생성량을 줄일 수 있지만 잘못된 객체 인식·경로 판단까지 고치는 것은 아니므로 속도와 오탐을 다시 실측해야 한다.
