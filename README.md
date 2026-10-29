# J4012 VLM 개발환경

## 이동 공간 객체와 점유 정도 추가 비교 2026-10-20

기존 `path512_v2`의 사람·장비·경로 질문 3개는 그대로 두고, 같은 이미지에 이동 공간 객체 목록과 점유 정도 질문을 각각 추가했다. **실험용이며 현재 영상 프로그램의 기본 동작에는 적용하지 않았다.** RAG·summary·event·IPC는 이 비교에서 제외한다.

| 파일 | 역할 |
| --- | --- |
| `src/travel_area.py` | 제안한 영문 질문 2개, 복수 객체·점유 응답 파싱, 모순 후보 확인 |
| `evaluation/run_travel_area.py` | 기존 3질문과 추가 5질문의 독립 프로세스 비교·JSON/CSV 저장 |
| `evaluation/test_travel_area.py` | 파서·실패 격리·기존 설정 보존 테스트 |
| `data/travel_area_review_20261020.json` | 50장 추가 항목의 시각 검토 초안. 사용자 미승인, 채점에 사용하지 않음 |

기존 Jetson `.venv-edgellm`과 영상용 OpenCV를 재사용하며 새 패키지는 설치하지 않았다. 모델은 Qwen3-VL-2B INT4 AWQ, TensorRT Edge-LLM 기존 캐시 엔진, 40W, 전체 프레임 긴 변512px·AREA 축소다. 기존 3질문은 각각8토큰 상한과 경로 `clear` 보정+0.2를 유지했다. 추가 객체 목록은24토큰 상한, 점유는8토큰 상한이며 temperature=0·seed=1·reuse_context=false와 허용값 문법 제한을 사용한다. 같은 이미지의 시각 임베딩 재사용은 런타임 로그에서도 확인했다.

객체는 `person,equipment,cargo,fixed,other` 중 복수 선택하고 `none`·`unknown`은 단독 출력한다. JSON에서 빈 목록은 무관찰, null은 판단 불가로 구분한다. 점유는 `none/partial/extensive/unknown`이다. 기존 상태를 새 값으로 덮어쓰거나 모순을 자동으로 정상값으로 보정하지 않는다. `state_success`와 `additional_success`를 별도로 남기며 형식 성공은 정답을 의미하지 않는다.

```bash
cd /home/hana/Desktop/vlm
# 단일 이미지: 기존 50장 번호 중 9번. 결과 폴더는 새 이름 사용.
PYTHONPATH=.cache/video/python HF_HOME=models/huggingface_speed14 CUDA_CACHE_PATH=.cache/cuda_speed14 \
  .venv-edgellm/bin/python evaluation/run_travel_area.py \
  --condition extended --numbers 9 --output-dir results/travel_area_single_new

# 같은 50장 전체: 기존/추가 조건 각각 2회, 두 번째 반복은 순서 반전.
PYTHONPATH=.cache/video/python HF_HOME=models/huggingface_speed14 CUDA_CACHE_PATH=.cache/cuda_speed14 \
  .venv-edgellm/bin/python evaluation/run_travel_area.py \
  --output-dir results/travel_area_comparison_new

# 파서와 기존 영상 실행의 회귀 테스트
PYTHONPATH=.cache/video/python \
  .venv-edgellm/bin/python -m unittest evaluation.test_travel_area evaluation.test_video_live -q
```

### 실측 결과

50장×2조건×2회, 총200건 모두 형식상 정상 완료했다. 조건·회차마다 새 프로세스에서 모델을 준비했다. 기존 세 상태는 조건 간100/100건 일치했으며, 조건 내 두 반복의 추가 출력도 동일했다. 기존 승인 정답 대비 사람44/50, 장비39/50, 경로41/50으로 두 조건·두 반복 모두 같았다. 이는 개발용 50장 결과이며 독립 테스트셋 정확도가 아니다.

| 항목 | 기존 3질문 | 추가 5질문 |
| --- | ---: | ---: |
| 파일 읽기→결과 평균 | 0.541초 | 1.087초 |
| P95 | 0.651초 | 1.252초 |
| 최대 | 0.696초 | 1.263초 |
| 1초 이내 | 100/100건 | 16/100건 |

첫 요청과 파일 읽기·디코딩·전처리·질의·파싱을 포함하고 모델 준비·저장·RAG·IPC는 제외한다. 디코딩 이후 파이프라인 평균은0.524초→1.068초다. 추가 객체 질문 평균0.366초, 점유 질문 평균0.172초였다. 단일 영상의 프레임→출력 지연과 측정 범위가 다르며 RAG 포함 전체1초를 충족한 결과가 아니다. GPU 온도 로그는 최대81.125°C였고 전력 설정은 변경하지 않았다. 기존 엔진 로딩 시 장치 간 엔진 호환 경고가 두 조건 모두 출력됐으며, 이번 실험에서 엔진을 재빌드하지 않았다.

**새 두 필드는 현재 미채택이다.** 각 반복에서 객체 목록42/50장이 다섯 범주를 전부 선택했고, 점유는50/50장 모두 `partial`이었다. 기존 사람·장비 상태와 추가 객체 목록이 모순되는 후보는23/50장(사람22장·장비10장, 중복 있음)이다. 이 수치는 정확도나 오답 개수와 동일하지 않다. 9번은 기존 사람·장비가 모두 `not_observed`인데 추가 목록에는 둘 다 포함됐다.

본시험 뒤3·9·32·49번을 같은 질문·토큰 상한으로 문법 제한 유무만 비교한16회 질의에서도 각8쌍의 출력이 모두 같았다. 따라서 이4장에서는 문법 제한만 제거해도 편향이 해소되지 않았다. 프롬프트·공간 정의·모델의 관계 판단 능력 중 원인을 분리한 결과는 아니며, 사후 진단 속도는 본시험 통계에 합치지 않았다.

50장 초안은 전체 미리보기와 경계 사례15장 원본을 시각 검토해 작성했다. 43장은 영역의 폭·깊이 또는 경계 기준을 추가 확인해야 한다고 표시했다. 사용자가 확정한 기존 경로 정답은 변경하지 않았다. **추가 필드 정확도는 미산출**이며 초안은 승인 정답으로 사용하지 않는다.

결과는 `results/travel_area_20261020/`에 보존했다. `comparison.json`은 회차별 집계, `verification.json`은 조건·입력·응답 보존과 합산 통계, `all_responses.csv`는200건 결과, `review50.csv`는 모델 출력과 미승인 시각 검토 초안을 나란히 둔50장 검토표다. 각 조건 폴더의 `predictions.json`·`responses.jsonl`에는 질문·원문·시간·입력 해시를, `tegrastats.log`에는 자원 상태를 남겼다. Jetson에서 추가7개와 기존 영상8개, 총15개 회귀 테스트를 통과했다. PC의 문서용 Python에는 OpenCV가 없어 영상6개 테스트가 실행되지 않았으며, 해당 검증은 Jetson 환경에서 완료했다.

## 기존 상태 보존 후 summary 추가 테스트

`--append-summary`는 기존 `path512_v2`의 사람·장비·경로 질문과 출력 보정, AREA 512px 전처리를 그대로 실행한 뒤 같은 이미지와 상태값으로 영어 설명만 추가 생성한다. 기존 상태 추론 코드와 기본 실행은 변경하지 않는다. 모델은 한 번 로드하며 추가 설치가 필요 없다.

```bash
cd /home/hana/Desktop/vlm
bash scripts/run_video_fast.sh --append-summary
# 로그인한 Jetson 데스크톱에서 같은 구간 비교
.venv-edgellm/bin/python scripts/launch_video_desktop.py --fast-state --start-seconds 470 --duration 60
.venv-edgellm/bin/python scripts/launch_video_desktop.py --fast-state --append-summary --start-seconds 470 --duration 60
```

두 실행은 동시에 돌리지 않는다. `data/append_summary_prompt_20261020.txt`에 고정 상태를 삽입해 별도 한 문장·20단어 이내 설명을 요청한다. 설명 생성 상한64토큰·temperature=0·seed=1이며 별도 문법 강제는 없다. 상태는 이전과 동일하게 항목당8토큰 상한·상태값 문법 제한을 사용한다. `states`와 기존 `response`는 설명으로 덮어쓰지 않는다. `state_success`, `summary_success`, `summary_response`, `state_inference_ms`, `summary_inference_ms`, 전체 `frame_to_output_ms`를 구분해 저장한다. 전체 `success`가 false여도 `state_success=true`면 해당 프레임의 상태 판정은 보존한다. summary 형식 통과는 의미의 정확성이나 상태와 문장의 일치를 뜻하지 않는다.

실시간 실행은 속도가 다르면 분석하는 프레임도 달라진다. `evaluation/verify_video_summary.py --baseline <상태형 결과 폴더> --appended <설명 추가 결과 폴더> --output <새 검증 폴더>`는 설명 추가 실행의 정확히 같은 프레임을 상태형으로 다시 추론하고 이미지 해시·판정 일치를 JSON/CSV로 기록한다. 이는 정답률이 아니라 상태 보존 확인이다. RAG·IPC·주행 제어는 이 테스트에 포함하지 않는다.

2026-10-20 실측은 같은 영상470초부터60초·40W·같은 AWQ 엔진으로 각각 순차 실행했다. 기존 상태형120건의 상태 추론 평균0.444초·프레임→출력0.539초, 설명 추가형58건의 상태 추론0.444초·summary 추가0.532초·프레임→출력1.083초였다. 전체 지연95백분위는0.563초→1.436초, 1초 이내는119/120건→19/58건이다. 첫 요청·실패 건 포함, 로딩 제외다. 실행 중 과전류 스로틀링·표면 고온 알림이 있었으므로 최적 성능 수치는 아니다.

설명 추가형은 상태 판정58/58건 완료, summary 길이·형식55/58건 통과였고 나머지3건은20단어 초과였다. 동일 프레임을 상태형으로 재추론한58건 모두 세 상태가 일치했으며, 상태 질의3개와 summary가 같은 입력 이미지를 받았는지도 해시로 확인했다. 다만 원문 수동 검토에서12/58건은 상태와 summary가 명시적으로 모순됐다. 예를 들어472.6초의 상태는 사람·장비 present인데 문장은 둘 다 없다고 서술했다. 자동 `summary_success`는 의미 일치를 보장하지 않는다. 상태 보존은 확인했으나 설명 품질과 전체1초 목표는 미달이다.

실행 폴더는 `results/video_live/append_baseline_20261020`, `append_summary_20261020`, 동일 프레임 재검증과 모순 검토는 `append_comparison_20261020`에 보관했다. `comparison.json`, `paired.jsonl`, `paired.csv`, `summary_consistency_review.json`에서 수치를 확인할 수 있다. 캡처는 `jetson_screenshots/vlm_append_baseline_video_20261020.png`, `vlm_append_baseline_output_20261020.png`, `vlm_append_summary_video_20261020.png`, `vlm_append_summary_output_20261020.png`다. 설명 추가 캡처는 분석479.1초·재생480.6초로 시차1.5초가 있으며, 캡처 응답의 상태 추론444ms·summary524ms·전체1125ms다. 이 구현은 선택 옵션이며 기존 기본 실행은 유지한다.

## 세 상태 + 짧은 영어 summary 영상 테스트 (2026-10-20)

기존 영상 실행기에 `state_summary` 선택 모드를 추가했다. `data/state_summary_prompt_20261020.txt`의 승인 프롬프트를 사용해 모델이 사람·운반장비·보이는 바닥 통로 상태와 20단어 이내 영어 요약을 한 번에 생성한다. 프로그램이 문장을 대신 작성하지 않는다. 기존 속도형 기본값은 변경하지 않는다.

```bash
cd /home/hana/Desktop/vlm
bash scripts/run_video_vlm.sh --state-mode state_summary --transport shared_memory --preprocess pil_lanczos
# 로그인한 Jetson 데스크톱에 SSH에서 실행
.venv-edgellm/bin/python scripts/launch_video_desktop.py --state-summary --start-seconds 470 --duration 60
```

기존 Edge-LLM 환경과 Qwen3-VL-2B INT4 AWQ 엔진을 그대로 사용하므로 추가 설치가 필요 없다. 모델은 한 번 로드한다. 전체 프레임을 긴 변512px로 축소하고 생성 상한128토큰·temperature=0을 사용한다. JSON 출력 문법만 제한하며 판단 내용은 강제하지 않는다. `responses.jsonl`에 모델 원문 `response`, 파싱된 `summary_result`, `states`, 성공 여부, 추론 및 프레임→출력 실측 지연을 저장한다. 키·상태값·20단어 제한을 검사하며 미완료·형식 오류는 원문을 보존하고 실패로 기록한다. `success`는 처리·형식 성공이지 정답 판정이 아니다. `semantic_review_required=true`이며 문장의 위치·근거·상태 일치 여부는 별도 검토해야 한다.

`session.json`에 실제 프롬프트·해시·실행 설정을 보존한다. 화면에는 재생 시각과 마지막 분석 시각을 함께 표시하므로 현재 프레임과 출력에 시차가 있을 수 있다. RAG나 IPC 입력·전송, 주행 명령은 이 테스트에 포함하지 않는다. 자동 테스트는 `python -m unittest evaluation.test_video_live`로 실행한다.

실측: `results/video_live/state_summary_20261020`에서 같은 S_I_051 영상470초부터60초간 실행했다. 총36건 중 형식·길이 통과22건, 20단어 초과12건, 128토큰 도달 미완료2건이다. 실패 포함 전체36건의 추론 평균1.384초, 프레임→출력 평균1.725초(최소1.220초·최대3.714초), 1초 이내0건이다. 모델 로딩은 제외했다. 형식 통과 중에도 1문장 지시 미준수·위치/근거 누락이 있어 정확도 통과로 해석하면 안 된다. 기존 모드 포함 자동 테스트12개를 통과했다.

동일 프롬프트의 추가 캡처 실행은 `results/video_live/state_summary_capture_20261020`에 별도로 저장했다(500초부터35초,23건, 형식·길이 통과15건, 추론 평균1.253초·프레임→출력1.616초). 캡처는 재생510.7초에 분석508.9초의 출력을 보여주며1.8초 시차가 있다. `analyzed_frame_5089.jpg`의 전처리 해시를 실제 입력 기록과 대조했다. 실제 입력에는 선반이 크게 보이는데 모델은 열린 통로라고 설명해 근거가 부적절하다. 뒤늦게 재생 화면에 등장한 사람을 해당508.9초 응답의 누락으로 단정하지 않는다.

화면 파일: `jetson_screenshots/vlm_state_summary_video_20261020.png`, `vlm_state_summary_output_20261020.png`. 원본 데스크톱은 각 결과 폴더의 `desktop.png`에 보존한다. 실행 중 과전류 스로틀링 및 표면 고온 알림이 있었으며 전력 모드는40W 그대로였다. 최적 성능이나 기존 모드 대비 정확도 향상을 입증한 실험이 아니다. 상태·문장 일치와 정확도에 대한 정량 평가는 미실시다.

## 기존 영어 이벤트 JSON 프롬프트의 영상 테스트 (2026-10-20)

10월15일 50장 평가에서 사용한 `data/path_event_prompt_20261015.txt` 원문과 `evaluation/run_small_vlm_speed.py`의 출력 문법·검증기를 그대로 사용한다. 새 문장 설명 프롬프트와 별개다.

```bash
cd /home/hana/Desktop/vlm
bash scripts/run_video_vlm.sh --state-mode event_json --preprocess pil_lanczos --transport shared_memory
# 로그인한 Jetson 화면에 영상·터미널을 함께 표시
.venv-edgellm/bin/python scripts/launch_video_desktop.py --event-json --start-seconds 470 --duration 60
```

Qwen3-VL-2B INT4 AWQ, TensorRT Edge-LLM, 긴 변512px LANCZOS, temperature0·seed1·생성 상한128·시각 토큰 상한768과 기존 JSON 문법을 유지한다. 사람·장비·적재물·경로·event·hazard·action·영어 summary를 한 번에 생성한다. 원문은 `response`, 형식 검증을 통과한 JSON은 `event_result`, 규칙 일치 여부는 `consistency_success`에 기록한다. 규칙 불일치는 실패로 집계하면서 원문을 화면에도 표시한다. 화면의 RULES OK는 출력 항목 간 규칙 일치이며 이미지 판단의 정답을 의미하지 않는다. action은 시험용 출력일 뿐 실제 IPC·ACS에 제어 명령을 전송하지 않는다. 현재 재생 시각과 분석 시각의 차이는 화면에 표시한다.

실제 영상 결과·원본 캡처는 `results/video_live/event_json_20261020`에 보관한다. 기존 정지 이미지50장의 결과와 영상 지연을 동일 실험처럼 비교하지 않는다. 기존 상태 출력·문장 출력 모드의 기본값은 유지한다.

## 영상의 문장 설명 테스트 (2026-10-20)

기존 Qwen3-VL-2B INT4 AWQ 모델을 한 번 로드하고, 최신 영상 프레임을 영어 1~2문장으로 설명하는 선택 모드다. 새 모델을 설치하거나 기존 상태 출력 기본값을 변경하지 않는다.

```bash
cd /home/hana/Desktop/vlm
bash scripts/run_video_vlm.sh --state-mode sentence --preprocess opencv_area --transport shared_memory
# SSH에서 로그인한 Jetson 화면에 실행할 때
.venv-edgellm/bin/python scripts/launch_video_desktop.py --sentence --start-seconds 470 --duration 60
```

모델 입력은 긴 변512px의 전체 프레임이고 문장 모드에서는 프레임당 한 번 질의한다. 영어 설명을 최대40단어로 요청하며 생성 상한은128토큰이다. 문법 강제는 사용하지 않는다. 사람·운반장비와 보이는 열린 바닥 공간을 설명하되 이동·거리·안전성은 추측하지 않도록 요청한다. 지시 준수나 내용 정확도는 보장하지 않는다.

영상 위쪽과 터미널에 실제 응답·분석 시각·지연을 표시한다. `results/video_live/실행시각/responses.jsonl`에 `response`와 `description` 원문, 성공 여부, 입력 프레임과 실측 지연을 저장하고, `session.json`에 프롬프트와 설정을 남긴다. 문장 응답에서 임의의 상태·AI Event·제어 명령을 만들지 않는다. 빈 응답과 토큰 상한에 걸린 미완료 응답은 실패로 기록한다. RAG·IPC 연동은 포함하지 않는다. Q/Esc로 종료한다.

2026-10-20 실제 Jetson에서 S_I_051 영상470초부터60초간 실행했다. 총35건 중29건 생성 완료,6건은 반복 생성 중128토큰 한도에 도달해 실패했다. 완료29건의 추론 평균1.375초(최소0.817초·최대1.921초), 실패 포함35건의 전처리+추론+후처리 평균1.728초·프레임→출력 평균1.784초다. 첫 요청 포함, 모델 로딩은 제외했다. 출력에 장비 오인식과 문장 수·길이 지시 미준수가 있으며, 생성 완료는 정확도 통과를 의미하지 않는다. 실행 중 과전류 스로틀링 알림이 있었으므로 최대 성능 비교로 사용하지 않는다.

원본 로그는 `results/video_live/sentence_20261020`, 화면은 `jetson_screenshots/vlm_sentence_video_20261020.png`와 `vlm_sentence_output_20261020.png`다. 캡처는 분석시각483.0초의 마지막 응답을 표시하며 재생 화면은485.7초여서 시차2.7초가 있다. 추론시간1.428초와 화면상의시차는 다른 지표다. 기본 상태 실행은 그대로 `bash scripts/run_video_fast.sh`를 사용한다. 기존 상태 모드2개와 새 문장 모드1개의 프레임 전달·원문 저장·정상 종료 회귀 테스트를 통과했다.

2026-10-20 **Gemini 335L → WSL Ubuntu 24.04 IPC → Jetson `path512_v2` → IPC GUI**를 구현했다. 현재 기본 실행은 `ros2 launch vlm_bridge ipc.launch.py` / `ros2 launch vlm_bridge jetson.launch.py`다. IPC의 카메라·송수신·GUI 통합 구조와 Jetson의 기존 VLM 가상환경을 유지하며, 화면은 영상 옆의 단순 텍스트로 정리했다. [ROS launch 실행·Ubuntu IPC 이식 안내](reports/ros2_launch_2026-10-20.md), [최초 통신 검증](reports/ipc_vlm_2026-10-20.md), [IPC 이식 패키지](dist/ipc_vlm_ubuntu24.04.tar.gz).

2026-10-21 추가: Jetson launch에서 `output_mode:=sentence`(영어 문장 설명) / `output_mode:=append_summary`(세 상태 + summary)를 고를 수 있다. 기본값은 기존 세 상태다. amr_detection과 카메라를 함께 쓸 때는 `ros2 launch vlm_bridge camera.launch.py`로 카메라 드라이버 하나만 열고, amr_detection은 `start_camera` 없이, IPC는 `ipc.launch.py camera_source:=ros`로 실행한다. 모두 domain 61이다. 실측과 확인된 문제는 [ROS launch 문서](reports/ros2_launch_2026-10-20.md)의 "Jetson 출력 모드", "amr_detection과 카메라 함께 쓰기"에 정리했다. 이 PC의 실행 환경은 WSL `Ubuntu-24.04`(사용자 rnd-001)이며 `Ubuntu-22.04`에는 ROS가 없다.

2026-10-16 경로 후속 개선: **현재 기본값은 `path512_v2`**이다. 전 항목512px·사람/장비 질문 유지. 경로 질문과 작은 고정 출력 보정만 변경했다. [경로 최종 실측](reports/pathonly_2026-10-16.md), [110장 이미지·판정](results/pathonly_20261016/report.html). 아래는 이전 비교·정답 수정 기록이다.


2026-10-16 정답 추가 수정: 50장의29·33·34번 장비 없음,31번 경로 차단을 반영했다. 저장 응답 재채점 결과 현재512px 설정의50장 정확도는 사람88%·장비84%·경로78%다. 모델 재추론·프롬프트 변경에 따른 개선이 아니며60장과시간은 그대로다. [최신 이미지·판정](results/prompt512_20261016/user_review50_20261016/report.html).


2026-10-16 후속 비교: **당시 기본값은 `prompt512_equipment_v1`, 전 항목512px·출력 보정 없음**이다. 장비 질문만 두 문장 보강했고 경로는 기존 질문을 유지한다. 장비 오탐은 확정50장에서9→8건, 확정60장에서13→11건이며 누락은3건·0건으로 같다. 짧은 경로 질문은 차단 누락/오차단이 늘어 미채택했다. [512px 비교 결과](reports/prompt512_2026-10-16.md), [110장 이미지·판정](results/prompt512_20261016/report.html).


문서 정리일: 2026-10-14. 마지막 전체 환경 확인: 2026-10-13. 전체 사진 RAG 추가 실험: 2026-10-14.

현재 검증한 실행 경로는 **JetPack 7.2의 TensorRT Edge-LLM + Qwen3-VL-2B-Instruct**다.
기준 실행은 FP16 + 공백 없는 JSON이며, AWQ + 짧은 필드 구분 출력은 후속 최적화 후보다.
사용자 요청으로 경로 unknown 고정을 해제하고 **영상상 이동 공간의 막힘**을 판단하도록 수정했다. 모델·환경·정밀도·출력 기본값은 유지했다.
경로 활성 후 FP16 JSON은 평균 1.537초이며 조건부 3번을 차단 의심으로 판단했다. AWQ 필드+단어는 평균 1.027초지만 경로를 모두 clear로 판단했다.
코드 출력은 사람 미판정 문제가 남아 미채택이다. 기준 실행의 RAG는 꺼져 있으며 **전체 1초 조건은 아직 미달**이다.
별도 RAG 연결·Jetson 실험은 완료했다. 객체 crop 종류 진단은 7/10→9/10으로 개선됐지만 기존 4개 상태의 전체 일치는 나빠졌으며, 참고 이미지 입력을 기본 설정으로 채택하지 않았다.
단일 코드·상태 단어 속도 진단에 이어, 최신 비교는 상태 단어 출력을 유지하고 경로 판정 문구만 수정했다. FP16 평균 0.626초·AWQ 0.639초이며 경로 일치는 8/50·17/50이다. FP16 오탐 감소는 unknown 증가를 동반했고 AWQ는 전체 일치가 나빠져 미채택이다. 경로 진단에는 사람·장비·AI Event·RAG가 빠져 최종 1초 기능의 완료가 아니다.

## 요구사항과 구현 상태

### AIHub 영상 실시간 데모

2026-10-16 사용자 지시에 따라 이후 성능 개선 평가에는 **사용자 확정 사진50장과 전체 검토 완료 영상 캡처60장만** 사용한다. 도우미 임시 정답 생성·추가 영상의 임시 채점은 중단했다. 활성 목록과 정답 해시는 [확정110장 평가 계획](data/state_confirmed_20261016/plan.json)에 고정했고, 앞서 만든 미확정 영상 정답은 평가 대상에서 제외했다. 이110장으로 고른 설정의 결과는 개발용 비교이며 새 영상·새 현장의 독립 정확도로 주장하지 않는다.

이전 해상도 비교에서 사용한 설정은 **`state_detail_v1`**이었다(아래는 당시 측정 기록). 사람·경로512px와 장비640px 전체 화면을 사용하며 기존 영어 질문을 유지했다. 장비 no +0.25·경로 clear +0.3 출력 보정을 적용하고 프레임당3회 질의한다. 확정50장의 사람88%·장비84%·경로82%, 확정60장의96.7%·85%·80%를 확인했다. 전처리+세 항목 추론 평균은0.661초·0.560초다. 다만60장의 차단 검출은19/20→17/20으로 낮아졌고, 모든 요청이700ms 안에 끝난다는 뜻은 아니다. 60장 파일 읽기·디코딩까지 포함한 평균은0.749초다. [확정110장 상세 비교](reports/state_confirmed_2026-10-16.md)와 [장면별 검토 화면](results/state_confirmed_20261016/report.html)에 원문·오탐·누락을 공개했다. 기본 실행은 `bash scripts/run_video_fast.sh`, 이전 이진형 재현은 `--path-mode path_binary_v1 --image-edge 512`를 붙인다.

2026-10-16 사용자가 새60장 전체를 검토 완료해 기준을 확정했다. 수정 기준의 정확도는 사람96.7%·장비78.3%, 경로는 기존 속도형78.3%·이진형73.3%다. 이진형의 정상 통로 오차단15/40장과 장비 없음 오판13/30장이 남아 있다. 모델 재실행·수정 없이 저장 응답을 재채점한 결과이며, [사용자 확정60장 결과](reports/path_binary_user_review_2026-10-16.md)를 최신 기준으로 사용한다. 아래 새60장83.3%·90.0%·70.0%는 2026-10-15 초기 임시 판독 이력이다.

2026-10-15 당시 속도 중심 실행의 기본값은 **`bash scripts/run_video_fast.sh`**의 `path_binary_v1`이었다.
사람·장비는 기존 속도형 질문을 유지하고, 경로는 정상/차단 두 상태만 출력한다. 모델·INT4 AWQ·512px 전체 장면 입력을 유지하며 프레임당 질의는 3회다.
기존 확정 사진 50장 정확도는 사람 88%·운반장비 76%·경로 76%, 별도 S_I_050 영상에서 고정 간격으로 뽑은 새60장은 83.3%·90.0%·70.0%였다. 새60장 정답은 추론 전에 작성한 도우미 임시 판독이며 사용자 승인은 아직 없다.
실제 영상 두 구간의 전처리+전체 추론 평균은 487ms(P95 505ms, 최대775ms), 새60장 파일 읽기·디코딩 포함 평균은647ms다. 매 요청 700ms 이내를 보장하는 수치는 아니다.
새60장 차단 검출은 기존 속도형 7/20에서 이진형18/20으로 늘었으나 정상 오차단도4/40에서16/40으로 늘었다. 세 항목70%·평균700ms 최소 기준은 충족하지만 정상 오차단 문제는 남아 있다.
새60장의 사람 있음 검출은14/22(63.6%)이며, 전체 사람 정확도83.3%와는 다른 지표다. 작은 사람·어두운 장면의 누락도 남아 있다.
`--path-mode simple`을 붙이면 기존 속도형으로 비교할 수 있다. 새 영상은 `--video data/videos/S_I_050_Video.mp4`로 실행한다.
전체 결과와 원문은 [이진 경로 구현·검증](reports/path_binary_2026-10-15.md)을 참고한다.
이전 경로 앙상블은 [과거 경로 개선 실험](reports/path_improvement_2026-10-15.md), 최초 속도형은 [초기 속도 실행](reports/fast_state_2026-10-15.md)에 보존했다.

Jetson 데스크톱 터미널에서 `bash scripts/run_video_vlm.sh`를 실행하면 복사한 AIHub S_I_051 원본 영상을 재생하며,
기존 Qwen3-VL-2B INT4 AWQ로 최신 프레임의 사람·운반장비·경로 3개 상태와 추론시간을 출력한다.
모델은 한 번 로드하고 재생과 추론은 별도 프로세스로 실행한다. 결과에는 분석한 영상 시각과 프레임→출력 지연을 남긴다.
상세 실행법·로그·검증 범위는 [영상 데모 문서](reports/video_live_2026-10-14.md)를 참고한다. IPC 수신 데모는 아니다.
실제 Jetson 원본 영상에서 headless 8건과 데스크톱 첫 71건의 추론·상태 파싱 성공을 확인했다.
데스크톱 표본의 추론 평균은 488ms, 프레임→출력 평균은 933ms이며 일부 요청은 1초를 넘었다.


2026-10-16 ROS 통신 기반 최종: **Jetson 호스트의 `/opt/ros/jazzy`에 ROS 2 Jazzy를 직접 설치**하고, 앞선 ROS Docker 이미지·실행기는 제거했다. PC의 WSL Ubuntu 24.04와 각 방향 문자열30건·PNG10건 토픽 통신이 모두 성공했다. 기존 VLM 의존성과 CUDA·TensorRT를 유지했고 영상 추론10건도 성공했다. 설치에 필요한 시스템 라이브러리5개는 동일 계열 Ubuntu 패치로 업데이트했다. [설치·통신 결과와 실행법](reports/ros2_ethernet_2026-10-16.md). ROS 수신 이미지의 VLM 연결은 다음 단계다.

목표는 IPC에서 전달받은 카메라 영상을 Jetson에서 상시 분석하고, 구조화된 시멘틱 데이터와
그 안의 AI Event를 주기적으로 출력하는 것이다. RAG는 이미지·설명·JSON을 스토리지에
저장하고 모든 VLM 호출에서 검색해 새로운 물류 환경·학습되지 않은 객체에 대응하는 용도다.
**RAG 검색 + VLM 판단 + 구조화·이벤트 변환까지 1초 이내**가 목표다.

| 항목 | 상태 |
| --- | --- |
| 단일 이미지·선정 이미지 Batch 추론 | 구현·GPU 실행 확인 |
| 모델을 한 번 로드한 뒤 반복 입력 | 구현. 동일 이미지 재입력은 인코더 캐시 영향 주의 |
| 사람·운반장비·시야·이동경로 상태, 내부 AI Event 변환 | 구현. 개발용 스키마이며 외부 ACS 규격 아님 |
| 원본 응답·성공/실패·지연 JSON/CSV, 개발용 정답 비교 | 구현 |
| FP16/AWQ, JSON/values/keyed/keyed_codes 출력 비교 | 실측 완료. 단일 경로 코드/상태 단어 비교도 완료. 기본값 자동 변경 없음 |
| 영상상 이동경로 막힘 평가 | 경로 고정 해제·개발용 시험 완료. 실제 카메라/계획 경로 검증 아님 |
| IPC 영상 수신·상시 최신 프레임 처리·ACS 연동 | WSL–Jetson 유선 ROS 이미지·응답 토픽 시험 완료. 2026-10-21 amr_detection과 카메라 공유 WSL 시험 완료. 실제 IPC·ACS 연동은 미구현 |
| 이미지·텍스트 스토리지 RAG 및 매 호출 검색 | 참고 25장 DB·Jetson TensorRT 검색·이미지/설명 VLM 연결 구현. 별도 비교 실행 완료, 기본 RAG는 미채택 |
| RAG 포함 전체 처리 1초 이내 | 미달·미검증 |

모델 가중치 학습·Fine-tuning은 하지 않았다. 현재 관찰 결과를 주행 제어 명령이나 안전성 보장으로 사용하지 않는다.

## 최소 RAG 1·2단계: 참고 DB와 검색 검증

2026-10-13 사용자 확인을 마친 AMR·카트·지게차·팔레트잭·사람 **5종 × 5장 = 25장**을 저장하고,
MobileCLIP2-S0 이미지 임베딩과 NumPy 코사인 검색을 실제 실행했다. VLM 연결 전의 검색 단독 단계다.

- [확정 사진 목록](data/rag_reference_draft_20261013/manifest.json): v1.1, 사용자 확인 완료.
- [참고 DB](data/rag_index_mobileclip2_s0_20261013/index.json): 참고 사진만 저장. 객체 crop·전체 원본·설명·종류 ID·출처·벡터 행 대응.
- [벡터](data/rag_index_mobileclip2_s0_20261013/embeddings.npy): L2 정규화 FP32, 25×512, 배열 51,200바이트. 사진·모델 용량은 별도.
- [검색 검토 화면](results/rag_retrieval_mobileclip2_s0_20261013_final/index.html): 입력 사진과 실제 상위 3장, crop/전체 장면 선택, Top-1 불일치 필터.
- [측정 요약](results/rag_retrieval_mobileclip2_s0_20261013_final/summary.json), [전체 115건](results/rag_retrieval_mobileclip2_s0_20261013_final/retrieval_results.csv), [검증 기록](results/rag_retrieval_mobileclip2_s0_20261013_final/verification.json).
- [검색 결과 사진](results/rag_retrieval_mobileclip2_s0_20261013_final/retrieval_overview.jpg), [Top-1 불일치 3장](results/rag_retrieval_mobileclip2_s0_20261013_final/top1_misses.jpg).

실행 환경은 **PC RTX 5070 Ti / WSL Ubuntu-22.04 / PyTorch 2.13.0+cu130 / FP32 / batch 1**이다.
Jetson 실행 결과나 TensorRT 속도가 아니다. 텍스트 인코더는 사용하지 않는다.
Apple [공식 가중치](https://huggingface.co/apple/MobileCLIP2-S0)를 리비전
`3136ea51c8ed56b9f9abfab04cb816735aaad6cb`로 고정했다. [모델 잠금 기록](models/mobileclip2_s0/model_lock.json)에 SHA-256을 저장했다.
[공식 사용법](https://github.com/apple-aiml-research/ml-mobileclip)에 맞춰 eval 모드와 추론용 reparameterization을 적용하고,
변환 전후 출력도 비교했다. 전처리는 Resize 256 / bilinear / CenterCrop 256 / mean 0 / std 1이다.

| 입력·집계 | Top-1 | Top-3 |
| --- | --- | --- |
| 객체 crop 10장: 같은 종류 참고 포함 | 7/10 | 10/10 |
| 전체 장면 10장: 지정한 목표 종류 참고 포함 | 3/10 | 6/10 |

Top-3은 상위 **참고 이미지 3장 중 같은 종류가 한 장 이상 있음**을 뜻하며, 서로 다른 종류 3개를 뽑는 방식은 아니다.
crop Top-1은 지게차 2/2, 팔레트잭 1/2, 카트 0/2, AMR 2/2, 사람 2/2다.
Q04는 팔레트잭 대신 카트, Q05·Q06은 카트 대신 AMR가 먼저 검색됐다. 목표 종류는 각각 2·3·3위에 있다.
전체 장면에는 여러 객체가 있으므로 다른 종류 검색을 곧바로 객체 오인식으로 채점하지 않고 지정 목표의 검색 여부만 본다.
확정 참고 사진을 결과에 맞춰 교체하거나 임계값을 테스트 세트에 맞춰 조정하지 않았다.

최종 코드는 워밍업 3건을 제외하고 **23입력 × 5회차 = 115건**을 측정했다.
23입력은 query crop 10 + 미등록 비교 crop 3 + query 전체 장면 10이다. 순위는 5회 모두 동일했다.
crop query 50건의 입력 파일 읽기부터 임베딩·검색·참고 메타데이터 준비까지 평균 **16.52ms**, p95 **38.47ms**, 최대 **44.57ms**다.
그중 코사인 정렬 평균은 **0.106ms**다. 전체 장면 50건은 평균 37.57ms, p95 76.59ms다.
매번 인코더를 실행하며 query 벡터 캐시는 쓰지 않는다. 반복 파일 읽기의 OS 캐시 영향은 포함한다.
모델 로딩 약 3.74초, DB 로딩·해시 검사 약 129ms는 별도다. ROI 탐지·crop 생성, 참고 이미지의 VLM용 픽셀 읽기,
VLM 추론·구조화·AI Event 변환은 측정에 포함하지 않았다. 따라서 전체 RAG 추가 지연이나 전체 1초 달성 수치가 아니다.

처음 측정한 결과는 `results/rag_retrieval_mobileclip2_s0_20261013`에 보존했다.
호출 때마다 경로를 확인하던 비용을 DB 로딩 때 한 번 처리하도록 수정한 뒤 `_final` 폴더에 재측정했다.
최종 요약은 `_final`을 기준으로 한다. 검색 계약 테스트 5개와 저장 벡터 재계산·사진 해시·검토 링크 187개 검사를 통과했다.

아래 명령은 기존 호스트 WSL 환경에서 실행한다. 검색 패키지는 `.cache/rag_host/python`에 설치하여 기존 VLM 패키지를 변경하지 않았다.
`requirements.txt`나 `requirements-rag-host.txt`를 Jetson Edge-LLM 환경에 자동으로 설치하지 않는다.

```bash
cd /mnt/c/Users/RND-001/prj/vlm
.venv-awq-host/bin/python -m pip install --target .cache/rag_host/python --no-deps -r requirements-rag-host.txt
export PYTHONPATH="$PWD/.cache/rag_host/python"
.venv-awq-host/bin/python scripts/prepare_rag_model.py
# 새 출력 경로를 사용해 기존 실험을 보존한다.
.venv-awq-host/bin/python scripts/build_rag_index.py --output-dir data/rag_index_manual_01
.venv-awq-host/bin/python evaluation/evaluate_rag.py --index-dir data/rag_index_manual_01 --output-dir results/rag_retrieval_manual_01 --passes 5
.venv-awq-host/bin/python scripts/search_rag.py --image data/rag_reference_draft_20261013/query/crops/Q05_cart.png
.venv-awq-host/bin/python -m unittest evaluation.test_rag -v
.venv-awq-host/bin/python evaluation/verify_rag_artifacts.py --index-dir data/rag_index_manual_01 --result-dir results/rag_retrieval_manual_01
```

`search_rag.py`는 이미지 경로만 받아 참고 이미지 경로·설명·종류 ID·유사도를 반환하며 테스트 정답을 읽지 않는다.
통합 시 `MobileCLIPImageEncoder`와 `ReferenceIndex`를 한 번 로딩한 뒤 `encode → search → reference_payload`를 매 호출 실행할 수 있다.
현재 종류 ID는 `OBJ-AMR` 등이며 장비별 고유 ID가 아니다.
팔레트 비교 crop 3장은 DB에 등록하지 않는다. 현재 자동 거절 임계값이 없어서 미등록 입력도 가장 가까운 참고 사진을 반환한다.
10개 query는 종류별 2장뿐이고 수동 라벨 crop을 사용했다. 프레임 그룹을 분리했지만 독립 현장·실시간 YOLO ROI 성능 검증은 아니다.
후속 ROI·VLM 연결·Jetson 검증은 아래 실험에 기록했다. 실제 IPC 영상에서의 상시 처리와 현장 검증은 남아 있다.

## 최소 RAG 연결과 Jetson 비교 결과

2026-10-13 Jetson Orin NX / JetPack 7.2 / TensorRT 10.16.2.10 / Edge-LLM 0.11.0 / 40W(mode 4)에서
**기존 4개 상태 450건 + 별도 객체 종류 진단 30건**을 실행했다. 모델은 같은 고정 Qwen3-VL-2B 리비전의 FP16이다.
기존 단일 이미지 실행·프롬프트·기본 RAG 없음 설정은 유지한다. 새 실험은 `scripts/run_rag_edgellm.py`에서 참고 개수를 명시한다.

### 실제 검색 입력과 임베딩 엔진

기존 카메라용 5종 YOLO 모델 `coco_synthetic_mixed_v1/.../weights/epoch22.pt`를 그대로 사용했다.
입력 640 / confidence 0.25 / NMS IoU 0.7 조건에서 50장 중 35장은 검출됐고 15장은 검출 없음이었다.
가장 높은 검출 confidence의 박스 하나에 8% 문맥 여유를 붙여 검색 crop을 만들었다.
검출 없음은 전체 장면 검색으로 처리하며, 정답 종류·정답 박스를 ROI 선택이나 참고 검색에 사용하지 않았다.
검출 종류로 참고 DB를 제한하지 않는다. 이 단일 ROI 정책은 개발용 선택이며 모든 장면 객체를 대표하지 않는다.
[ROI·모델 해시·전체 검출 기록](data/rag_yolo_rois_20261013/rois.json)에 설정과 결과를 보존했다.
YOLO는 **PC에서 미리 실행**했으므로 아래 Jetson 처리 시간에 실제 탐지·ROI 생성 시간은 포함하지 않는다.

MobileCLIP2-S0 이미지 인코더를 ONNX opset 17, 고정 1×3×256×256으로 내보내고 Jetson에서 TensorRT FP16 허용 엔진으로 빌드했다.
외부 I/O는 FP32이며 텍스트 인코더와 PyTorch를 Jetson에 추가하지 않았다.
38장(참고 25 + query 10 + 비교 3)의 전처리 입력은 PC 기준 배열과 픽셀 단위로 같았다.
FP32와 임베딩 코사인 최소 0.999928, 최대 절대 오차 0.003550이며 **38장 모두 Top-3 참고 ID 순위가 동일**했다.
[내보내기 기록](models/mobileclip2_s0_onnx_20261013_v3/export.json),
[실제 TensorRT 엔진·검증 기록](models/mobileclip2_s0_trt_20261013/engine.json)을 참고한다.
엔진 plan은 Jetson의 같은 경로에 있고 Windows에는 검증 메타데이터·기준/실측 벡터를 보존했다.
초기 ONNX 내보내기 오류는 추론 전용 tensor의 버전 추적 문제였으며 재매개변수화 시점을 수정해 해결했다.

### 기존 사람·운반장비·시야·경로 4개 상태

같은 50장 × RAG 없음/참고 1장/참고 3장 × 3회차 = **450건 모두 추론·JSON·구조화·내부 이벤트 변환 성공**이다.
조건별 응답은 세 회차에서 동일했다. 조건 순서는 회차별로 순환했고 조건·회차마다 새 프로세스를 사용했다.
각 현재 장면은 한 번만 처리하며 고정 참고 사진은 런타임 시각 캐시가 재사용할 수 있다.
세 조건은 모델·FP16·기본 original 프롬프트·샘플링·minified JSON 문법·이미지당 토큰 상한을 동일하게 유지했다.
다중 이미지용 엔진 한도는 공통 총 3072 / 이미지당 768 / 입력·KV 4096 / 생성 128이다.
기존 캐시를 퇴출하지 않도록 `models/edgellm_rag_20261013`에 새 엔진을 분리했다.

| 조건 | 4필드 일치 /600 | 4필드 전체 일치 /150 | 평균 | p95 | 1초 이하 /150 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RAG 없음 | 402 | 39 | 1.502초 | 1.802초 | 0 |
| 참고 1장 | 345 | 21 | 1.702초 | 2.140초 | 0 |
| 참고 3장 | 378 | 30 | 1.965초 | 2.510초 | 0 |

필드 점수는 50장 × 4필드 × 3회 = 600개다. 독립 사진 450장이 아니며 정답 unknown도 승인 기준대로 채점했다.
평균·p95는 각 프로세스 첫 요청을 제외한 147건이다. 성공·일치·1초 이하 개수는 전체 150건을 포함한다.
현재 장면 앞에는 CURRENT SCENE, 참고 앞에는 REFERENCE EXAMPLE을 붙이고 참고를 현재 관측으로 세지 않도록 지시했다.
이미지 crop·설명·사진 ID·종류 ID를 함께 전달했으며 테스트 정답·선정 메모는 입력에 넣지 않았다.
구조화 결과의 `context.rag_used`와 실제 참고 ID도 기록했다.

RAG 없음과 짝지은 600필드 중 참고 1장은 개선 24 / 악화 81, 참고 3장은 개선 27 / 악화 51이었다.
나머지 변화는 틀린 상태 사이의 전환이며 단순히 판단이 바뀐 것을 개선으로 세지 않았다.
전체 요청의 짝지은 추가 시간 평균은 참고 1장 **206ms**, 참고 3장 **462ms**였다.
검색 자체(ROI 파일 해시 확인·읽기·전처리·TensorRT 임베딩·정렬·메타데이터)는 두 RAG 조건 모두 평균 약 **64ms**다.
참고 픽셀 읽기·base64 입력·추가 시각 처리·prefill·decode·후처리는 전체 시간에 반영했다.
모델/DB 로딩·엔진 빌드·PC의 YOLO·ROI 생성·IPC/ACS·결과 저장은 제외했다. **실시간 전체 1초 요구사항은 미달**이다.

[사진별 4개 상태·정답·참고 이미지·지연 비교](results/rag_vlm_comparison_20261013/index.html),
[450건 요약](results/rag_vlm_comparison_20261013/summary.json),
[개선·악화·추가 지연 원본 CSV](results/rag_vlm_comparison_20261013/judgment_changes.csv),
[독립 검산 기록](results/rag_vlm_comparison_20261013/verification.json).
검산은 450건의 입력 해시·참고 개수·설정 동일성·1200개 짝지은 필드 비교·지연·452개 검토 링크를 확인했다.

### 객체 crop 10장 종류 판정 진단

기존 운영용 스키마에 종류 필드를 추가하지 않고, 별도 실험에서 `category`만 출력했다.
query crop 10장은 수동 확인한 ROI이며 앞의 실제 YOLO ROI 50장과 다른 입력이다. 조건별 1회, 총 30건 모두 성공했다.

| 조건 | 종류 정답 /10 | 평균 종류 진단 시간 | p95 |
| --- | ---: | ---: | ---: |
| RAG 없음 | 7 | 0.501초 | 0.827초 |
| 참고 1장 | 9 | 0.724초 | 1.328초 |
| 참고 3장 | 9 | 1.114초 | 2.244초 |

평균·p95는 첫 요청을 제외한 9건이며 기존 4개 상태·AI Event·탐지 시간은 포함하지 않는다.
Q07·Q08 AMR는 RAG 없음의 unknown에서 두 RAG 조건 모두 AMR로 개선됐다.
카트 Q05·Q06은 1위 참고가 AMR여도 VLM은 세 조건에서 cart로 판단했다.
전동 팔레트잭 Q04는 없음/1장/3장에서 각각 forklift/cart/forklift로 나와 모두 틀렸다.
종류별 2장뿐이고 AMR 참고는 같은 출처·장소·장비 중심이므로 9/10을 독립 현장 성능으로 일반화하지 않는다.

[종류 진단 사진·판단 비교](results/rag_category_comparison_20261013/index.html),
[30건 검증·진단 요약](results/rag_category_comparison_20261013/summary.json).

**현재 결정:** 기존 4개 상태에 참고 사진을 매번 붙이는 설정은 미채택이다.
객체 종류 보조에는 참고 1장을 후속 후보로 유지한다. 이 소규모 진단에서는 3장이 1장보다 종류 점수를 높이지 못하고 지연만 늘었다.
후속 과제는 객체 종류 보조와 시야·경로 판단의 입력 분리, 전동 팔레트잭 경계 사례, 다양한 장소와 미등록 객체 검증,
IPC의 실제 ROI 전달·상시 실행·전체 처리 지연이다. 자동 거절 임계값은 아직 설정하지 않았다.

Jetson에 준비된 자료를 사용한 재실행(기존 결과를 보호하기 위해 새 출력 경로):

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python scripts/run_rag_edgellm.py --references 1 --output-dir results/rag_single_manual_01 --numbers 1
.venv-edgellm/bin/python evaluation/run_rag_comparison.py --output-root results/rag_comparison_manual_01 --passes 3
.venv-edgellm/bin/python scripts/run_rag_category_diagnostic.py --references 1 --output-dir results/rag_category_manual_01
```

`src/rag_trt.py`는 Jetson GPU 모듈이며 `src/rag_vlm.py`는 이미지·설명 입력 구성이다.
`evaluation/verify_rag_vlm_comparison.py`와 `evaluation/summarize_rag_categories.py`는 저장 결과만으로 PC에서도 검산할 수 있다.
검색·입력 계약 테스트 8개와 실제 480건 실행을 확인했다. 비밀번호는 숨김 표준입력으로 받아 파일·명령 인자·실험 로그에 저장하지 않는다.

## YOLO 없이 전체 사진 RAG 비교 — 2026-10-14

사용자 요청으로 YOLO·객체 crop·중앙 crop 없이 **현재 원본 사진 전체**로 검색하는 조건을 추가했다.
MobileCLIP2-S0 TensorRT는 같은 가중치를 사용하며, 전체 사진을 비율 유지 bilinear 축소 후 256×256 회색(RGB128) 여백으로 채운다.
저장된 참고 DB의 승인 객체 사진 25장·설명·ID·벡터는 바꾸지 않았다. VLM의 현재 장면은 모든 조건에서 동일한 전체 원본이다.
전체 사진 실행기는 YOLO 결과 파일을 읽지 않으며 매 호출마다 새 검색 임베딩을 계산한다.

같은 Jetson Orin NX 40W에서 기존 FP16·original 프롬프트·JSON 문법·토큰 한도를 유지했다.
RAG 없음/크롭 1장/전체 1장/크롭 3장/전체 3장의 순서를 회차별로 바꾸고, 조건별 독립 프로세스로 50장×3회×5조건 **750건 모두 성공**했다.
이전 실측과 동일한 정답 SHA-256을 확인했다. 기존 세 조건의 응답은 과거 원본과 모두 동일하며 새 결과도 세 회차에서 같았다.

| 조건 | 사람·장비·시야·경로 필드 일치 | 사진의 4필드 전체 일치 | 평균 | p95 | 검색 평균 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RAG 없음 | 402/600 (67.0%) | 39/150 | 1.501초 | 1.795초 | 0.00ms |
| YOLO crop · 참고 1장 | 345/600 (57.5%) | 21/150 | 1.701초 | 2.142초 | 64.62ms |
| 전체 사진 · 참고 1장 | 369/600 (61.5%) | 27/150 | 1.686초 | 2.016초 | 39.40ms |
| YOLO crop · 참고 3장 | 378/600 (63.0%) | 30/150 | 1.965초 | 2.513초 | 64.53ms |
| 전체 사진 · 참고 3장 | 372/600 (62.0%) | 27/150 | 2.120초 | 2.566초 | 39.65ms |

평균·p95·검색 평균은 각 프로세스 첫 요청을 제외한 조건별 147건, 점수는 전체 조건별 150건/600필드다.
사진 50장을 반복한 결과로 독립 사진 750장의 성능이 아니며, 다섯 객체 종류 정확도도 아니다. 모든 조건에서 1초 이하 요청은 0건이다.

| 조건 | 사람 | 운반장비 | 시야 | 이동 공간 |
| --- | ---: | ---: | ---: | ---: |
| RAG 없음 | 126/150 | 81/150 | 114/150 | 81/150 |
| YOLO crop · 참고 1장 | 117/150 | 63/150 | 96/150 | 69/150 |
| 전체 사진 · 참고 1장 | 120/150 | 69/150 | 117/150 | 63/150 |
| YOLO crop · 참고 3장 | 117/150 | 78/150 | 117/150 | 66/150 |
| 전체 사진 · 참고 3장 | 117/150 | 69/150 | 123/150 | 63/150 |

**해석:** 전체 사진+참고 1장은 크롭+참고 1장보다 4.0%p 높고 평균 약 15ms 빨랐다.
하지만 RAG 없음보다 5.5%p 낮고 평균 약 185ms 추가됐다. 한 회차 200필드 기준 RAG 없음 대비 개선 10개·악화 21개다.
전체 사진+참고 3장은 크롭+참고 3장보다 1.0%p 낮고 평균 약 155ms 느렸다.
전체 사진에서 참고를 1장→3장으로 늘리면 점수는 0.5%p 높아지고 평균 약 434ms 늘었다.
전체 사진 검색도 동작하므로 YOLO가 필수라는 결론은 없다. 현재 입력 구성에서는 기존 네 상태에 RAG를 매번 붙이는 이득이 확인되지 않았다.
기존 기본 실행은 RAG off를 유지하며 전체 사진 방식은 별도 실험 실행기로 제공한다.

**지연 범위:** Jetson의 원본/검색 파일 읽기·해시 검사·전처리·TensorRT 임베딩·코사인 검색·참고 사진/설명 입력·VLM·시멘틱/내부 이벤트 변환까지다.
기존 YOLO 조건은 PC에서 미리 생성한 PNG crop을 사용하므로 탐지·crop 생성 시간은 미포함이다. 전체 사진 조건은 JPEG를 읽으므로 파일 디코딩 차이도 포함된다.
모델/DB/엔진 로딩·검색 입력 검토 PNG 저장·결과 파일 저장·IPC/ACS는 제외한다. 라이브 전체 지연 절감량으로 해석하지 않는다.
고정 참고 사진의 VLM 시각 캐시 재사용은 가능하다. 전체 사진과 크롭 비교는 검색 전처리 변경도 포함하며 crop 하나의 효과만 분리한 실험은 아니다.

[사진별 비교 화면](results/rag_whole_scene_20261014/comparison/index.html),
[750건 측정 요약·과거 결과 비교](results/rag_whole_scene_20261014/comparison/summary.json),
[판단 변화·추가 지연 CSV](results/rag_whole_scene_20261014/comparison/judgment_changes.csv),
[독립 검산 기록](results/rag_whole_scene_20261014/comparison/verification.json).
검산은 원본 JSON 직접 채점, 750건 입력·참고 개수·설정·지연, 전체 사진 임베딩과 검색 순위 300건,
가장자리를 보존한 전처리 사진 300건의 픽셀, 짝지은 상태 비교 3600개와 로컬 링크 1103개를 확인했다.
가로·세로 사진의 네 가장자리 보존을 포함한 검색·입력 계약 테스트 10개도 통과했다.

Jetson 재실행은 반드시 새 출력 경로를 사용한다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python scripts/run_rag_whole_scene_edgellm.py --references 1 --output-dir results/rag_whole_manual_01
.venv-edgellm/bin/python evaluation/run_rag_whole_scene_comparison.py --output-root results/rag_whole_comparison_manual_01 --passes 3
# PC 또는 Jetson에서 저장된 결과 검산
python evaluation/verify_rag_whole_scene_comparison.py --result-dir results/rag_whole_comparison_manual_01
```

`src/rag_whole_scene.py`는 전체 영역 전처리, `scripts/run_rag_whole_scene_edgellm.py`는 YOLO 없는 연결 실행기다.
기존 `src/rag_trt.py`의 공식 CenterCrop 전처리와 `scripts/run_rag_edgellm.py`의 ROI 경로는 유지했다.

## 객체 종류 출력과 50장 정답 초안 — 2026-10-14

사용자 요청으로 YOLO 없는 전체 사진 경로에 `object_types` 배열을 추가했다. 기존 네 상태 정의는 재사용하며 한 번의 VLM 호출로 생성한다.
`src/object_types.py`가 DB 전체 종류 목록·문법·파서·종류 ID 연결과 상충 경고를 담당하고 `scripts/run_rag_object_types_edgellm.py`로 실행한다.
기존 기본 실행기와 운영 기본값은 유지한다. 새 실행기는 기본 참고 1장이고 0/1/3장 실험 옵션을 지원한다.

Jetson에서 smoke7장과 demo50장 총57건 모두 출력·파싱·ID 연결에 성공했다. demo 중21장은 존재 상태/종류가 상충하여 부분 판정으로 기록했고 임의 보정하지 않았다.
50장 원본을 직접 본 종류 정답은 **사용자 확인 대기 초안**으로 별도 작성했으며 정확도는 아직 채점하지 않았다.
AMR 확정 양성은 초안에서0장이므로 AMR 재현율은 검증할 수 없다. 이미지 단위 종류 존재 집합이며 개체 수·박스·장비 일련번호는 미포함이다.

[50장 원본·종류 정답 확인](data/evaluation50_object_types_draft_20261014/index.html),
[미승인 정답 JSON](data/evaluation50_object_types_draft_20261014/annotations.json),
[실제 종류·상태 출력](results/rag_object_types_20261014/demo50_refs1/index.html),
[동작 검증 기록](results/rag_object_types_20261014/verification.json),
[실행·평가 방법](results/rag_object_types_20261014/README.md).
검산은50건 원본/종류ID/검색벡터/전체사진전처리, 초안50건 해시와 후보ID, 검토링크101개를 확인했다. 계약 테스트14개와 JS 문법을 통과했다.
브라우저 자동 화면 검사는 로컬 file URL 정책으로 제한됐다. 평가기는 승인 전 종류 초안을 채점하지 않는다.

## 마지막으로 확인한 환경

아래는 2026-10-13 젯슨 확인 기록이다. 재설치 전 JetPack 5·25W·GGUF 기록과 구분한다.

| 항목 | 확인 값 |
| --- | --- |
| 장치 | J4012 / Jetson Orin NX 16GB, GPU SM 8.7 |
| 젯슨 작업 경로 | `/home/hana/Desktop/vlm` |
| OS·플랫폼 | Ubuntu 24.04.4 / L4T 39.2.0 / JetPack 7.2-b187 |
| GPU 라이브러리 | CUDA Toolkit 13.2.1 / cuDNN 9.20.0.46 / 시스템 TensorRT 10.16.2.10 |
| Python·환경 | Python 3.12.3 / `.venv-edgellm` |
| 실행 엔진 | TensorRT Edge-LLM 0.11.0, 네이티브 C++·CUDA GPU 추론 |
| 전력 프로필 | 40W, mode 4. 프로필 이름이며 상시 실제 소비전력 40W라는 뜻은 아님 |
| 모델 | `Qwen/Qwen3-VL-2B-Instruct` |
| 모델 리비전 | `89644892e4d85e24eaac8bacfd4f463576704203` |

TensorRT **Edge-LLM**과 논문의 TensorRT-LLM은 다른 런타임이다.
현재 Python 프런트엔드와 체크포인트 직접 엔진 빌드는 실험적 경로다.
AWQ는 언어부 선형 가중치를 4비트로 변환했으며 이미지 인코더·임베딩·출력 헤드·KV 캐시는 FP16이다.
변환은 PC의 별도 WSL Ubuntu-22.04에서 했고, 엔진 생성과 아래 속도 측정은 젯슨 GPU에서 했다.

## 설치와 확인

이미 준비된 젯슨은 설치를 반복하지 않고 다음 확인 명령만 사용한다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python -m pip check
.venv-edgellm/bin/python -c 'import tensorrt; from tensorrt_edgellm import runtime; runtime.load(); print(tensorrt.__version__)'
.venv-edgellm/bin/python -m unittest evaluation.test_semantic
```

새 가상환경이 필요한 경우에만 다음을 실행한다. CUDA·TensorRT는 JetPack의 시스템 패키지를 사용한다.

```bash
cd /home/hana/Desktop/vlm
python3.12 -m venv --system-site-packages .venv-edgellm
.venv-edgellm/bin/python -m pip install -r requirements-edgellm.txt
.venv-edgellm/bin/python -m pip check
```

`python3.12-venv`가 없을 때만 `sudo apt install python3.12-venv`가 필요하다.
구형 `requirements.txt`를 이 환경에 설치하거나 TensorRT를 pip로 덮어쓰지 않는다.
추론 경로에는 PyTorch가 필요하지 않다. 최신 PC·젯슨 회귀 기록은 111개 중 92개 통과·PyTorch 의존 19개 생략이다.
모델 원본은 고정 리비전으로 내려받으며, 준비된 동일 옵션의 엔진은 캐시를 재사용한다.
최초 다운로드·엔진 생성·모델 준비 시간은 추론 지연과 별도다.
AWQ 변환·보정 조건·경고·호스트 준비는 [10월 12일 상세 기록](reports/experiments_2026-10-12.md)을 참고한다.

## 모델 재생성 (Git 제외 폴더)

`models/`(약 9.7GB)와 `tools/TensorRT-Edge-LLM/`은 Git에 올리지 않는다. 새 PC·젯슨에서는 아래 순서로 다시 만든다.
각 폴더의 `source_record.json`·`quantization_record.json`·`model_lock.json`에 원본 리비전과 SHA-256이 있으므로, 기존 PC 폴더가 남아 있으면 그 기록과 대조한다.
**AWQ 재양자화 결과는 원본과 바이트 단위로 같다고 보장하지 않는다.** 해시가 다르면 기존 결과와 같은 조건으로 재검증한 뒤 사용한다. 가능하면 기존 AWQ 폴더를 별도 백업에서 복원하는 것을 우선한다.

| 폴더 | 원본·리비전 | 만드는 곳 | 용도 |
| --- | --- | --- | --- |
| `tools/TensorRT-Edge-LLM/` | NVIDIA/TensorRT-Edge-LLM `v0.11.0` / `95515c2f87fba8982db5a519f9022277667b3cc9` | PC WSL | AWQ 변환 SDK |
| `models/qwen3vl2b_source_89644892/` | `Qwen/Qwen3-VL-2B-Instruct` / `89644892e4d85e24eaac8bacfd4f463576704203` | PC WSL | AWQ 변환 원본 |
| `models/qwen3vl2b_int4_awq_128/` | 위 원본 → W4A16 AWQ, MMMU validation 128장 보정 | PC WSL → 젯슨 복사 | **현재 기본 VLM** (`config/ipc_vlm.json`) |
| `models/edgellm/` | 위 체크포인트로 자동 빌드 | 젯슨 첫 실행 | TensorRT Edge-LLM 엔진 캐시 |
| `models/huggingface/` | FP16 원본 자동 다운로드 | 젯슨 첫 실행 | `--checkpoint` 없이 FP16 실행 시 |
| `models/qwen35_08b_source_2fc06364/` | `Qwen/Qwen3.5-0.8B` / `2fc06364715b967f1860aea9cf38778875588b17` | PC WSL | 소형 모델 시험 원본 |
| `models/qwen35_08b_int4_awq_128_512/` | 위 원본 → W4A16 AWQ, 보정 이미지 긴 변 512px | PC WSL → 젯슨 복사 | 소형 모델 시험 |
| `models/mobileclip2_s0/` | `apple/MobileCLIP2-S0` / `3136ea51c8ed56b9f9abfab04cb816735aaad6cb` | PC WSL | RAG 이미지 임베딩 |
| `models/mobileclip2_s0_onnx_20261013_v3/` | 위 가중치 → ONNX opset 17, 1×3×256×256 | PC WSL | 젯슨 TensorRT 입력 |
| `models/mobileclip2_s0_trt_20261013/` | 위 ONNX → TensorRT | 젯슨 | RAG 임베딩 엔진 (PC에는 검증 기록만) |
| `models/dinov2_small/` | `facebook/dinov2-small` / `ed25f3a31f01632728cabb09d1542f84ab7b0056` | PC WSL | 등록 물체 임베딩 PoC |
| `models/embedding_poc/` | 위 두 임베딩 모델 → OpenVINO IR | PC WSL | 등록 물체 PoC (`evaluation/registry_poc/`) |

`models/mobileclip2_s0_onnx_20261013/`·`_v2/`는 실패한 초기 내보내기 빈 폴더이고, `models/edgellm_rag_20261013/`은 RAG 다중 이미지 비교용으로 분리한 젯슨 엔진 캐시다. 재생성하지 않아도 된다.

### 1. PC 변환 환경 (WSL Ubuntu-22.04, 처음 한 번)

```bash
cd /mnt/c/Users/RND-001/prj/vlm
sudo apt update
sudo apt install -y python3-venv build-essential python3-dev
git clone --depth 1 --branch v0.11.0 https://github.com/NVIDIA/TensorRT-Edge-LLM.git tools/TensorRT-Edge-LLM
git -C tools/TensorRT-Edge-LLM rev-parse HEAD   # 95515c2f87fba8982db5a519f9022277667b3cc9 확인
python3 -m venv .venv-awq-host
.venv-awq-host/bin/python -m pip install --upgrade pip
.venv-awq-host/bin/python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
.venv-awq-host/bin/python -m pip install -e 'tools/TensorRT-Edge-LLM[tools]'
.venv-awq-host/bin/python -m pip check
```

기록된 변환 환경은 RTX 5070 Ti 16GB, PyTorch 2.13.0+cu130, ModelOpt 0.45.0, Transformers 5.14.1이다.
첫 변환에서 Triton C 컴파일러 누락으로 실패하면 `build-essential` 설치 여부를 확인한다.

### 2. Qwen3-VL-2B INT4 AWQ (현재 기본)

```bash
cd /mnt/c/Users/RND-001/prj/vlm
export HF_HOME="$PWD/.cache/hf_awq"
export XDG_CACHE_HOME="$PWD/.cache/awq_host"
export CUDA_CACHE_PATH="$PWD/.cache/awq_host/cuda"
.venv-awq-host/bin/hf download Qwen/Qwen3-VL-2B-Instruct \
  --revision 89644892e4d85e24eaac8bacfd4f463576704203 \
  --local-dir models/qwen3vl2b_source_89644892
sha256sum models/qwen3vl2b_source_89644892/model.safetensors
# 7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0 확인
test ! -e models/qwen3vl2b_int4_awq_128 && \
.venv-awq-host/bin/python -u -m tensorrt_edgellm.scripts.quantize llm \
  --model_dir models/qwen3vl2b_source_89644892 \
  --output_dir models/qwen3vl2b_int4_awq_128 \
  --quantization int4_awq --dtype fp16 --device cuda \
  --image_dataset mmmu --num_samples 128
sha256sum models/qwen3vl2b_int4_awq_128/model.safetensors
# 기존 결과: b7cd727161c63e8a2b047e9e21647f33fb6ef8405ad46424bb0e73b198bb9989 (2,186,333,424 bytes)
```

변환은 약 9분 걸린다. 평가 이미지·정답은 보정에 사용하지 않는다.
결과 폴더를 젯슨 `/home/hana/Desktop/vlm/models/qwen3vl2b_int4_awq_128/`로 복사하고 젯슨에서도 SHA-256을 대조한다.
엔진 `models/edgellm/`은 젯슨에서 `scripts/test_edgellm.py --checkpoint models/qwen3vl2b_int4_awq_128 --precision int4_awq` 또는 IPC 실행을 처음 할 때 자동으로 빌드된다. 엔진 생성 시간은 추론 지연에 포함하지 않는다.

### 3. Qwen3.5-0.8B INT4 AWQ (소형 모델 시험)

```bash
cd /mnt/c/Users/RND-001/prj/vlm
.venv-awq-host/bin/hf download Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --local-dir models/qwen35_08b_source_2fc06364
sha256sum models/qwen35_08b_source_2fc06364/model.safetensors-00001-of-00001.safetensors
# 04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696 확인
.venv-awq-host/bin/python scripts/quantize_vlm_awq.py \
  --model-dir models/qwen35_08b_source_2fc06364 \
  --output-dir models/qwen35_08b_int4_awq_128_512 \
  --image-edge 512 --num-samples 128
# 기존 결과: d29d5f423612ab22daf04d3993f6a8ff12244882afe0276630b7885dea1d84f4 (1,496,005,032 bytes)
```

### 4. RAG·등록 물체 임베딩 모델

```bash
cd /mnt/c/Users/RND-001/prj/vlm
.venv-awq-host/bin/python -m pip install --target .cache/rag_host/python --no-deps -r requirements-rag-host.txt
export PYTHONPATH="$PWD/.cache/rag_host/python"
# MobileCLIP2-S0: 고정 리비전 다운로드와 해시 기록 (models/mobileclip2_s0/)
.venv-awq-host/bin/python scripts/prepare_rag_model.py
# ONNX 내보내기: 기존 폴더가 있으면 새 이름을 쓴다
.venv-awq-host/bin/python scripts/export_rag_encoder.py --output-dir models/mobileclip2_s0_onnx_20261013_v3
# DINOv2-S/14
.venv-awq-host/bin/hf download facebook/dinov2-small \
  --revision ed25f3a31f01632728cabb09d1542f84ab7b0056 \
  --include model.safetensors config.json preprocessor_config.json \
  --local-dir models/dinov2_small
```

MobileCLIP2 체크포인트 SHA-256은 `bc3bc861baa680df2f9e3dc1aa0acbe5a21af21032df385026dda70c33505aa6`, DINOv2 `model.safetensors`는 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`이다.
ONNX 폴더를 젯슨 같은 경로로 복사한 뒤 젯슨에서 `scripts/build_rag_trt.py --output-dir models/mobileclip2_s0_trt_20261013`로 TensorRT 엔진을 빌드한다.
OpenVINO IR(`models/embedding_poc/`)은 `evaluation/registry_poc/convert_mobileclip.py`(WSL `python3`, openvino 필요)와 `convert_dinov2.py`(transformers·openvino·torch가 있는 Python, 예: amr_detection `.venv`)로 만든다.

## 단일 이미지 테스트

기준 FP16 + 공백 없는 JSON:

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python scripts/test_edgellm.py \
  --image data/images/03_aihub_person_box_frame_025470.jpg \
  --precision fp16 --output-format json --constrain-json --minified-json \
  --path-assessment visible_scene --profile-stages --output-dir results/edgellm_single_manual_01
```

후속 후보 AWQ + 필드 구분 출력:

```bash
.venv-edgellm/bin/python scripts/test_edgellm.py \
  --image data/images/03_aihub_person_box_frame_025470.jpg \
  --precision int4_awq --checkpoint models/qwen3vl2b_int4_awq_128 \
  --output-format keyed --path-assessment visible_scene --profile-stages \
  --output-dir results/edgellm_keyed_manual_01
```

이미지 경로만 바꿔 사용할 수 있다. 결과 보호를 위해 매번 새 `--output-dir`을 지정한다.
`values`, `keyed`, `keyed_codes`는 자체 생성 문법을 쓰므로 JSON 전용 두 옵션과 함께 지정하지 않는다.
실험용 `--output-format keyed_codes`는 상태를 한 글자 코드로 바꾼다. 오늘 품질 저하로 채택하지 않았으며 [코드표·단일 실행법](reports/experiments_2026-10-13.md)에 기록했다.
`--repeat N`은 같은 프로세스에서 모델을 재로드하지 않지만, 같은 이미지 반복은 시각 인코더를
건너뛸 수 있어 새 영상 프레임 지연으로 해석하지 않는다.
Edge-LLM 단일/Batch의 경로 기본값은 `visible_scene`이다. 과거 unknown 제한 재현은 `--path-assessment legacy`를 쓰고 `--forward-view`는 생략한다.

## Batch Benchmark와 채점

```bash
.venv-edgellm/bin/python scripts/test_edgellm.py \
  --image-manifest data/representative_images.json \
  --precision fp16 --output-format json --constrain-json --minified-json \
  --path-assessment visible_scene --profile-stages --output-dir results/edgellm_batch_manual_01
.venv-edgellm/bin/python evaluation/evaluate_results.py \
  --predictions results/edgellm_batch_manual_01/predictions.json \
  --evaluation-scope representative --include-conditional --output-dir results/edgellm_batch_manual_01/review
```

FP16/AWQ 각각 JSON/keyed를 독립 프로세스로 3회 비교:

```bash
.venv-edgellm/bin/python evaluation/run_edgellm_experiment.py \
  --comparison keyed --path-assessment visible_scene --phase run --passes 3 \
  --output-root results/edgellm_compare_manual_01
```

키 없는 상태값 비교는 `--comparison values`를 쓴다.
JSON/필드+단어/필드+코드를 FP16/AWQ 각각 비교하려면 `--comparison keyed_codes`를 쓴다. 총 6조건 × 12장 × 3회다.
비교기의 경로 기본값은 과거 재현용 `legacy`이므로 경로를 평가하려면 `--path-assessment visible_scene`을 명시한다.
같은 날의 기존 경로 고정 결과와 비교하려면 `--baseline-root results/edgellm_keyed_codes_20261013/matrix`를 추가한다. 과거 실측을 새로 재실행하는 옵션은 아니다.
GPU 세부 추적은 동일 비교 경로에서 `--phase profile`로 별도 실행하고 `--phase summarize`로 재집계한다.
Nsight 결과를 일반 지연에 섞지 않는다. 추적 설치 경로는 스크립트의 `--nsys`로 지정할 수 있다.
명령별 결과·측정 조건·GPU span 해석은 [10월 12일 기록](reports/experiments_2026-10-12.md)에 있다.

## 출력과 측정 범위

네 상태의 원래 필드명은 `people / equipment / visibility / path`다.
출력 표현만 바꾸고 엄격한 파서로 동일한 구조화·내부 이벤트 변환기를 사용한다.

| 출력 옵션 | 원본 표현 |
| --- | --- |
| json | `{"people":"present","equipment":"present","visibility":"clear","path":"unknown"}` |
| values | `present present clear unknown` |
| keyed | `p=present;e=present;v=clear;r=unknown` |
| keyed_codes | `p=P;e=P;v=C;r=U` (실험용, 미채택) |
| single_token | `C` (경로만 출력하는 진단. 전체 상태·AI Event 출력 아님) |
| path_word | `blocked_suspected` (경로만 원래 상태 단어로 출력. 여러 토큰 허용) |

이 표는 형식 예시이지 정답이나 프롬프트에 넣는 이미지별 답안이 아니다.
정답 주석은 추론 입력에 넣지 않는다. 문법 제약은 형식만 제한하며 내용이 맞다는 보장은 없다.
`not_observed`는 판독 가능한 영역에서 관찰되지 않았다는 뜻이며 영상 밖·가림 뒤의 부재를 보장하지 않는다.
현재 경로는 ROI 미지정만으로 unknown에 고정하지 않고 보이는 이동 공간을 평가한다. 물체 존재만으로 차단을 확정하지 않으며 실제 이동 불가·안전·주행 명령과 구분한다.
대표 사진은 실제 AMR 전방 카메라로 검증된 영상이 아니다. `forward_view=true`는 기존 내부 파서의 개발용 경로 허용 표시이며 `path_assessment`, `requested_forward_view`, `path_context_note`를 함께 확인한다.

- `predictions.json`: 원본 응답·입력 조건·성공/실패·구조화 결과·내부 AI Event·개별 지연.
- `benchmark.csv`: 요청별 응답·토큰·성공/실패·지연 및 선택적 구간 측정.
- `review.json / review.csv`: 개발용 주석 채점. 날짜별 비교기는 회차별 `review.json`을 저장한다.
- `summary.json / all_responses.csv`: 반복 비교 요약·조건 동일성 검증·원본 응답·프로그램 변환 JSON.

지연은 이미지 읽기·입력 준비·네이티브 추론·파싱·내부 이벤트 변환을 포함한다.
모델 로딩·엔진 생성·파일 저장·RAG·IPC/ACS는 제외한다.
기존 첫 요청의 `warmup=true` 표시는 구분용이며 최신 표에는 그 요청의 문법 컴파일 비용도 포함했다.
형식 실패·잘린 응답은 정상 관찰로 복구하지 않고 실패로 남긴다.

## 시야 생략 비교와 판단

2026-10-13 원본 프롬프트에서 시야(visibility) 정의·출력·시야 이벤트를 제거하고 같은 50장을 세 조건에서 3회씩 GPU 실행했다. 새 450건 모두 성공했고 반복 응답도 조건별로 같았다. 사람·장비·경로의 정의, 이미지·정답·엔진·40W 모드·768 이미지 토큰 상한·128 생성 상한 등은 유지했다.
원본은 직전 50장 실측을 재사용했으며 이번에 다시 실행한 것은 아니다. 악화됐던 equipment_path_v1이 아닌 original 기준이다.

| 조건 | 평균 포함→시야 생략 | 감소 | 생략 p95 | 생략 최대 | 1초 이하 포함→생략 /150 | 공통 상태 일치 /150 | 차단 의심 검출 /6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 + JSON | 1.481→1.248초 | 15.7% | 1.548초 | 1.697초 | 0→19 | 108→113 | 3→1 |
| INT4 AWQ + JSON | 1.121→0.986초 | 12.1% | 1.278초 | 1.318초 | 48→61 | 111→109 | 0→0 |
| INT4 AWQ + 필드+단어 | 0.979→0.873초 | 10.8% | 1.176초 | 1.253초 | 63→129 | 105→107 | 0→0 |

상태 비교는 원본도 사람·장비·경로만 다시 채점한 공통 150개다. 기존 네 필드 200개 점수와 직접 비교하지 않는다. 정답 unknown 14개는 포함하며 확정 정답 136개는 별도 집계했다.

- 시야 생략으로 평균 지연은 약 11~16% 줄었다. 입력 문구와 출력 필드를 함께 줄인 효과이며 시각 입력 연산을 줄인 것은 아니다.
- FP16 경로 전체 일치는 36→40으로 늘었지만 차단 검출은 3/6→1/6으로 줄었다. 열린 경로 오탐은 7/40→1/40으로 감소했다.
- AWQ JSON은 차단을 계속 전부 놓쳤고 열린 경로의 새 차단 오탐 2장이 생겼다. AWQ 필드+단어는 50장 경로를 전부 clear로 출력했다.
- 가장 빠른 조건도 p95 1.176초·최대 1.253초이며 21/150건이 1초 초과다. RAG 포함 전체 1초 요구사항을 충족하지 않는다.

**시야 생략은 --omit-visibility 선택 실험으로 보존하고 기본 네 필드(original)는 유지한다.** 비교 기준은 FP16 JSON이며 어떤 조건도 운영용 경로·전체 1초 검증을 통과한 것은 아니다. 시야를 생략해도 어두운 영역을 정상으로 보완하지 않으며 결과·시야 이벤트를 제외하고 visibility_assessed=false로 기록한다.

[시야 생략 최종 비교·공통 채점](results/edgellm_no_visibility_20261013/matrix/summary.json),
[450건 응답·정답·3필드 상태·지연](results/edgellm_no_visibility_20261013/matrix/all_responses.csv),
[원본·시야 생략 프롬프트 전문](results/edgellm_no_visibility_20261013/prompt_comparison.json),
[상세 조건·오류·검증 기록](reports/experiments_2026-10-13.md).
기존 [원본 50장 비교](results/edgellm_eval50_20261013/matrix/summary.json), [장비·경로 문구 수정 미채택 실험](results/edgellm_prompt_v1_20261013/matrix/summary.json), [12장 경로 비교](results/edgellm_path_20261013/matrix/summary.json)는 보존한다.

## 단일 경로 토큰 속도 진단

같은 50장을 FP16·INT4 AWQ 각각 새 프로세스로 3회 실행했다. 사람·장비·경로 판정 본문은 시야 생략 조건과 동일하게 유지하고, 출력 헤더·문법·파서만 변경해 경로 하나를 C/B/X/U로 출력했다. 생성 상한 128·이미지 상한 768·40W·모델/엔진·픽셀·샘플링은 유지했다. 기존 세 조건 값은 과거 실측 재사용이며 동시 A/B 재측정은 아니다.

| 조건 | 평균 초 | p95 초 | 최대 초 | 1초 이하 /150 |
| --- | --- | --- | --- | --- |
| 기존 FP16 세 상태 JSON | 1.248 | 1.548 | 1.697 | 19 |
| 기존 AWQ 세 상태 JSON | 0.986 | 1.278 | 1.318 | 61 |
| 기존 AWQ 세 상태 필드+단어 | 0.873 | 1.176 | 1.253 | 129 |
| FP16 단일 경로 | 0.547 | 0.847 | 0.887 | 150 |
| AWQ 단일 경로 | 0.577 | 0.880 | 0.918 | 150 |

평균 감소는 FP16 JSON 대비 56.2%·AWQ JSON 대비 41.5%·AWQ 필드+단어 대비 34.0%다. 원본 generated_tokens는 EOS 포함 2개이고 classification_tokens=1·termination_tokens=1로 따로 검증한다. 실제 입력은 평균 901.52토큰으로, 기존 JSON보다 11토큰·필드+단어보다 3토큰 늘었다. 순수 decode만의 효과로 해석하지 않는다.

코드 C=clear / B=blocked_suspected / X=unavailable / U=unknown은 기존 네 경로 상태를 유지한다. 경로만 별도 classification_result에 저장하고 사람·장비 상태·structured_result·AI Event를 만들지 않는다. 논문의 Normal/Abnormal 이진 분류를 그대로 재현한 실험은 아니다.

FP16은 경로 일치 34/50·차단 검출 2/6·열림 오탐 8/40이고, AWQ는 38/50·0/6·2/40이다. 둘 다 unknown/unavailable 정답 네 장을 clear로 답했다. **속도 진단은 성공했지만 전체 기능·판단 품질·RAG 포함 1초 조건을 충족한 것은 아니다.** 기본 네 상태 FP16 JSON과 기존 결과를 유지한다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python evaluation/run_edgellm_experiment.py \
  --output-root results/edgellm_single_token_new/matrix \
  --passes 3 --comparison single_token --path-assessment visible_scene \
  --prompt-variant original --omit-visibility \
  --image-manifest data/evaluation50/manifest.json \
  --annotations data/evaluation50/annotations_draft.json \
  --baseline-root results/edgellm_no_visibility_20261013/matrix
```

단일 이미지에서 scripts/test_edgellm.py --output-format single_token --omit-visibility --path-assessment visible_scene을 사용할 수 있다. JSON 전용 옵션은 함께 지정하지 않는다. 정밀도·체크포인트 지정법은 기존과 같으며 결과 폴더는 새 이름을 쓴다.

[300건 최종 요약·기존 결과 비교](results/edgellm_single_token_verified_20261013/matrix/summary.json), [300건 응답·경로 정답·토큰·지연](results/edgellm_single_token_verified_20261013/matrix/all_responses.csv), [프롬프트·문법 전문](results/edgellm_single_token_verified_20261013/prompt_comparison.json), [조건·혼동행렬·최초 EOS 검증 실패 기록](reports/experiments_2026-10-13.md).

## 경로 상태 단어와 코드 비교

같은 50장·승인 정답·모델/엔진·40W·입력 바이트·판정 본문·샘플링·768 이미지 상한·128 생성 상한을 유지하고 출력 헤더·문법·파서만 바꿨다. 단어 출력은 clear / blocked_suspected / unavailable / unknown 중 하나이며 JSON·설명·사람/장비 상태·AI Event는 출력하지 않는다. FP16·AWQ 각각 독립 프로세스 3회, 새 300건 모두 정상 출력됐고 반복 응답은 정밀도별로 같았다. 코드 값은 직전 실측 재사용이며 동시 A/B 재실행은 아니다.

| 조건 | 평균 초 | p95 초 | 최대 초 | 1초 이하 /150 | 경로 일치 /50 | 차단 검출 /6 | 열린 경로 차단 오탐 /40 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 단일 코드 | 0.547 | 0.847 | 0.887 | 150 | 34 | 2 | 8 |
| FP16 상태 단어 | 0.646 | 0.969 | 1.005 | 146 | 8 | 5 | 30 |
| AWQ 단일 코드 | 0.577 | 0.880 | 0.918 | 150 | 38 | 0 | 2 |
| AWQ 상태 단어 | 0.598 | 0.956 | 0.996 | 150 | 33 | 3 | 10 |

평균 지연은 FP16 약 18.0%·AWQ 약 3.8% 늘었다. 입력은 901.52→892.52토큰으로 9개 줄었지만 평균 생성 토큰은 EOS 포함 FP16 2→4.34·AWQ 2→2.96으로 늘었다. 단어 내용 토큰 평균은 3.34·1.96이며 1토큰으로 강제 집계하지 않는다. 단어 출력의 single_token_verified=false는 내용이 여러 토큰임을 뜻하며 형식 실패는 classification_success로 따로 확인한다.

FP16은 차단 의심을 더 찾았으나 열린 경로 40장 중 30장을 차단·7장을 unknown으로 답했다. AWQ도 차단 검출 3/6과 함께 열림 오탐 10/40이 발생했다. 두 조건 모두 정답 unknown/unavailable 네 장을 맞히지 못했다. **표현 교체만으로 품질 개선은 없어 미채택이며 기본 네 상태 FP16 JSON은 유지한다.** RAG·전체 상태·AI Event가 빠져 최종 1초 조건의 완료도 아니다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python evaluation/run_edgellm_experiment.py \
  --output-root results/edgellm_path_word_new/matrix \
  --passes 3 --comparison path_word --path-assessment visible_scene \
  --prompt-variant original --omit-visibility \
  --image-manifest data/evaluation50/manifest.json \
  --annotations data/evaluation50/annotations_draft.json \
  --baseline-root results/edgellm_single_token_verified_20261013/matrix
```

단일 이미지는 scripts/test_edgellm.py --output-format path_word --omit-visibility --path-assessment visible_scene을 사용한다. 정밀도·체크포인트·토큰 상한은 기존과 같고 JSON 전용 옵션은 지정하지 않는다. 새 결과 폴더를 사용한다.
[단어/코드 최종 비교](results/edgellm_path_word_20261013/matrix/summary.json), [300건 단어 응답·경로 정답·토큰·지연](results/edgellm_path_word_20261013/matrix/all_responses.csv), [실제 프롬프트와 문법](results/edgellm_path_word_20261013/prompt_comparison.json), [상세 조건·혼동행렬·검증](reports/experiments_2026-10-13.md).

## 최신 경로 판정 문구 단독 수정 비교

직전 상태 단어 출력과 같은 50장·승인 정답·모델/엔진·40W·이미지·샘플링·생성/이미지 상한·출력 헤더·문법·파서·사람/장비 정의를 유지하고 path 본문만 path_only_v1으로 바꿨다. 새 300건 모두 정상 출력됐고 반복 응답은 정밀도별로 같았다. 원본은 직전 상태 단어 실측 재사용이며 단일 코드 비교나 동시 A/B 재실행이 아니다.

| 조건 | 평균 초 | p95 초 | 최대 초 | 1초 이하 /150 |
| --- | --- | --- | --- | --- |
| FP16 원본 상태 단어 | 0.646 | 0.969 | 1.005 | 146 |
| FP16 경로 문구 수정 | 0.626 | 0.911 | 1.026 | 144 |
| AWQ 원본 상태 단어 | 0.598 | 0.956 | 0.996 | 150 |
| AWQ 경로 문구 수정 | 0.639 | 0.974 | 1.013 | 145 |

| 조건 | 경로 일치 /50 | 차단 검출 /6 | 열린 경로 차단 오탐 /40 | 열린 경로 unknown /40 |
| --- | --- | --- | --- | --- |
| FP16 원본→수정 | 8→8 | 5→5 | 30→16 | 7→22 |
| AWQ 원본→수정 | 33→17 | 3→5 | 10→25 | 0→2 |

FP16은 오탐 감소가 실제 열림 인식 개선이 아니라 unknown 증가를 동반했고, 열린 정답의 clear 일치는 3→2장이다. AWQ는 차단을 두 장 더 찾았지만 오탐이 크게 늘고 열린 정답 30번을 unavailable로 답했다. 입력은 892.52→933.52토큰, 평균 생성은 EOS 포함 FP16 4.34→3.38·AWQ 2.96→4.00이다.

**path_only_v1은 미채택 비교 옵션이며 기본 original·네 상태 FP16 JSON을 유지한다.** 평균 감소만으로 속도 개선을 확정하지 않고 최대·초과 건수를 함께 본다. 이번 수정도 경로 품질과 RAG 포함 전체 1초 요구사항을 충족하지 못했다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python evaluation/run_edgellm_experiment.py \
  --output-root results/edgellm_path_prompt_revision_new/matrix \
  --passes 3 --comparison path_word --path-assessment visible_scene \
  --prompt-variant path_only_v1 --omit-visibility \
  --image-manifest data/evaluation50/manifest.json \
  --annotations data/evaluation50/annotations_draft.json \
  --baseline-root results/edgellm_path_word_20261013/matrix
```

단일 이미지도 scripts/test_edgellm.py --output-format path_word --prompt-variant path_only_v1 --omit-visibility --path-assessment visible_scene을 사용한다. 나머지 정밀도·체크포인트·상한은 기존과 같고 새 결과 폴더를 사용한다. 이 버전은 다른 출력 형식에 적용하지 않는다.
[최종 수정 비교](results/edgellm_path_prompt_v1_20261013/matrix/summary.json), [300건 수정 응답·정답·토큰·지연](results/edgellm_path_prompt_v1_20261013/matrix/all_responses.csv), [수정 전후 프롬프트 전문](results/edgellm_path_prompt_v1_20261013/prompt_comparison.json), [상세 조건·혼동행렬·검증](reports/experiments_2026-10-13.md).

## 오류 사례의 장면 설명 진단

3·4·20·32·42번을 직접 보고 기존 FP16/AWQ 엔진에 물체·바닥·가림을 설명하게 했다. 전체 설명 10건과 바닥 한 문장 10건을 분리 저장했다. AWQ 전체 설명은 5건 모두 JSON을 길게 생성해 128토큰에서 잘렸지만 한 문장 질문은 모두 정상 종료했다. 정상 종료는 내용 정답을 뜻하지 않는다.

FP16은 3·42번에서 가리는 물체가 없다고 설명했고, AWQ는 3번에서 선반 위 적재물을 바닥과 잘못 연결했다. 4번 포크리프트나 42번 AWQ 적재물은 설명할 수 있어도 경로 판단이 맞는 것은 아니다. 20·32번은 빈 바닥과 중후경/측면 물체 구분, 평가 범위의 해석 문제가 남는다. 인식·공간 관계·판정 기준의 복합 문제이며 정답/운영 기본값은 변경하지 않았다.

이 진단은 --output-format scene_description --image-numbers 3 4 20 32 42로 선택한다. --image-manifest가 필요하며 --diagnostic-question floor는 바닥 한 문장, overview/생략은 전체 설명이다. JSON 제약·--omit-visibility·경로 수정 버전은 넣지 않는다. 설치 변경 없이 기존 가상환경/엔진으로 실행하며 [상세 조건·명령·20건 진단](reports/experiments_2026-10-13.md), [수동 사진 대조](results/edgellm_floor_diagnosis_20261013/manual_review.json)에 기록했다. 자유 설명 평균 FP16 1.510·AWQ 1.275초는 바닥 질문의 시간이며 기존 상태 출력이나 RAG 포함 1초 성능이 아니다.

## 최신 경로 하단 중심 문장 추가 비교

직전 path_only_v1 전문에 하단 50%를 중심으로 보고 상단은 물체 식별/공간 연결의 보조 정보로 사용하라는 한 문장만 추가했다. 같은 50장·정답·기존 FP16/AWQ 엔진·40W·768/128 상한·샘플링·경로 상태 단어 출력/문법/파서를 유지했다. 원본 이미지를 자르지 않았고 사람·장비 정의도 유지했다. 정밀도별 3회, 총 300건 모두 정상 출력됐고 반복 응답은 같았다. 수정 전은 직전 경로 문구 수정 실측 재사용이며 동시 A/B 재실행은 아니다.

| 조건 | 경로 일치 /50 | 차단 검출 /6 | 차단→clear /6 | 차단→미판정 /6 | 열림 차단 오탐 /40 | 열림 unknown /40 | 열림 unavailable /40 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 전→후 | 8→7 | 5→3 | 0→0 | 1→3 | 16→1 | 22→36 | 0→0 |
| AWQ 전→후 | 17→14 | 5→4 | 1→1 | 0→1 | 25→22 | 2→3 | 1→5 |

FP16 미판정은 unknown, AWQ의 새 차단 미판정은 3번 unavailable이다. FP16 전체 unknown이 24→42장으로 늘어 오탐 감소를 열린 경로 인식 개선으로 보지 않는다. AWQ의 42번 차단→clear 누락도 남았다. 평균 FP16 0.626→0.580초·AWQ 0.639→0.641초, 최대 1.026→1.040초·1.013→1.021초이며 새 1초 초과는 정밀도별 3/150건이다. 지연은 이미지 입력+경로 추론/검증이며 AI Event·RAG·IPC는 제외한다.

path_lower50_v1은 미채택 비교 옵션으로 보존하고 기본 original·네 상태 FP16 JSON을 유지한다. [전체 전후 프롬프트](results/edgellm_path_lower50_20261013/prompt_comparison.json), [실측 비교](results/edgellm_path_lower50_20261013/matrix/summary.json), [300건 응답·정답·지연](results/edgellm_path_lower50_20261013/matrix/all_responses.csv), [검증·변경 사례](results/edgellm_path_lower50_20261013/verification.json)에 저장했다. 상세 실행 명령과 p95·혼동행렬은 [실험 기록](reports/experiments_2026-10-13.md)을 참조한다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python evaluation/run_edgellm_experiment.py \
  --output-root results/edgellm_path_lower50_new/matrix \
  --passes 3 --comparison path_word --path-assessment visible_scene \
  --prompt-variant path_lower50_v1 --omit-visibility \
  --image-manifest data/evaluation50/manifest.json \
  --annotations data/evaluation50/annotations_draft.json \
  --baseline-root results/edgellm_path_prompt_v1_20261013/matrix
```

## 최신 경로 보조 정의 제거 비교

원본 경로 상태 단어 프롬프트 original에서 사람·장비 정의 두 줄만 제거한 path_no_aux_v1을 같은 50장·정답·FP16/AWQ·40W·이미지/샘플링/상한 조건으로 비교했다. 출력 헤더·경로 본문·문법·파서는 그대로이며 하단 50% 문구·크롭·RAG·설명은 없다. 정밀도별 독립 세 회차 총 300건 모두 정상 출력됐고 반복 응답은 같았다. 수정 전은 원본 경로 단어 과거 실측 재사용이다.

| 조건 | 경로 일치 /50 | 차단 검출 /6 | 차단→clear 누락 /6 | 열린 경로 차단 오탐 /40 |
| --- | --- | --- | --- | --- |
| FP16 원본→제거 | 8→35 | 5→4 | 0→2 | 30→9 |
| AWQ 원본→제거 | 33→43 | 3→3 | 3→3 | 10→0 |

FP16 새 누락은 42·45번, AWQ 기존 누락은 4·42·45번이다. 새 두 조건 모두 unknown/unavailable을 한 번도 출력하지 않았고 그 정답 네 장도 모두 틀렸다. 열린 경로 정확도가 높아졌어도 차단/판단 불가 처리가 해결된 것은 아니다. 운영 기본 original·네 상태 FP16 JSON은 유지하고 경로 단독 후속 비교 후보로만 보존한다.

평균 FP16 0.646→0.570초·AWQ 0.598→0.555초, p95 0.969→0.867초·0.956→0.885초, 최대 1.005→0.995초·0.996→0.955초다. 새 300건 모두 1초 이내지만 사람/장비 상태·AI Event·RAG·IPC·모델 준비·저장은 제외한다. 평균 입력 90토큰 감소와 출력 상태/생성량 변화가 함께 있어 순수 입력 축약 효과나 전체 1초 보장으로 해석하지 않는다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python evaluation/run_edgellm_experiment.py \
  --output-root results/edgellm_path_no_aux_new/matrix \
  --passes 3 --comparison path_word --path-assessment visible_scene \
  --prompt-variant path_no_aux_v1 --omit-visibility \
  --image-manifest data/evaluation50/manifest.json \
  --annotations data/evaluation50/annotations_draft.json \
  --baseline-root results/edgellm_path_word_20261013/matrix
```

단일 이미지는 scripts/test_edgellm.py에 --image·--output-format path_word --prompt-variant path_no_aux_v1 --omit-visibility --path-assessment visible_scene을 사용하고 기존 정밀도/체크포인트/상한을 유지한다. JSON 전용 옵션은 넣지 않고 새 결과 폴더를 쓴다. [전후 전문](results/edgellm_path_no_aux_20261013/prompt_comparison.json), [실측 비교](results/edgellm_path_no_aux_20261013/matrix/summary.json), [300건 응답·정답·지연](results/edgellm_path_no_aux_20261013/matrix/all_responses.csv), [검증·변경 사례](results/edgellm_path_no_aux_20261013/verification.json), [상세 기록](reports/experiments_2026-10-13.md)에 저장했다.

## 파일 역할과 문서 찾기

| 위치 | 역할 |
| --- | --- |
| `src/semantic.py` | 공통 판정 정의·생성 스키마·엄격 파서·개발용 이벤트 변환 |
| `scripts/test_edgellm.py` | 현재 Edge-LLM 단일·Batch·반복 추론과 JSON/CSV 저장 |
| `evaluation/run_edgellm_experiment.py` | 출력/정밀도 비교·반복 집계·별도 GPU 추적 |
| `evaluation/evaluate_results.py` | 추론과 분리한 개발용 정답 채점 |
| `evaluation/test_semantic.py` | 파서·이벤트·출력·채점 회귀 테스트 |
| `data/` | 이미지·선정 목록·개발용 주석 |
| `models/ / .cache/` | 체크포인트·엔진·캐시. Git 제외, [모델 재생성](#모델-재생성-git-제외-폴더) 참고 |
| `results/` | 수정하지 않는 원본 실측·로그·채점·코드 스냅샷 |
| `reports/` | 날짜별 실험 기록·과거 환경 안내·기존 Word 보고서 |
| `tools/ / jetson_screenshots/` | 기존 작업 도구·스크린샷. 그대로 보존 |

과거 PyTorch/GGUF 코드와 실행 안내는 [재설치 전 참고](reports/legacy_setup.md)에 있다.
코드가 남아 있어도 예전 가상환경·모델 캐시가 JetPack 7.2에 복원·검증됐다는 뜻은 아니다.
실험일별 문서는 [기록 목록](reports/README.md)에서 찾는다.
Word 보고서는 기존 9월 21일 파일을 보존했으며 이번에는 편집하지 않았다. 최신 Word 보고서는 별도로 작성한다.
작업지시서의 19~20장 구조·한글 주석 규칙은 유지하고, 이후 합의한 상시 동작·매 호출 RAG·1초 조건은 이 문서의 요구사항 절에서 구분한다.

## 남은 작업

50장 확대 후보는 [이미지 구성·미리보기](data/evaluation50/README.md)에 준비했다. 기존 11장+신규 39장이고 3번 얼굴 블러는 허용, 기존 12번 넓은 영역 블러는 제외한다. [50장 개발용 정답 검토](data/evaluation50/review_draft.md)는 사용자 확인을 반영했다. 20·25·26·31·32·34번 경로는 clear로 채택했고 20·31번은 경계 사례로 기록했다. 원본·장비/경로 수정본·시야 생략본을 각각 세 조건에서 3회씩 450건 추론·채점했고, 단일 경로 코드·상태 단어·경로 문구 단독 수정도 FP16/AWQ 각각 300건 완료했다. 원본 기본값은 유지하고 후속 비교는 실험 옵션이다. 실행법과 원본은 해당 이미지 안내에 연결했다.

1. 50장 결과의 장비 누락·오탐과 경로 clear 편향·차단 의심/확인 불가 구분을 개선한다. 실제 카메라 평가와 개발용 사례를 구분한다.
2. 단일 경로 출력으로 확인한 속도 하한을 바탕으로 사람·장비·경로를 한 번의 호출에서 복원할 출력 방식을 비교한다. 장비 누락·미판정을 줄이고 평균뿐 아니라 p95·최대·1초 초과 건수를 함께 본다.
3. 이미지·텍스트·JSON 스토리지 RAG와 매 호출 검색을 구현하고, 참고 이미지 전달 비용까지 측정한다.
4. IPC 영상 수신·최신 프레임 처리·외부 AI Event 인터페이스를 연동한 뒤 전체 1초 조건과 장시간 안정성을 검증한다.

위 항목은 미완료 계획이며 구현·검증 완료로 표시하지 않는다.
