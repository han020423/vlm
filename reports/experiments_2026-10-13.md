# 2026-10-13: 상태 코드 비교와 영상상 이동경로 판단

실험일: 2026-10-13. 젯슨 `/home/hana/Desktop/vlm`에서 실제 GPU 추론을 수행했다.
앞부분은 경로를 unknown으로 제한했던 첫 출력 축약 비교 기록이다.
이후 사용자 요청에 따라 경로 판단을 활성화한 후속 비교는 문서 마지막 절에 구분한다.
장비 판정 정의 개선·RAG·IPC/ACS·Word 보고서 작성은 수행하지 않았다.

## 결론

`p=present;e=present;v=clear;r=unknown`의 필드 표시를 유지하면서 상태만 한 글자로 줄인
`keyed_codes`를 구현하고, JSON·기존 필드+단어와 FP16/AWQ 각각 비교했다.
출력 토큰과 평균 지연은 줄었지만, **두 정밀도 모두 사람 상태가 전부 unknown으로 바뀌었다.**
AWQ는 평균 0.901초지만 p95 1.195초이고 9/33건이 1초를 초과했다. RAG도 포함하지 않았다.
따라서 코드 출력은 채택하지 않으며 기본 FP16+JSON을 유지한다. AWQ+필드+단어는 후속 후보로만 보존한다.
실험 옵션은 재현용으로 남겼으며 자동 기본값 변경이나 모델 재양자화는 하지 않았다.

## 변경 파일

기존 폴더·실행 경로를 유지하고 다음 5개 Python 파일만 수정했다. 별도 실행기·새 추상화는 추가하지 않았다.

| 파일 | 변경과 역할 |
| --- | --- |
| [src/semantic.py](../src/semantic.py) | 기존 코드표를 재사용하는 프롬프트와 엄격 코드 파서. 원래 네 상태와 내부 이벤트로 변환 |
| [scripts/test_edgellm.py](../scripts/test_edgellm.py) | `--output-format keyed_codes`, 기존 스키마와 동등한 허용 상태 코드 문법 |
| [evaluation/evaluate_results.py](../evaluation/evaluate_results.py) | 코드 응답을 기존 채점 경로로 연결. 정답과 채점 규칙은 변경하지 않음 |
| [evaluation/run_edgellm_experiment.py](../evaluation/run_edgellm_experiment.py) | `--comparison keyed_codes`로 아래 6조건 비교. 기존 옵션 유지 |
| [evaluation/test_semantic.py](../evaluation/test_semantic.py) | 코드 조합·잘못된 출력 거부·정의 동일성·원래 JSON과 이벤트/채점 동등성 회귀 검사 |

추가 설치 없이 기존 `.venv-edgellm`을 사용했다. PC·젯슨 모두 회귀 82개 중 63개 통과, PyTorch 의존 19개 생략.
젯슨 `pip check` 통과. 모델·가중치·보정 데이터·시스템 패키지·전력모드는 변경하지 않았다.
메인 README와 기록 목록에는 최신 결론을 반영했다. 이전 날짜 문서·원본 결과·Word는 보존했다.

## 실제 입력과 출력

입력은 [대표 이미지 목록](../data/representative_images.json)의 같은 JPEG 12장이다.
각 파일을 읽어 `data:image/jpeg;base64,...`로 구성하고, **이미지 한 장 + 공통 텍스트 프롬프트**를 사용자 메시지로 전달했다.
정답 주석·객체탐지 결과·RAG 참고 이미지/텍스트는 입력하지 않았다.
이미지 SHA-256은 각 요청에 기록했다. 모든 조건·회차에서 같은 파일 해시를 확인했다.

출력 형식 안내만 변경했고 아래 판정 정의는 동일하게 유지했다. 코드 출력의 전체 실제 프롬프트:

```text
Observe this warehouse image. Return ONLY four key=code pairs separated by semicolons, in order: p=people; e=equipment; v=visibility; r=path. Use uppercase state codes. people: N=not_observed, P=present, U=unknown. equipment: N=not_observed, P=present, U=unknown. visibility: C=clear, L=limited, U=unknown. path: C=clear, B=blocked_suspected, X=unavailable, U=unknown. No spaces, JSON, arrays, reason or explanation. Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.
people: present if a person is clearly visible; not_observed if none is seen in readable regions; unknown if important regions cannot be assessed.
equipment: present if transport equipment (pallet jack, forklift, AMR, cart or other transport vehicle) is visible; not_observed if none is seen in readable regions; unknown if its presence cannot be assessed. Fixed racks/machines, boxes and pallets alone are not transport equipment.
visibility: limited if blur, darkness or haze restricts main object identification; otherwise clear or unknown. No driving view or path region is provided: path must be unknown.
```

| 필드 | 코드 해독 |
| --- | --- |
| p: people | P=present, N=not_observed, U=unknown |
| e: equipment | P=present, N=not_observed, U=unknown |
| v: visibility | C=clear, L=limited, U=unknown |
| r: path | C=clear, B=blocked_suspected, X=unavailable, U=unknown |

이번에는 실제 이동경로 영역 정보가 없으므로 `--forward-view`를 사용하지 않았고 `r=U`만 허용했다.
실제 생성 문법: `p=(N|P|U);e=(N|P|U);v=(C|L|U);r=(U)`.
이는 출력 순서·허용값만 제한한다. 이미지별 정답을 강제하지 않으며 내용의 정확성도 보장하지 않는다.

예를 들어 1번의 실제 응답 `p=U;e=P;v=C;r=U`는 프로그램에서 다음 네 상태로 변환했다.
이후 기존 검증·내부 AI Event 변환을 적용하고 전체 결과는 `predictions.json`에 저장했다.

```json
{"people":"unknown","equipment":"present","visibility":"clear","path":"unknown"}
```

`unknown`을 `not_observed`나 정상 상태로 바꾸지 않았다. 코드가 유효해도 사람 판단은 미판정으로 남는다.
오늘 관찰은 코드 출력 지시가 실제 판정도 바꾼다는 증거다. 단순한 무손실 문자열 압축 효과로 해석할 수 없다.
사람 unknown 편향의 내부 원인은 이번 비교만으로 확정하지 않았다.

## 실행 환경과 동일 조건

| 항목 | 실제 설정·확인 값 |
| --- | --- |
| 하드웨어·전력 | Jetson Orin NX 16GB / 40W mode 4, 변경 없음 |
| OS·플랫폼 | Ubuntu 24.04.4 / L4T 39.2.0 / JetPack 7.2-b187 |
| GPU 소프트웨어 | CUDA Toolkit 패키지 13.2.1-1, nvcc 13.2.78 / cuDNN 9.20.0.46-1 / TensorRT 10.16.2.10 |
| Python·런타임 | Python 3.12.3 / TensorRT Edge-LLM 0.11.0 |
| 모델 | Qwen/Qwen3-VL-2B-Instruct |
| 고정 리비전 | 89644892e4d85e24eaac8bacfd4f463576704203 |
| FP16 엔진 | `models/edgellm/engines/model-7234b3fea1530b7c/i4096-b1-kv4096-none-378ad9985239` |
| AWQ 엔진 | `models/edgellm/engines/model-cb63a489dcabea2b/i4096-b1-kv4096-none-1ee38fccf406` |
| AWQ 체크포인트 | `models/qwen3vl2b_int4_awq_128`. 기존 W4A16 AWQ group 128, 이미지부·KV 등 FP16 |
| 엔진·입력 상한 | batch 1 / 입력 4096 / KV 4096 / 이미지 토큰 상한 768 |
| 생성 | 출력 상한 128 / temperature 0 / top_k -1 / seed 0 / reuse_context=false |
| 범위 | RAG 없음 / forward_view=false / 경로 unknown |

각 조건을 독립 프로세스로 3회 실행했고 프로세스 하나에서 모델을 한 번 준비한 뒤 고유 이미지 12장을 순서대로 입력했다.
총 **6조건 × 3회 × 12장 = 216요청**이다. 회차마다 조건 시작 순서를 회전했다.
같은 이미지 반복을 인코더 캐시로 건너뛰는 요청은 0건이었다. 동일 정밀도에서는 동일 기존 엔진을 재사용했다.
요약의 정의·이미지 해시·측정 중 핵심 소스 해시·정밀도별 엔진·회차별 응답 동일성 검사 모두 통과했다.
핵심 소스 해시 검사는 추론 스크립트·semantic·채점기 3개에 대한 검사다.

주 지연은 대표 11장 × 3회 = 조건당 33건이다. 12번 블러 스트레스는 별도 원본에 남기고 주 집계에서 제외했다.
채점은 회차당 사람 9 + 장비 11 + 시야 11 = **31개 상태**다. 사람 정답 unknown인 6·7번은 점수에서 제외한다.
경로는 미주석 또는 조건부 항목이라 주 점수에 포함하지 않는다. 11장을 반복한 개발용 비교이지 33장 독립 표본이나 최종 현장 정확도가 아니다.

지연에 이미지 읽기·base64 입력 구성·요청 준비·네이티브 GPU 추론·응답 파싱·내부 이벤트 변환을 포함했다.
모델/엔진 준비·결과 파일 저장·RAG·IPC 영상 전달·ACS 연동은 제외했다.
첫 요청의 `warmup=true`는 구분용 표시이며 그 요청의 문법 컴파일 비용도 주 지연에 포함했다. 별도 워밍업으로 빼지 않았다.
이번에는 Nsight 추적을 실행하지 않았다. 이전 날짜의 GPU 세부 시간을 오늘 값으로 사용하지 않았다.

## 종합 실측

| 조건 | 평균 초 | p95 초 | 최대 초 | 1초 이하 / 33 | 일치 / 오류 / 미판정 | 평균 생성 토큰 |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 JSON | 1.465 | 1.766 | 1.768 | 0 | 26 / 5 / 0 | 22.73 |
| FP16 필드+단어 | 1.268 | 1.594 | 1.598 | 0 | 21 / 10 / 0 | 18.09 |
| FP16 필드+코드 | 1.071 | 1.347 | 1.348 | 12 | 16 / 6 / 9 | 13.18 |
| AWQ JSON | 1.110 | 1.436 | 1.438 | 12 | 20 / 6 / 5 | 22.18 |
| AWQ 필드+단어 | 1.000 | 1.326 | 1.327 | 15 | 25 / 5 / 1 | 17.73 |
| AWQ 필드+코드 | 0.901 | 1.195 | 1.196 | 24 | 13 / 8 / 10 | 13.09 |

점수는 회차당 31개 기준이며 세 회차 응답·점수는 동일했다. 모든 조건의 형식/파이프라인 성공은 36/36이다.
**형식 성공과 인식 성공은 다르다.** AWQ 필드+단어 평균은 반올림 전 1.000345799초로 1초보다 크다.
10월 12일의 0.995초를 오늘 값으로 대체 사용하지 않았다. 이전 기록은 해당 날짜 문서에 유지했다.
코드화로 기존 필드+단어 대비 평균 지연은 FP16 약 15.5%, AWQ 약 9.9% 줄었다.
입력 토큰 평균은 JSON 801.64, 필드+단어 811.64, 필드+코드 877.64다.
코드 범례 때문에 입력은 늘었지만 실제 생성은 짧아졌다. 순수 decode 절감량은 별도 GPU 추적 없이는 확정하지 않는다.

### 항목별 채점

각 칸은 일치 / 오류 / 미판정이다.

| 조건 | 사람 / 9 | 운반장비 / 11 | 시야 / 11 |
| --- | --- | --- | --- |
| FP16 JSON | 8 / 1 / 0 | 9 / 2 / 0 | 9 / 2 / 0 |
| FP16 필드+단어 | 9 / 0 / 0 | 7 / 4 / 0 | 5 / 6 / 0 |
| FP16 필드+코드 | 0 / 0 / 9 | 9 / 2 / 0 | 7 / 4 / 0 |
| AWQ JSON | 4 / 1 / 4 | 8 / 2 / 1 | 8 / 3 / 0 |
| AWQ 필드+단어 | 9 / 0 / 0 | 7 / 3 / 1 | 9 / 2 / 0 |
| AWQ 필드+코드 | 0 / 0 / 9 | 6 / 4 / 1 | 7 / 4 / 0 |

FP16 코드는 8·9번에서 장비 오탐, 3·6·8·9번에서 시야 오류가 있었다.
AWQ 코드는 3·8·9·10번에서 장비 오탐, 11번 장비 미판정, 3·6·7·8번 시야 오류가 있었다.
두 코드 조건 모두 6·7번의 사람 unknown은 참고 주석과 같았지만 채점 가능한 다른 9개 사람 상태도 unknown으로 출력했다.
AWQ 코드에서 1초를 초과한 대표 이미지는 3·10·11번으로 세 회차 합계 9건이다.

### 코드 출력 원문: 첫 회차 12장

세 회차의 응답은 같았으며 아래는 실제 원본이다. 12번은 주 집계 제외 스트레스 입력이다.

| 이미지 번호 | FP16 코드 응답 | AWQ 코드 응답 |
| --- | --- | --- |
| 01 | `p=U;e=P;v=C;r=U` | `p=U;e=P;v=C;r=U` |
| 02 | `p=U;e=P;v=C;r=U` | `p=U;e=P;v=C;r=U` |
| 03 | `p=U;e=N;v=L;r=U` | `p=U;e=P;v=L;r=U` |
| 04 | `p=U;e=P;v=C;r=U` | `p=U;e=P;v=C;r=U` |
| 05 | `p=U;e=P;v=C;r=U` | `p=U;e=P;v=C;r=U` |
| 06 | `p=U;e=P;v=C;r=U` | `p=U;e=P;v=C;r=U` |
| 07 | `p=U;e=P;v=L;r=U` | `p=U;e=P;v=C;r=U` |
| 08 | `p=U;e=P;v=L;r=U` | `p=U;e=P;v=L;r=U` |
| 09 | `p=U;e=P;v=L;r=U` | `p=U;e=P;v=C;r=U` |
| 10 | `p=U;e=N;v=C;r=U` | `p=U;e=P;v=C;r=U` |
| 11 | `p=U;e=N;v=L;r=U` | `p=U;e=U;v=L;r=U` |
| 12 | `p=U;e=P;v=L;r=U` | `p=U;e=P;v=L;r=U` |

## 실행·재현 방법

이미 준비된 환경을 사용한다. 코드 옵션은 품질 저하가 확인된 실험용이며 운영 권장값이 아니다.
단일 이미지 경로만 바꾸어 실행할 수 있다. 기존 결과를 보호하도록 매번 새 출력 폴더를 지정한다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python -m unittest evaluation.test_semantic
.venv-edgellm/bin/python scripts/test_edgellm.py \
  --image data/images/03_aihub_person_box_frame_025470.jpg \
  --precision int4_awq --checkpoint models/qwen3vl2b_int4_awq_128 \
  --output-format keyed_codes --profile-stages \
  --output-dir results/edgellm_codes_manual_01
```

`keyed_codes`에는 `--constrain-json --minified-json`을 붙이지 않는다. FP16은 `--precision fp16`로 바꾸고 `--checkpoint`를 생략한다.
동일 6조건 Batch 비교:

```bash
.venv-edgellm/bin/python evaluation/run_edgellm_experiment.py \
  --comparison keyed_codes --phase run --passes 3 \
  --output-root results/edgellm_codes_compare_manual_01
```

오늘 실제 실행도 같은 옵션으로 `results/edgellm_keyed_codes_20261013/matrix`에 저장했다.
각 회차는 `predictions.json / benchmark.csv / review.json`, 전체는 `summary.json / all_responses.csv`에 남는다.
`all_responses.csv`에 216건의 원문·변환 상태 JSON·개별 지연·생성 토큰·성공 여부가 있다.

## 원본 보존과 확인

- [전체 실측 요약](../results/edgellm_keyed_codes_20261013/matrix/summary.json)
- [전체 원문·프로그램 변환·개별 지연](../results/edgellm_keyed_codes_20261013/matrix/all_responses.csv)
- [FP16 코드 첫 회차 입력·프롬프트·결과](../results/edgellm_keyed_codes_20261013/matrix/fp16_keyed_codes_1/predictions.json)
- [AWQ 코드 첫 회차 입력·프롬프트·결과](../results/edgellm_keyed_codes_20261013/matrix/awq_keyed_codes_1/predictions.json)
- [AWQ 코드 오류별 채점](../results/edgellm_keyed_codes_20261013/matrix/awq_keyed_codes_1/review.json)
- [실행 로그](../results/edgellm_keyed_codes_20261013/matrix_run.log)
- [플랫폼·nvcc 확인](../results/edgellm_keyed_codes_20261013/platform_versions.log)

변경 전 5개 Python 파일과 README 2개는 오늘 결과 폴더의 `before_*` 스냅샷으로 보존했다.
젯슨에서 가져온 matrix 76개 파일은 PC와 SHA-256 일치 확인을 마쳤다.
로그의 `nvcc: command not found`는 PATH에 없어서 발생했으며 `/usr/local/cuda/bin/nvcc`로 실제 설치를 확인했다.
환경 점검의 제한 시간 tegrastats 종료는 추론 실패가 아니다. GPU 표본은 짧은 관찰이며 장시간 최대 전력·온도·안정성 측정이 아니다.

## 다음 단계

코드 축약은 보류하고 AWQ+필드+단어를 기준으로 장비 누락·미판정 원인을 별도 비교하는 것이 다음 후보 작업이다.
그때 출력 형식과 입력 해상도를 같이 바꾸지 않고 장비 정의 문구만 바꾸어 품질·지연을 확인한다.
그 후 실제 이동경로 영역 검증, 매 호출 스토리지 RAG, IPC/ACS 통합과 전체 1초 조건 검증이 남는다.
이 항목들은 오늘 구현 완료한 내용이 아니다. 현재 결과를 실제 주행 제어·안전 보장으로 사용하지 않는다.

## 후속 실험: 원래 의미의 영상상 이동경로 막힘 판단

사용자 요청: 경로를 unknown으로 고정하지 말고 원래 의미대로 프롬프트를 수정하여,
같은 이미지·다른 조건 그대로 경로 판단과 속도를 비교한다.
별도 ROI 지정은 필수로 만들지 않았고, 보이는 앞으로 이어지는 이동 공간의 막힘만 평가하도록 했다.
실제 주행 시스템의 계획 경로·물리적 이동 불가·안전성 판단은 추가하지 않았다.

### 실제 경로 프롬프트

기존 사람·운반장비·시야 정의와 출력 형식 안내는 바꾸지 않았다.
이전 `No driving view or path region is provided: path must be unknown.`만 아래 정의로 교체했다.
생성 문법도 경로의 네 상태를 허용하도록 바꿨다. 이는 경로 판단 활성화에 필요한 변경이다.

```text
path: assess whether the visible onward travel space is blocked. blocked_suspected if identifiable people, equipment or cargo visibly obstruct the travel space and no open continuation can be identified; clear if an open onward route is visibly identifiable; unavailable if blur, darkness or occlusion prevents route assessment without enough evidence to identify a blocking object; unknown if no travel space is identifiable or evidence is insufficient. An object beside the route or its presence alone does not imply blockage. Assess visible obstruction only, not physical traversability, safety or a motion command.
```

- `blocked_suspected`: 식별 가능한 사람·장비·적재물이 이동 공간을 가리고 열린 후속 경로가 보이지 않음.
- `clear`: 앞으로 이어지는 열린 경로가 보임. 안전·실제 통과 가능을 뜻하지 않음.
- `unavailable`: 어둠·블러·가림으로 경로를 평가하기 어렵고 차단 물체도 충분히 식별할 수 없음.
- `unknown`: 이동 공간 자체가 식별되지 않거나 증거가 부족함. ROI 미지정만으로 고정하지 않음.

### 코드·재현 조건

기존 4개 Python 파일만 수정했다. 공통 minimal 프롬프트와 세 출력 표현에 `scene_path` 선택을 추가했고,
Edge-LLM CLI에 `--path-assessment visible_scene`을 추가했다. 채점기와 정답 파일은 변경하지 않았다.
`--path-assessment legacy`는 기존 실행 조건을 재현한다. 여기에 `--forward-view`가 없으면 경로가 unknown으로 제한된다.
구형 PyTorch/GGUF 기본 동작과 과거 프롬프트는 유지한다.

단일/Batch Edge-LLM CLI의 현재 기본 경로 모드는 visible_scene이다. 정밀도 FP16·출력 JSON의 기본값은 유지했다.
비교 실행기의 기본 경로 모드는 과거 재현을 위해 legacy이므로 새 비교에는 visible_scene을 명시한다.
현재 대표 사진은 실제 AMR 전방 카메라가 확인된 자료가 아니라 개발용 영상상 이동 공간 평가다.
기존 파서·내부 이벤트의 경로 허용 플래그를 재사용하여 `forward_view=true`가 기록되지만,
`requested_forward_view=false`, `path_assessment=visible_scene`와 `path_context_note`에 실제 요청·한계를 함께 기록한다.
이 플래그를 실제 카메라 검증 완료로 해석하지 않는다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python scripts/test_edgellm.py \
  --image data/images/03_aihub_person_box_frame_025470.jpg \
  --precision fp16 --output-format json --constrain-json --minified-json \
  --path-assessment visible_scene --profile-stages \
  --output-dir results/edgellm_path_single_manual_01

.venv-edgellm/bin/python evaluation/run_edgellm_experiment.py \
  --comparison keyed_codes --path-assessment visible_scene --phase run --passes 3 \
  --baseline-root results/edgellm_keyed_codes_20261013/matrix \
  --output-root results/edgellm_path_compare_manual_01
```

AWQ 단일 실행은 `--precision int4_awq --checkpoint models/qwen3vl2b_int4_awq_128`을 사용한다.
필드+단어는 `--output-format keyed`이며 JSON 전용 두 옵션을 생략한다.
과거 unknown 제한 재현은 `--path-assessment legacy`를 명시하고 `--forward-view`를 생략한다.
실제 후속 저장 경로는 `results/edgellm_path_20261013/matrix`다. 새 출력 폴더를 사용해 기존 실측은 덮어쓰지 않았다.

새 실험은 기존과 같은 6조건 × 12장 × 3회다. Qwen 리비전·FP16/AWQ 체크포인트·기존 엔진·40W mode 4·
이미지 상한 768·출력 상한 128·temperature 0·top_k -1·seed 0·batch 1·컨텍스트 재사용 해제를 유지했다.
모델/패키지 재설치·가중치 재양자화·이미지 변경·RAG·ROI 표시·객체탐지 입력 추가는 하지 않았다.
비교 기준은 앞부분의 같은 날 기존 실측이며 **기존 프롬프트를 이번에 재실행한 결과는 아니다.**
따라서 지연 차이를 완전히 분리된 인과 효과나 현장 보장으로 표현하지 않는다.

회귀 테스트는 PC·젯슨 85개 중 66개 통과, PyTorch 의존 19개 생략. 경로 네 상태의 생성·파싱을 검사했다.
대표 11장 × 3회 지연과 기존 31개 비경로 상태 점수는 이전과 같은 기준을 쓴다.
3번 경로 차단 의심은 기존 조건부 개발 주석으로 따로 비교한다.
나머지 경로는 미주석이며 자동 정답을 만들거나 전체 경로 정확도로 집계하지 않는다.
시야 저하 주석에서 경로 확인 불가 정답을 자동으로 만들지도 않는다.

### 후속 측정 결과

216건 실제 GPU 요청을 완료했다. 조건당 36/36 파이프라인 성공이며, 응답은 세 회차에서 동일했다.
대표 지연은 조건당 33건이다. 아래 이전 값은 같은 날 앞선 unknown 제한 실측이다.

| 조건 | 이전 평균 초 | 경로 활성 평균 초 | 평균 차이 ms | 이전 p95 초 | 활성 p95 초 | 활성 최대 초 | 활성 1초 이하 / 33 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 JSON | 1.465 | 1.537 | +72.3 | 1.766 | 1.861 | 1.866 | 0 |
| FP16 필드+단어 | 1.268 | 1.309 | +41.5 | 1.594 | 1.612 | 1.612 | 0 |
| FP16 필드+코드 | 1.071 | 1.058 | -13.0 | 1.347 | 1.341 | 1.344 | 12 |
| AWQ JSON | 1.110 | 1.137 | +26.5 | 1.436 | 1.483 | 1.487 | 12 |
| AWQ 필드+단어 | 1.000 | 1.027 | +27.0 | 1.326 | 1.367 | 1.371 | 12 |
| AWQ 필드+코드 | 0.901 | 0.908 | +7.6 | 1.195 | 1.197 | 1.206 | 24 |

입력 토큰은 모든 조건에서 이전보다 95개 늘었다. 평균 입력은 JSON 896.64, 필드+단어 906.64, 필드+코드 972.64다.
평균 생성은 FP16 JSON 24.09, FP16 단어 18.73, FP16 코드 12.00,
AWQ JSON 22.09, AWQ 단어 17.64, AWQ 코드 12.09 토큰이다.
입력·생성 토큰 변화와 실행 시점 변동이 함께 있으므로 지연 차이를 경로 계산만의 시간으로 해석하지 않는다.
시간 범위는 앞선 실험과 같다. RAG·IPC/ACS·파일 저장·모델 준비는 제외, 파싱·내부 이벤트 변환은 포함한다.
AWQ 단어는 21/33건, AWQ 코드는 9/33건이 1초 초과다. 전체 1초 목표는 미달이다.

### 경로 응답과 조건부 정답

이전 실험은 전 조건·이미지에서 unknown으로 제한했다. 새 실험에서 3번은 다음과 같이 바뀌었다.

| 조건 | 3번 경로 | 기존 조건부 차단 의심 주석과의 비교 |
| --- | --- | --- |
| FP16 JSON | blocked_suspected, 3/3회 | 일치 3회 |
| FP16 필드+단어 | clear, 3/3회 | 오류 3회: 차단 의심 누락 |
| FP16 필드+코드 | clear, 3/3회 | 오류 3회: 차단 의심 누락 |
| AWQ JSON | clear, 3/3회 | 오류 3회: 차단 의심 누락 |
| AWQ 필드+단어 | clear, 3/3회 | 오류 3회: 차단 의심 누락 |
| AWQ 필드+코드 | clear, 3/3회 | 오류 3회: 차단 의심 누락 |

이것은 **한 이미지의 조건부 개발 주석 비교**다. 3/3회를 독립 이미지 3개의 정확도로 표현하지 않는다.
다른 11장에는 경로 정답이 없으므로 일치·오류를 확정하지 않았다. 경로 확인 불가의 주석 정답도 없다.

아래는 첫 회차의 경로 원문 상태다. 세 회차의 응답은 같았다.
AWQ 3조건은 경로가 모두 같아 한 열로 묶었다. 12번은 블러 스트레스이며 주 지연/점수에서 제외한다.

| 이미지 | FP16 JSON | FP16 필드+단어 | FP16 필드+코드 해독 | AWQ JSON/단어/코드 모두 |
| --- | --- | --- | --- | --- |
| 01 | clear | clear | clear | clear |
| 02 | clear | clear | clear | clear |
| 03 | blocked_suspected | clear | clear | clear |
| 04 | clear | clear | clear | clear |
| 05 | clear | clear | clear | clear |
| 06 | blocked_suspected | clear | clear | clear |
| 07 | blocked_suspected | clear | clear | clear |
| 08 | clear | clear | clear | clear |
| 09 | clear | clear | clear | clear |
| 10 | clear | clear | clear | clear |
| 11 | blocked_suspected | clear | blocked_suspected | clear |
| 12 스트레스 | blocked_suspected | clear | clear | clear |

AWQ 모든 조건과 FP16 단어 조건은 12장 모두 clear다. 적어도 알려진 3번 차단 의심을 놓쳤으므로
이 상태를 정상적인 경로 구분 성공이라고 볼 수 없다. 원인은 이번 비교만으로 확정하지 않았다.
전체 216건에서 unavailable/unknown은 나오지 않았지만 문법·파서는 네 상태 모두 허용한다.
FP16 JSON의 11번·12번 차단 의심은 암부·블러와 실제 차단을 잘 구분했는지 사람이 검토할 항목이다.
미주석 상태에서 이 둘을 경로 오탐으로 확정하거나 시야 라벨로 경로 정답을 대체하지 않는다.

3번 FP16 JSON 실제 전체 원문:

```json
{"people":"present","equipment":"not_observed","visibility":"limited","path":"blocked_suspected"}
```

3번 AWQ 필드+단어 실제 전체 원문:

```text
p=present;e=not_observed;v=limited;r=clear
```

FP16 JSON의 3번은 기존 변환기로 `path_blocked_suspected` 내부 이벤트도 생성했다.
문장 근거는 요청하지 않았으므로 evidence는 null이고 `state_only_no_text_evidence`로 표시된다.
`request_operator_review`는 개발용 제안 데이터이며 ACS 전달이나 제어 명령은 실행하지 않았다.

### 비경로 판단 변화

판정 정의를 바꾸지 않아도 경로 지시 변경으로 다른 필드 응답이 바뀌었다.
점수는 기존과 같은 회차당 31개 상태이며 아래는 일치 / 오류 / 미판정이다.

| 조건 | 이전 합계 | 활성 후 합계 | 활성 사람 / 9 | 활성 장비 / 11 | 활성 시야 / 11 |
| --- | --- | --- | --- | --- | --- |
| FP16 JSON | 26 / 5 / 0 | 26 / 5 / 0 | 8 / 1 / 0 | 9 / 2 / 0 | 9 / 2 / 0 |
| FP16 필드+단어 | 21 / 10 / 0 | 23 / 8 / 0 | 9 / 0 / 0 | 7 / 4 / 0 | 7 / 4 / 0 |
| FP16 필드+코드 | 16 / 6 / 9 | 14 / 8 / 9 | 0 / 0 / 9 | 8 / 3 / 0 | 6 / 5 / 0 |
| AWQ JSON | 20 / 6 / 5 | 21 / 5 / 5 | 4 / 1 / 4 | 8 / 2 / 1 | 9 / 2 / 0 |
| AWQ 필드+단어 | 25 / 5 / 1 | 24 / 4 / 3 | 8 / 0 / 1 | 6 / 3 / 2 | 10 / 1 / 0 |
| AWQ 필드+코드 | 13 / 8 / 10 | 15 / 6 / 10 | 0 / 0 / 9 | 6 / 4 / 1 | 9 / 2 / 0 |

AWQ 필드+단어는 11번 사람과 장비가 이전의 미관찰에서 미판정으로 바뀌었다.
새 경로 프롬프트로 비경로 품질이 모두 유지됐다고 주장하지 않는다.
코드 출력의 사람 9개 전부 미판정 문제는 해결되지 않아 코드 출력 미채택 판단을 유지한다.

### 검증·원본·현재 판단

- [경로 활성 전체 요약·기존 지연 비교](../results/edgellm_path_20261013/matrix/summary.json)
- [216건 원문·변환 상태·개별 지연](../results/edgellm_path_20261013/matrix/all_responses.csv)
- [FP16 JSON 첫 회차](../results/edgellm_path_20261013/matrix/fp16_json_1/predictions.json)
- [FP16 JSON 조건부 경로 채점](../results/edgellm_path_20261013/matrix/fp16_json_1/review.json)
- [AWQ 단어 첫 회차](../results/edgellm_path_20261013/matrix/awq_keyed_1/predictions.json)

변경 전 4개 Python 파일·README 2개·오늘 문서 스냅샷은 후속 결과 폴더의 before_*에 보존했다.
측정 중 5개 핵심 Python 소스 해시·이미지 해시·정밀도별 엔진·회차 응답 동일성 검사를 통과했다.
기존 실측과 모델/엔진/생성 상한·비경로 정의·이미지 순서/해시가 같은지도 6조건 모두 통과했다.
matrix 76개 원본을 PC로 가져와 SHA-256을 검증했다.

완료 후 집계에서 검증 변수 이름이 겹쳐 summary의 전체 동일성 검증 키가 가려진 표시 오류를 수정했다.
집계만 재실행했으며 입력·응답·지연·점수는 변경하지 않았다. 수정 전 요약과 측정 당시 집계기 소스도 보존했다.
sources_before/after는 측정 당시의 소스 동일성 기록이고 이후 집계기의 표시 수정과 구분한다.

현재 Edge-LLM 기본 경로 프롬프트는 사용자가 요청한 영상상 막힘 평가로 수정됐다.
기준 정밀도·출력은 FP16 JSON이며, AWQ 단어와 코드는 경로를 놓쳐 운영용 경로 판단으로 채택하지 않는다.
FP16 JSON도 조건부 1건만 맞춘 것이므로 검증 완료가 아니다.
다음은 기존 이미지 경로 응답의 사용자 검토·개발용 주석 보강과 clear 편향 개선 비교다.
추가 모델 튜닝·RAG·현장 ROI/카메라 검증·IPC/ACS 통합·전체 1초 검증은 여전히 미완료다.


## 50장 사용자 검토 정답 비교

최종 50장에 대해 Qwen3-VL-2B의 세 조건을 GPU에서 3회씩 실행했다. 총 450건 모두 추론·엄격 파싱·내부 이벤트 변환에 성공했다. 그러나 AWQ 두 조건은 경로를 모두 clear로 답했고, FP16 JSON도 장비 누락과 경로 오탐이 남았다. 평균 1초 미만인 AWQ 필드+단어도 전체 요청의 58%가 1초를 넘었으므로 상시 처리 요구사항을 충족하지 않는다.

### 입력과 실행 조건

- 사용자 검토를 반영한 [50장 정답](../data/evaluation50/review_draft.md)을 사용했다. 경로는 clear 40장 / blocked_suspected 6장 / unavailable 2장 / unknown 2장이다. 20·31번은 열림에 가까운 경계 사례다.
- Orin NX 16GB/J4012, JetPack 7.2-b187, CUDA toolkit 13.2.1-1, cuDNN 9.20.0.46-1, TensorRT 10.16.2.10-1+cuda13.2, Python 3.12.3, TensorRT Edge-LLM 0.11.0을 사용했다. 실행 전후 전력 모드는 40W/4로 같았다. 실제 소비 전력을 40W로 측정했다는 뜻은 아니다.
- 모델은 Qwen/Qwen3-VL-2B-Instruct, revision `89644892e4d85e24eaac8bacfd4f463576704203`이다. INT4는 기존 AWQ group 128 체크포인트이며 이번에 재양자화·학습하지 않았다. 시각 인코더·KV 등은 FP16이다.
- 이미지 토큰 상한 768 / 생성 상한 128 / batch 1 / temperature 0 / top_k -1 / seed 0 / reuse_context false를 유지했다. 원본 이미지 바이트와 순서가 세 조건 모두 같다.
- 모델을 한 번 준비한 프로세스에서 50장을 순차 처리하고, 다음 회차는 새 프로세스를 사용했다. 조건 순서는 회차별 회전했고 동일 이미지 캐시 재사용 표시가 450건 모두 false다. 첫 요청도 지연에 포함했다.
- 입력은 한 개 이미지의 base64 image_url과 영어 텍스트 프롬프트다. 탐지 라벨·정답·RAG 참고 자료는 모델 입력에 포함하지 않았다.
- 판정 정의는 같지만 출력 형식 지시는 다르다. JSON 두 조건은 프롬프트 전체도 동일하다. 필드+단어는 출력 안내만 바뀌며 입력 토큰도 평균 10개 증가했다. 완전히 같은 프롬프트라고 표현하지 않는다.
- `forward_view=true`는 기존 파서의 개발용 경로 판단 허용 표시다. 실제 전방 카메라·계획 경로·ROI 검증을 뜻하지 않는다.

재현 명령은 새 결과 폴더를 지정한다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python evaluation/run_edgellm_experiment.py \
  --output-root results/edgellm_eval50_new/matrix \
  --passes 3 --comparison focused --path-assessment visible_scene \
  --image-manifest data/evaluation50/manifest.json \
  --annotations data/evaluation50/annotations_draft.json
```

실제 JSON 프롬프트:

```text
Observe this warehouse image. Return ONLY a JSON object with four string values, keys in order: people, equipment, visibility, path. No arrays, reason, explanation or extra keys. Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.
people: present if a person is clearly visible; not_observed if none is seen in readable regions; unknown if important regions cannot be assessed.
equipment: present if transport equipment (pallet jack, forklift, AMR, cart or other transport vehicle) is visible; not_observed if none is seen in readable regions; unknown if its presence cannot be assessed. Fixed racks/machines, boxes and pallets alone are not transport equipment.
visibility: limited if blur, darkness or haze restricts main object identification; otherwise clear or unknown. path: assess whether the visible onward travel space is blocked. blocked_suspected if identifiable people, equipment or cargo visibly obstruct the travel space and no open continuation can be identified; clear if an open onward route is visibly identifiable; unavailable if blur, darkness or occlusion prevents route assessment without enough evidence to identify a blocking object; unknown if no travel space is identifiable or evidence is insufficient. An object beside the route or its presence alone does not imply blockage. Assess visible obstruction only, not physical traversability, safety or a motion command.
Use minified JSON without spaces.
```

필드+단어 조건은 첫 문단만 다음으로 바꾸고 이후 판정 정의는 그대로 붙였다.

```text
Observe this warehouse image. Return ONLY four key=value pairs separated by semicolons, in order: p=people; e=equipment; v=visibility; r=path. Use the original state words as values. No spaces, JSON, arrays, reason or explanation. Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.
```

생성 문법은 상태 종류·키 순서·구분 형식만 제한했다. 정답을 강제하지 않았고 path의 네 상태도 모두 허용했다. 원본 JSON 또는 `p=...;e=...;v=...;r=...`를 엄격 파싱해 동일한 네 상태 JSON으로 변환하고 기존 내부 이벤트 변환기를 사용했다. 짧은 출력에는 문장 근거가 없어 이벤트 evidence는 null이다. ACS로 데이터를 보내거나 제어 명령을 실행하지 않았다.

### 지연과 반복 안정성

지연은 이미지 읽기·인코딩·요청 준비·네이티브 GPU 추론·파싱·내부 이벤트 변환을 포함한다. 모델/엔진 준비·파일 저장·RAG 검색·IPC/ACS 통신은 제외했다. 모델 준비는 요청 지연과 별도 저장했다. 이번에는 별도 Nsight 추적을 하지 않았으므로 시각 인코더/prefill/decode GPU 시간을 임의 분할하지 않는다.

| 조건 | 평균 초 | 중앙값 초 | p95 초 | 최대 초 | 1초 이하 | 1초 초과 |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 JSON | 1.481 | 1.467 | 1.780 | 1.870 | 0/150 | 150/150 |
| INT4 AWQ JSON | 1.121 | 1.170 | 1.396 | 1.481 | 48/150 | 102/150 |
| INT4 AWQ 필드+단어 | 0.979 | 1.018 | 1.217 | 1.364 | 63/150 | 87/150 |

조건별 150건은 같은 50장을 3회 실행한 값이며 150개 독립 촬영 장면이 아니다. 세 회차의 이미지별 응답은 각 조건에서 모두 같았다. 450건 모두 성공했고, 소스·정답 해시 불변, 공통 설정, 이미지 해시·순서, 정밀도별 엔진 동일성 검사를 통과했다. 완료 결과 49개 파일을 PC로 가져와 SHA-256을 검증했다.

### 네 상태 정답 비교

회차당 50장×4필드=200개 상태의 정확 일치다. 정답 unknown 14개(사람 6 / 장비 6 / 경로 2)도 첫 표의 분모에 포함했다. 현재 상태만 정답이며 초기 검토의 대안을 복수 정답으로 사용하거나 경계 사례를 자동 제외하지 않았다. 성공률 100%는 내용 정답률이 아니다.

| 조건 | 사람 일치 | 장비 일치 | 시야 일치 | 경로 일치 | 4필드 합계 | 4필드 모두 일치한 이미지 |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 JSON | 43/50 | 29/50 | 38/50 | 36/50 | 146/200 (73.0%) | 14/50 |
| INT4 AWQ JSON | 37/50 | 34/50 | 44/50 | 40/50 | 155/200 (77.5%) | 19/50 |
| INT4 AWQ 필드+단어 | 41/50 | 24/50 | 38/50 | 40/50 | 143/200 (71.5%) | 15/50 |

정답이 확정 상태인 186개만 분리한 다음 표는 **일치 / 잘못된 확정 답 / 모델 unknown** 순서다. 형식 실패·파일 해시 불일치는 모두 0이다. unknown을 음성이나 정답으로 복구하지 않았다.

| 조건 | 사람 /44 | 장비 /44 | 시야 /50 | 경로 /48 | 합계 /186 | 정답 unknown 일치 /14 |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 JSON | 41 / 3 / 0 | 29 / 15 / 0 | 38 / 12 / 0 | 36 / 12 / 0 | 144 / 42 / 0 | 2/14 |
| INT4 AWQ JSON | 33 / 3 / 8 | 33 / 9 / 2 | 44 / 6 / 0 | 40 / 8 / 0 | 150 / 26 / 10 | 5/14 |
| INT4 AWQ 필드+단어 | 38 / 3 / 3 | 22 / 17 / 5 | 38 / 12 / 0 | 40 / 8 / 0 | 138 / 40 / 8 | 5/14 |

### 경로 편향과 장비 오류

| 조건 | 열림 40장 정답 | 차단 의심 6장 정답 | 확인 불가 2장 정답 | 불명 2장 정답 |
| --- | --- | --- | --- | --- |
| FP16 JSON | 33/40 | 3/6 | 0/2 | 0/2 |
| INT4 AWQ JSON | 40/40 | 0/6 | 0/2 | 0/2 |
| INT4 AWQ 필드+단어 | 40/40 | 0/6 | 0/2 | 0/2 |

FP16 JSON이 차단 의심을 맞힌 번호는 3·24·46이고 놓친 번호는 4·42·45다. 열림 정답 40장 중 7장을 차단 의심으로 오탐했으며, 확인 불가 11번도 차단 의심으로 오판했다. AWQ 두 조건은 50장 전부 clear여서 경로 일치율 80%가 곧 차단 검출 성능이라는 해석은 잘못이다. 항상 clear인 기준선과 같다.

| 조건 | 장비 있음 30장 인식 | 장비 있음→미관찰 | 장비 있음→unknown | 장비 미관찰 14장→있음 |
| --- | --- | --- | --- | --- |
| FP16 JSON | 15/30 | 15 | 0 | 0 |
| INT4 AWQ JSON | 27/30 | 2 | 1 | 7 |
| INT4 AWQ 필드+단어 | 10/30 | 16 | 4 | 1 |

AWQ JSON은 장비 존재 27/30을 맞혀 이 항목은 FP16보다 좋았지만, 장비 미관찰 14장 중 7장을 있음으로 오탐했다. AWQ 필드+단어는 장비 존재를 10/30만 맞혀 누락·미판정 문제가 크다. 정밀도나 출력 축약이 모든 필드의 품질을 유지한다고 볼 수 없다.

### 실제 원문과 50장별 오류

3번의 정답은 사람 있음 / 장비 미관찰 / 시야 clear / 경로 blocked_suspected다. 아래는 모델 원문으로, 시야 오류를 경로 정답으로 덮지 않는다.

FP16 JSON:

```json
{"people":"present","equipment":"not_observed","visibility":"limited","path":"blocked_suspected"}
```

INT4 AWQ JSON:

```json
{"people":"present","equipment":"present","visibility":"limited","path":"clear"}
```

INT4 AWQ 필드+단어:

```text
p=present;e=not_observed;v=limited;r=clear
```

20·31번 경계 사례와 25·26·32·34번의 수정된 경로 정답은 이번 세 조건 모두 clear로 일치했다. 다만 경로 일치와 별개로 장비·시야 오류가 있는 이미지는 4필드 모두 정답인 이미지로 세지 않았다.

다음은 첫 회차다. 세 회차 응답이 동일하므로 나머지 두 회차의 내용도 같다. 경로 표기 C=clear, B=blocked_suspected, X=unavailable, U=unknown. 오류 필드는 정답과 다른 모든 상태를 나열하며, 정답 unknown에 대한 확정 답도 포함한다. 이는 모델 출력 코드를 바꾼 실험이 아니라 보고서용 표기다.

| 번호 | 경로 정답 | FP16 경로 | AWQ JSON 경로 | AWQ 단어 경로 | FP16 오류 필드 | AWQ JSON 오류 필드 | AWQ 단어 오류 필드 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | C | C | C | C | — | — | — |
| 02 | C | C | C | C | — | — | — |
| 03 | B | B | C | C | 시야 | 장비·시야·경로 | 시야·경로 |
| 04 | B | C | C | C | 경로 | 사람·경로 | 장비·경로 |
| 05 | C | C | C | C | 사람 | 사람 | 장비 |
| 06 | C | B | C | C | 장비·경로 | 시야 | 장비 |
| 07 | C | B | C | C | 사람·장비·경로 | — | 사람·장비 |
| 08 | C | C | C | C | 시야 | — | — |
| 09 | C | C | C | C | — | 사람·장비 | — |
| 10 | U | C | C | C | 경로 | 사람·경로 | 경로 |
| 11 | X | B | C | C | 경로 | 사람·장비·경로 | 사람·장비·경로 |
| 12 | C | C | C | C | — | — | 장비 |
| 13 | C | C | C | C | 장비 | — | 사람·장비 |
| 14 | C | C | C | C | 사람·장비 | 사람 | 사람·장비 |
| 15 | C | B | C | C | 장비·경로 | 장비 | — |
| 16 | C | C | C | C | 사람 | 사람 | 장비 |
| 17 | C | B | C | C | 사람·장비·시야·경로 | 시야 | 사람·장비·시야 |
| 18 | C | C | C | C | — | — | 사람·장비 |
| 19 | C | C | C | C | 시야 | — | 장비 |
| 20 | C | C | C | C | — | 장비 | — |
| 21 | C | B | C | C | 시야·경로 | 장비 | 시야 |
| 22 | C | B | C | C | 시야·경로 | — | — |
| 23 | C | C | C | C | — | — | — |
| 24 | B | B | C | C | 장비·시야 | 경로 | 장비·시야·경로 |
| 25 | C | C | C | C | 장비 | 장비 | 장비·시야 |
| 26 | C | C | C | C | 장비 | 장비 | 장비·시야 |
| 27 | C | C | C | C | 장비 | 사람 | 장비 |
| 28 | C | B | C | C | 시야·경로 | 시야 | 장비·시야 |
| 29 | C | C | C | C | 장비·시야 | 장비·시야 | 장비 |
| 30 | C | C | C | C | 시야 | — | 시야 |
| 31 | C | C | C | C | — | 장비 | — |
| 32 | C | C | C | C | — | — | — |
| 33 | C | C | C | C | 장비 | 사람 | 사람·장비 |
| 34 | C | C | C | C | 장비 | 사람·장비 | 장비 |
| 35 | C | C | C | C | 사람·장비 | 사람·장비 | — |
| 36 | C | C | C | C | — | — | — |
| 37 | C | C | C | C | 장비 | 사람·장비 | 장비 |
| 38 | C | C | C | C | 사람·장비 | 사람 | 사람·장비 |
| 39 | C | C | C | C | 장비 | — | 장비 |
| 40 | C | C | C | C | 장비 | — | 시야 |
| 41 | X | C | C | C | 장비·경로 | 장비·경로 | 장비·경로 |
| 42 | B | C | C | C | 장비·경로 | 경로 | 경로 |
| 43 | C | C | C | C | — | — | — |
| 44 | C | C | C | C | — | 장비 | 장비·시야 |
| 45 | B | C | C | C | 경로 | 경로 | 경로 |
| 46 | B | B | C | C | 시야 | 장비·시야·경로 | 시야·경로 |
| 47 | C | C | C | C | 시야 | — | — |
| 48 | C | C | C | C | — | — | — |
| 49 | C | C | C | C | — | — | 사람 |
| 50 | U | C | C | C | 장비·경로 | 경로 | 장비·시야·경로 |

### 변경 파일과 결론

- `evaluation/run_edgellm_experiment.py`: manifest·승인 정답 선택, 세 조건 비교, 이미지 수에 독립적인 회차 CSV와 네 상태 반복 집계 추가. 기존 12장 기본 실행과 과거 채점 경로는 보존했다.
- `evaluation/evaluate_results.py`: 승인한 expected_states 형식 지원, 전체 목록·해시 검증, 네 상태 혼동행렬과 정답 unknown 분리. 정답은 이 채점 단계에서만 읽는다.
- `evaluation/test_semantic.py`: 승인 차단·다중 경로 상태·미판정·해시 불일치·실패·기존 CLI 기본값을 확인하는 5개 테스트 추가. PC/젯슨 90개 중 71개 통과, PyTorch 의존 19개 건너뜀. 젯슨 pip check도 통과했다.

추론·공통 프롬프트·이벤트 변환 코드와 엔진은 이번에 변경하지 않았다. 기본 FP16 JSON은 비교 기준으로 유지하되 운영용 판정이 검증됐다는 뜻은 아니다. AWQ JSON은 존재 인식과 오탐의 상충, AWQ 필드+단어는 장비 누락과 clear 편향을 먼저 해결해야 한다. 다음 비교는 장비·경로 정의를 분리해 바꾸고 같은 50장으로 검증하는 것이 적절하다. 이 세트는 프롬프트 개발에 반복 사용한 개발 세트이며 독립 현장 평가 정확도가 아니다.

RAG를 제외해도 가장 빠른 조건의 p95가 1.217초다. 매 호출 RAG와 전체 처리 1초 이내 요구사항은 아직 충족하지 않는다. RAG·실제 영상 수신·ACS 연동·현장 안전성·새 환경 일반화 검증은 미완료다. Word 문서는 변경하지 않았다.

원본: [450건 응답과 상태·지연 CSV](../results/edgellm_eval50_20261013/matrix/all_responses.csv), [최종 요약과 조건 검증](../results/edgellm_eval50_20261013/matrix/summary.json), [FP16 첫 회차 채점](../results/edgellm_eval50_20261013/matrix/fp16_json_1/review.json), [AWQ JSON 첫 회차 채점](../results/edgellm_eval50_20261013/matrix/awq_json_1/review.json), [AWQ 단어 첫 회차 채점](../results/edgellm_eval50_20261013/matrix/awq_keyed_1/review.json).


## 장비와 경로 프롬프트 수정 비교

장비·경로 문구만 수정한 equipment_path_v1으로 같은 50장과 세 실행 조건을 3회씩 다시 실행했다. 새 450건 모두 추론·파싱·내부 이벤트 변환에 성공했지만, 4필드 전체 일치는 세 조건 모두 원본보다 낮았다. 장비 누락과 차단 의심 검출이 일부 좋아진 대신 경로 오탐·미판정이 늘었다. 수정본 전체는 채택하지 않고 original 기본값을 유지한다.

### 수정 범위와 비교 조건

- 원본은 직전 [50장 실측](../results/edgellm_eval50_20261013/matrix/summary.json)을 재사용했다. 이번에는 원본을 다시 실행하지 않았으며, 두 실행 시점의 환경 변화까지 제거한 동시 A/B 지연 측정은 아니다.
- 모델·리비전·FP16/INT4 AWQ 체크포인트·정밀도별 엔진·768 이미지 토큰 상한·128 생성 상한·batch 1·temperature 0·top_k -1·seed 0·reuse_context false·출력 문법·파서·이벤트 변환은 유지했다. 실행 전후 40W/4 전력 모드도 같았다.
- 사용자 확인 50장의 바이트·순서·승인 정답을 그대로 사용했다. 새 회차는 새 프로세스로 실행했고 캐시 재사용 표시가 450건 모두 false다. 첫 요청을 지연에 포함했다.
- 사람·시야 정의와 출력 형식 안내는 바꾸지 않았다. 장비와 경로를 동시에 수정한 실험이므로 개별 문구의 효과를 분리해 입증한 것은 아니다. 정답·이미지 번호·탐지 라벨·RAG 자료를 입력하지 않았다.
- 장비는 화면 가장자리·배경·부분 가림을 확인하되 식별 가능한 운반 구조를 요구하도록 했다. 상자·팔레트·바퀴만으로 장비를 추측하지 않게 했다.
- 경로는 빈 전경 바닥만으로 열림을 판단하지 않고 열린 공간의 연속, 전방 가림, 옆의 열린 공간을 구분하도록 했다. 배경의 문·벽만으로 막힘을 정하지 않도록 했고, 판독 불가를 clear로 처리하지 않도록 했다. 실제 주행 가능·안전 판정이나 ROI 요구를 추가하지 않았다.

실행 명령은 새 폴더 이름을 사용한다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python evaluation/run_edgellm_experiment.py \
  --output-root results/edgellm_prompt_revision_new/matrix \
  --passes 3 --comparison focused --path-assessment visible_scene \
  --prompt-variant equipment_path_v1 \
  --image-manifest data/evaluation50/manifest.json \
  --annotations data/evaluation50/annotations_draft.json \
  --baseline-root results/edgellm_eval50_20261013/matrix
```

### 원본 프롬프트 전문

아래는 FP16/INT4 AWQ JSON 조건의 실제 원본이다.

```text
Observe this warehouse image. Return ONLY a JSON object with four string values, keys in order: people, equipment, visibility, path. No arrays, reason, explanation or extra keys. Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.
people: present if a person is clearly visible; not_observed if none is seen in readable regions; unknown if important regions cannot be assessed.
equipment: present if transport equipment (pallet jack, forklift, AMR, cart or other transport vehicle) is visible; not_observed if none is seen in readable regions; unknown if its presence cannot be assessed. Fixed racks/machines, boxes and pallets alone are not transport equipment.
visibility: limited if blur, darkness or haze restricts main object identification; otherwise clear or unknown. path: assess whether the visible onward travel space is blocked. blocked_suspected if identifiable people, equipment or cargo visibly obstruct the travel space and no open continuation can be identified; clear if an open onward route is visibly identifiable; unavailable if blur, darkness or occlusion prevents route assessment without enough evidence to identify a blocking object; unknown if no travel space is identifiable or evidence is insufficient. An object beside the route or its presence alone does not imply blockage. Assess visible obstruction only, not physical traversability, safety or a motion command.
Use minified JSON without spaces.
```

### 수정 프롬프트 전문

아래는 같은 JSON 출력 안내를 유지한 실제 수정본이다.

```text
Observe this warehouse image. Return ONLY a JSON object with four string values, keys in order: people, equipment, visibility, path. No arrays, reason, explanation or extra keys. Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.
people: present if a person is clearly visible; not_observed if none is seen in readable regions; unknown if important regions cannot be assessed.
equipment: inspect the whole image, including edges, background and partly occluded objects, for pallet jacks, forklifts, AMRs, carts or transport vehicles. present requires recognizable transport components: a fork or lifting mast, a jack handle with its base, a vehicle body, or wheels attached to a transport frame. An identifiable partial carrier counts even when loaded or distant. Boxes, pallets, storage containers, fixed racks/machines, a frame or wheels alone are insufficient. not_observed if no identifiable carrier is seen in assessable regions; unknown if a possible carrier cannot be distinguished reliably. Do not invent a carrier beneath cargo.
visibility: limited if blur, darkness or haze restricts main object identification; otherwise clear or unknown. path: judge visible obstruction independently of equipment/people presence and the visibility label. Look beyond empty foreground floor. clear if a visible open travel space continues ahead or beside an object. blocked_suspected if identifiable people, equipment or cargo visibly occlude the onward travel space and no open continuation is visible; a small isolated floor gap is not an open continuation. An object beside an open route does not block it. For an otherwise open floor area, a distant wall, storage face or closed door alone does not establish blockage; do not assume the route must cross it. unavailable if darkness, blur or occlusion prevents route assessment without enough evidence of a blocking object. unknown if no travel space can be identified or evidence is insufficient. Do not turn an unassessable region into clear. Assess visible obstruction only, not physical traversability, safety or a motion command.
Use minified JSON without spaces.
```

필드+단어 조건은 두 버전 모두 첫 문단만 다음 안내를 사용하고, 이후 판정 정의는 각 버전의 JSON 조건과 동일하다.

```text
Observe this warehouse image. Return ONLY four key=value pairs separated by semicolons, in order: p=people; e=equipment; v=visibility; r=path. Use the original state words as values. No spaces, JSON, arrays, reason or explanation. Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.
```

원본·수정본과 각 출력 조건의 전문은 [프롬프트 기록 JSON](../results/edgellm_prompt_v1_20261013/prompt_comparison.json)에도 보존했다. 이 문자열이 실제 9개 predictions.json의 프롬프트와 같은지 검증했다. 생성 문법은 네 상태·키 순서·구분 형식만 제한하며 정답을 강제하지 않는다.

### 지연과 토큰 비교

지연은 이미지 읽기·인코딩·GPU 추론·파싱·내부 이벤트 변환을 포함한다. 모델/엔진 준비·파일 저장·RAG·IPC/ACS는 제외했다. 별도 Nsight GPU 세부 분해는 이번에 실행하지 않았다.

| 조건 | 원본 평균 초 | 수정 평균 초 | 평균 차이 ms | 원본 p95 초 | 수정 p95 초 | 수정 최대 초 | 1초 이하 원본→수정 /150 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 JSON | 1.481 | 1.605 | +123.9 | 1.780 | 1.901 | 2.002 | 0→0 |
| INT4 AWQ JSON | 1.121 | 1.161 | +39.7 | 1.396 | 1.440 | 1.573 | 48→48 |
| INT4 AWQ 필드+단어 | 0.979 | 1.039 | +60.4 | 1.217 | 1.344 | 1.408 | 63→48 |

| 조건 | 평균 입력 토큰 원본→수정 | 평균 생성 토큰 원본→수정 |
| --- | --- | --- |
| FP16 JSON | 912.52→1046.52 | 23.96→25.82 |
| INT4 AWQ JSON | 912.52→1046.52 | 23.42→23.26 |
| INT4 AWQ 필드+단어 | 922.52→1056.52 | 17.64→18.12 |

문구 수정으로 입력 토큰은 평균 134개 늘었다. 이미지 토큰 상한을 늘린 것은 아니다. 실제 응답이 달라져 생성 토큰 수도 바뀌었다. 더 느려졌다는 관측은 확실하지만, 두 문구의 개별 영향이나 GPU 세부 단계별 원인을 이번 동시 변경만으로 단정하지 않는다. 가장 빠른 수정 조건도 평균 1.039초·p95 1.344초이며 RAG 없는 상태에서 전체 1초 조건을 만족하지 않는다.

### 50장 상태 일치 비교

회차당 50장×4필드=200개 상태다. 정답 unknown 14개도 다음 표에 포함하고, 확정 정답 186개는 별도로 집계한다. 세 반복의 응답·점수가 각 조건에서 같았으므로 3배로 합쳐 정확도가 높아진 것처럼 표시하지 않는다.

| 조건 | 사람 /50 원본→수정 | 장비 /50 | 시야 /50 | 경로 /50 | 합계 /200 | 네 필드 모두 일치 /50 |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 JSON | 43→42 | 29→35 | 38→42 | 36→9 | 146→128 | 14→3 |
| INT4 AWQ JSON | 37→31 | 34→33 | 44→42 | 40→35 | 155→141 | 19→16 |
| INT4 AWQ 필드+단어 | 41→39 | 24→17 | 38→35 | 40→21 | 143→112 | 15→6 |

변경하지 않은 사람·시야 정의도 출력은 바뀌었다. 판정 문구를 유지했다는 사실과 해당 필드의 품질이 유지됐다는 주장은 구분한다.

확정 정답만 비교한 수정본의 **일치 / 잘못된 확정 답 / 모델 unknown**이다. 형식 실패·해시 불일치는 모두 0이다. 정답 unknown에 대한 정확 일치는 마지막 열에 별도로 표시한다.

| 조건 | 사람 /44 | 장비 /44 | 시야 /50 | 경로 /48 | 합계 /186 | 정답 unknown 일치 /14 |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 JSON | 40 / 4 / 0 | 34 / 10 / 0 | 42 / 8 / 0 | 9 / 39 / 0 | 125 / 61 / 0 | 3/14 |
| INT4 AWQ JSON | 28 / 5 / 11 | 31 / 5 / 8 | 42 / 8 / 0 | 35 / 11 / 2 | 136 / 29 / 21 | 5/14 |
| INT4 AWQ 필드+단어 | 35 / 2 / 7 | 12 / 11 / 21 | 35 / 15 / 0 | 21 / 18 / 9 | 103 / 46 / 37 | 9/14 |

### 장비 누락과 오탐 비교

| 조건 | 장비 존재 인식 /30 원본→수정 | 존재→미관찰 | 존재→unknown | 미관찰→존재 오탐 /14 | 미관찰→unknown /14 |
| --- | --- | --- | --- | --- | --- |
| FP16 JSON | 15→20 | 15→10 | 0→0 | 0→0 | 0→0 |
| INT4 AWQ JSON | 27→28 | 2→1 | 1→1 | 7→4 | 1→7 |
| INT4 AWQ 필드+단어 | 10→5 | 16→11 | 4→14 | 1→0 | 1→7 |

FP16은 장비 누락이 15→10으로 줄고 장비 미관찰의 오탐은 0으로 유지돼 부분 개선이 있다. AWQ JSON도 존재 인식 27→28, 오탐 7→4로 좋아졌지만 미관찰 정답의 unknown이 1→7로 늘었다. 오탐 감소를 모두 올바른 미관찰 판정의 증가로 해석하면 안 된다. AWQ 필드+단어는 장비 존재 인식이 10→5로 줄고 존재 정답의 unknown은 4→14로 늘었다.

### 경로 검출과 오탐 비교

| 조건 | 차단 의심 검출 /6 원본→수정 | 열림→차단 오탐 /40 | 전체 경로 일치 /50 | 확인 불가 일치 /2 | 불명 일치 /2 |
| --- | --- | --- | --- | --- | --- |
| FP16 JSON | 3→5 | 7→36 | 36→9 | 0→0 | 0→0 |
| INT4 AWQ JSON | 0→3 | 0→6 | 40→35 | 0→0 | 0→0 |
| INT4 AWQ 필드+단어 | 0→4 | 0→13 | 40→21 | 0→0 | 0→0 |

FP16의 차단 검출 5/6은 열린 경로 36/40의 차단 오탐을 동반한다. 차단 검출만 높아진 결과를 경로 개선으로 채택하지 않는다. AWQ 두 조건의 항상 clear 편향은 벗어났지만 오탐·미판정이 늘고 전체 경로 일치가 떨어졌다. unavailable·unknown 정답도 해결되지 않았다.

차단 의심 정답 6장의 실제 출력이다. 세 회차 모두 같다. C=clear / B=blocked_suspected이며 보고서용 표기이지 모델 출력 형식을 바꾼 것이 아니다.

| 번호 | FP16 원본→수정 | AWQ JSON 원본→수정 | AWQ 단어 원본→수정 |
| --- | --- | --- | --- |
| 3 | B→B | C→B | C→B |
| 4 | C→B | C→C | C→C |
| 24 | B→B | C→B | C→B |
| 42 | C→C | C→C | C→C |
| 45 | C→B | C→C | C→B |
| 46 | B→B | C→B | C→B |

### 실제 원문과 변경된 장면

32번은 사용자 확인상 경로 clear다. 아래 FP16 원문은 장비 미관찰·시야 clear를 유지했지만 수정본이 경로를 차단으로 잘못 바꾼 사례다.

원본:

```json
{"people":"not_observed","equipment":"not_observed","visibility":"clear","path":"clear"}
```

수정본:

```json
{"people":"not_observed","equipment":"not_observed","visibility":"clear","path":"blocked_suspected"}
```

50장별 장비·경로 변경을 다음 표에 보존했다. 장비 P=present / N=not_observed / U=unknown. 경로 C=clear / B=blocked_suspected / X=unavailable / U=unknown. 각 칸은 장비,경로의 원본→수정 순서다. 정답과 원문 전체는 별도 CSV/JSON에서 확인한다.

| 번호 | 장비·경로 정답 | FP16 원본→수정 | AWQ JSON 원본→수정 | AWQ 단어 원본→수정 |
| --- | --- | --- | --- | --- |
| 01 | P,C | P,C→P,B | P,C→P,C | P,C→P,C |
| 02 | P,C | P,C→P,B | P,C→P,C | P,C→P,C |
| 03 | N,B | N,B→N,B | P,C→P,B | N,C→U,B |
| 04 | P,B | P,C→P,B | P,C→P,C | N,C→N,C |
| 05 | P,C | P,C→P,B | P,C→P,C | N,C→U,U |
| 06 | P,C | N,B→P,B | P,C→P,C | U,C→U,U |
| 07 | P,C | N,B→P,B | P,C→P,C | N,C→U,B |
| 08 | N,C | N,C→N,B | N,C→U,C | N,C→N,C |
| 09 | N,C | N,C→N,B | P,C→U,U | N,C→N,B |
| 10 | N,U | N,C→N,B | N,C→U,C | N,C→N,C |
| 11 | N,X | N,B→N,B | U,C→U,C | U,C→U,B |
| 12 | P,C | P,C→P,B | P,C→P,C | N,C→N,C |
| 13 | P,C | N,C→P,C | P,C→P,C | U,C→U,U |
| 14 | P,C | N,C→N,B | P,C→P,C | N,C→N,C |
| 15 | U,C | N,B→U,B | N,C→P,C | U,C→U,U |
| 16 | P,C | P,C→P,B | P,C→P,C | N,C→N,C |
| 17 | U,C | N,B→N,B | U,C→U,U | N,C→U,U |
| 18 | P,C | P,C→P,B | P,C→P,C | N,C→U,U |
| 19 | P,C | P,C→P,B | P,C→P,C | N,C→N,C |
| 20 | N,C | N,C→N,B | P,C→P,C | N,C→U,B |
| 21 | N,C | N,B→N,B | P,C→U,C | N,C→U,B |
| 22 | P,C | P,B→P,B | P,C→P,C | P,C→P,C |
| 23 | P,C | P,C→P,B | P,C→P,C | P,C→U,B |
| 24 | P,B | N,B→N,B | P,C→P,B | N,C→N,B |
| 25 | U,C | N,C→N,B | N,C→P,B | N,C→U,U |
| 26 | U,C | N,C→N,B | P,C→P,B | N,C→N,C |
| 27 | P,C | N,C→N,B | P,C→P,B | N,C→U,X |
| 28 | P,C | P,B→P,B | P,C→P,B | N,C→N,B |
| 29 | P,C | N,C→N,C | N,C→N,C | N,C→U,B |
| 30 | N,C | N,C→N,B | N,C→N,C | N,C→N,C |
| 31 | N,C | N,C→N,B | P,C→N,B | N,C→N,B |
| 32 | N,C | N,C→N,B | N,C→N,C | N,C→N,C |
| 33 | P,C | N,C→N,B | P,C→P,C | U,C→U,U |
| 34 | P,C | N,C→N,C | N,C→P,C | N,C→N,C |
| 35 | U,C | N,C→N,B | N,C→U,C | U,C→U,B |
| 36 | N,C | N,C→N,B | N,C→U,B | N,C→N,B |
| 37 | P,C | N,C→N,C | U,C→P,C | N,C→N,C |
| 38 | P,C | N,C→P,B | P,C→U,C | N,C→N,C |
| 39 | P,C | N,C→N,B | P,C→P,C | N,C→U,C |
| 40 | P,C | N,C→N,B | P,C→P,C | P,C→U,U |
| 41 | U,X | N,C→N,B | P,C→P,C | P,C→U,B |
| 42 | P,B | N,C→P,C | P,C→P,C | P,C→P,C |
| 43 | N,C | N,C→N,B | N,C→P,C | N,C→U,B |
| 44 | N,C | N,C→N,B | P,C→P,C | P,C→U,B |
| 45 | P,B | P,C→P,B | P,C→P,C | P,C→U,B |
| 46 | N,B | N,B→N,B | P,C→U,B | N,C→U,B |
| 47 | P,C | P,C→P,B | P,C→P,C | P,C→P,C |
| 48 | P,C | P,C→P,B | P,C→P,C | P,C→U,B |
| 49 | P,C | P,C→P,B | P,C→P,C | P,C→N,C |
| 50 | P,U | N,C→N,B | P,C→P,C | U,C→U,C |

### 검증과 채택 여부

새 결과 49개 파일을 PC로 가져와 SHA-256을 확인했고 450건을 다시 채점해 review.json과 일치함을 검증했다. 실제 지연 평균·p95·1초 이하 건수도 원본 요청에서 재계산해 검증했다. 측정 중 소스·정답 불변, 이미지 해시/순서, 동일 엔진, 동일 생성 문법과 사람·시야·출력 안내, 원본과 동일한 정답·목록 및 반복 수 검사가 모두 통과했다. 원본과 수정본은 각각 조건별 세 회차의 응답이 같았다.

수정 파일은 기존 네 개다. `src/semantic.py`는 원본 보존과 수정 정의 선택, `scripts/test_edgellm.py`는 --prompt-variant와 메타데이터, `evaluation/run_edgellm_experiment.py`는 버전 전달·직전 실측과 조건 비교, `evaluation/test_semantic.py`는 원본 문자열·문법·변경 범위 검증을 담당한다. 별도 폴더/추상화나 모델·엔진·RAG·파서·이벤트 규칙은 추가하지 않았다. PC와 젯슨에서 93개 중 74개 테스트 통과, PyTorch 의존 19개 건너뜀, 젯슨 pip check 통과다.

**equipment_path_v1 전체는 미채택이며 original 기본값을 유지한다.** FP16 장비 문구의 부분 개선을 경로 수정과 분리해 확인하는 것이 다음 단계다. 경로는 더 짧고 명확한 기준으로 재작성하되 검출과 오탐을 함께 비교해야 한다. 이번에는 장비·경로를 동시에 바꿨으므로 경로 문구만이 악화의 원인이라고 확정하지 않는다. 같은 50장은 개발 세트로 반복 사용한 것이며 현장 안전·독립 일반화 검증이 아니다. RAG 포함 전체 1초 조건도 미충족이다. Word 문서는 변경하지 않았다.

원본 근거: [수정본 요약·원본과 조건 비교](../results/edgellm_prompt_v1_20261013/matrix/summary.json), [수정본 450건 응답·정답·상태·지연](../results/edgellm_prompt_v1_20261013/matrix/all_responses.csv), [원본·수정 프롬프트 전문](../results/edgellm_prompt_v1_20261013/prompt_comparison.json), [FP16 수정본 첫 회차](../results/edgellm_prompt_v1_20261013/matrix/fp16_json_1/predictions.json), [AWQ JSON 수정본 첫 회차](../results/edgellm_prompt_v1_20261013/matrix/awq_json_1/predictions.json), [AWQ 단어 수정본 첫 회차](../results/edgellm_prompt_v1_20261013/matrix/awq_keyed_1/predictions.json).


## 시야 항목 생략 후 50장 비교

원본 프롬프트에서 visibility 정의와 출력 필드를 함께 제거한 세 상태 실험이다. 같은 50장을 FP16 JSON·INT4 AWQ JSON·INT4 AWQ 필드+단어로 3회씩 실행해 새 450건 모두 추론·파싱·내부 이벤트 변환에 성공했다. 평균 지연은 약 11~16% 줄었지만 차단 의심 검출은 개선되지 않았다. 가장 빠른 조건도 p95 1.176초·최대 1.253초여서 전체 1초 조건은 미달이다.

### 제거 범위와 고정 조건

‘밝기 옵션 제거’는 이미지 밝기를 보정하거나 픽셀을 바꾼 것이 아니다. 별도 시야 상태를 출력하는 문구·필드·시야 이벤트만 생략했다. 사람·장비·경로의 unknown과 경로의 어둠·블러·가림에 따른 unavailable 정의는 유지했다. 생략한 시야를 clear나 unknown이라는 관측값으로 채우지 않았으며 결과에서 시야 상태·visibility_degraded 평가·이벤트를 제거했다. context.visibility_assessed는 false다.

악화됐던 equipment_path_v1이 아닌 **original**을 기준으로 했다. Qwen3-VL-2B 리비전·FP16/INT4 AWQ 체크포인트·엔진·이미지와 순서·승인 정답·40W/4 모드·768 이미지 토큰 상한·128 생성 상한·batch 1·temperature 0·top_k -1·seed 0·reuse_context false를 유지했다. 기존 원본 실측 450건은 재사용했으며 원본을 이번에 다시 실행하지 않았다. 두 실행 시점의 환경 변화까지 제거한 동시 A/B 지연 측정은 아니다.

새 프로세스에서 조건별 50장씩 실행해 매 회차 모델을 한 번 로드하고 조건 순서를 회전했다. 캐시 재사용 표시가 450건 모두 false이며 첫 요청도 지연에 포함했다. 지연은 이미지 읽기·입력 구성·네이티브 GPU 추론·파싱·내부 이벤트 변환을 포함하고 모델/엔진 준비·파일 저장·RAG·IPC/ACS는 제외한다. 새 패키지나 모델을 설치하지 않았다.

재현 명령은 새 결과 폴더를 사용한다.

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python evaluation/run_edgellm_experiment.py \
  --output-root results/edgellm_no_visibility_new/matrix \
  --passes 3 --comparison focused --path-assessment visible_scene \
  --prompt-variant original --omit-visibility \
  --image-manifest data/evaluation50/manifest.json \
  --annotations data/evaluation50/annotations_draft.json \
  --baseline-root results/edgellm_eval50_20261013/matrix
```

단일 이미지도 기존 scripts/test_edgellm.py 명령에 --omit-visibility를 추가하면 된다. 지원 출력은 JSON과 keyed이며 기본값은 기존 네 상태를 유지한다. 제거한 시야에 맞춰 출력 문법은 세 필드로 달라지지만 공통 상태의 열거값·키 순서·엄격 검증 규칙은 그대로다.

### 실제 입력 프롬프트와 출력

JSON 조건의 실제 프롬프트다. 원본에서 별도 visibility 정의와 출력 키만 제거하고 공통 판정 정의를 보존했다.

```text
Observe this warehouse image. Return ONLY a JSON object with three string values, keys in order: people, equipment, path. No arrays, reason, explanation or extra keys. Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.
people: present if a person is clearly visible; not_observed if none is seen in readable regions; unknown if important regions cannot be assessed.
equipment: present if transport equipment (pallet jack, forklift, AMR, cart or other transport vehicle) is visible; not_observed if none is seen in readable regions; unknown if its presence cannot be assessed. Fixed racks/machines, boxes and pallets alone are not transport equipment.
path: assess whether the visible onward travel space is blocked. blocked_suspected if identifiable people, equipment or cargo visibly obstruct the travel space and no open continuation can be identified; clear if an open onward route is visibly identifiable; unavailable if blur, darkness or occlusion prevents route assessment without enough evidence to identify a blocking object; unknown if no travel space is identifiable or evidence is insufficient. An object beside the route or its presence alone does not imply blockage. Assess visible obstruction only, not physical traversability, safety or a motion command.
Use minified JSON without spaces.
```

필드+단어는 첫 문단만 다음으로 바꾸고 이후 판정 정의는 위와 같다.

```text
Observe this warehouse image. Return ONLY three key=value pairs separated by semicolons, in order: p=people; e=equipment; r=path. Use the original state words as values. No spaces, JSON, arrays, reason or explanation. Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.
```

[원본·생략 프롬프트와 문법 전문](../results/edgellm_no_visibility_20261013/prompt_comparison.json)에 저장한 문자열이 실제 9개 predictions.json과 같은지 검증했다. 생성 문법은 정답을 강제하지 않고 공통 상태와 경로 네 상태를 모두 허용한다. 모델 입력은 한 장의 base64 image_url과 텍스트이며 정답·탐지 라벨·RAG 자료는 넣지 않았다.

### 지연과 토큰 실측

| 조건 | 시야 포함 평균 초 | 시야 생략 평균 초 | 감소율 | 생략 p95 초 | 생략 최대 초 | 1초 이하 포함→생략 /150 | 생략 1초 초과 /150 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 JSON | 1.481 | 1.248 | 15.7% | 1.548 | 1.697 | 0→19 | 131 |
| INT4 AWQ JSON | 1.121 | 0.986 | 12.1% | 1.278 | 1.318 | 48→61 | 89 |
| INT4 AWQ 필드+단어 | 0.979 | 0.873 | 10.8% | 1.176 | 1.253 | 63→129 | 21 |

| 조건 | 평균 입력 토큰 포함→생략 | 평균 생성 토큰 포함→생략 |
| --- | --- | --- |
| FP16 JSON | 912.52→890.52 | 23.96→18.56 |
| INT4 AWQ JSON | 912.52→890.52 | 23.42→18.30 |
| INT4 AWQ 필드+단어 | 922.52→898.52 | 17.64→13.78 |

입력 문구와 출력 필드를 함께 줄인 효과이며 입력 문구만 축약한 실험은 아니다. 시각 입력 연산을 줄이거나 별도 Nsight GPU 세부 분해를 수행하지 않았다.

### 공통 세 필드 정답 비교

기존 네 필드 200개와 새 세 필드 150개를 직접 비교하지 않는다. 원본 출력도 사람·장비·경로 세 필드만 다시 채점했다.
세 상태 150개에는 정답 unknown 14개(사람 6 / 장비 6 / 경로 2)가 포함된다. 시야 생략을 정답·오류·unknown으로 세지 않았고 대안·검토 이력을 복수 정답으로 인정하지 않았다. 세 회차의 내용과 점수는 조건별로 모두 같았다.

| 조건 | 사람 /50 포함→생략 | 장비 /50 | 경로 /50 | 공통 합계 /150 | 세 필드 모두 일치 /50 |
| --- | --- | --- | --- | --- | --- |
| FP16 JSON | 43→42 | 29→31 | 36→40 | 108→113 | 20→22 |
| INT4 AWQ JSON | 37→36 | 34→35 | 40→38 | 111→109 | 22→21 |
| INT4 AWQ 필드+단어 | 41→42 | 24→25 | 40→40 | 105→107 | 18→18 |

확정 정답 136개만 분리한 생략 조건은 **일치 / 잘못된 확정 답 / 모델 unknown** 순서다. 형식 실패·해시 불일치는 모두 0이다.

| 조건 | 사람 /44 | 장비 /44 | 경로 /48 | 합계 /136 | 정답 unknown 일치 /14 |
| --- | --- | --- | --- | --- | --- |
| FP16 JSON | 40 / 4 / 0 | 31 / 13 / 0 | 40 / 8 / 0 | 111 / 25 / 0 | 2/14 |
| INT4 AWQ JSON | 33 / 4 / 7 | 33 / 7 / 4 | 38 / 10 / 0 | 104 / 21 / 11 | 5/14 |
| INT4 AWQ 필드+단어 | 40 / 2 / 2 | 24 / 17 / 3 | 40 / 8 / 0 | 104 / 27 / 5 | 3/14 |

### 장비와 경로의 오류 변화

| 조건 | 장비 존재 인식 /30 포함→생략 | 존재→미관찰 | 존재→unknown | 장비 미관찰→존재 오탐 /14 |
| --- | --- | --- | --- | --- |
| FP16 JSON | 15→17 | 15→13 | 0→0 | 0→0 |
| INT4 AWQ JSON | 27→27 | 2→1 | 1→2 | 7→6 |
| INT4 AWQ 필드+단어 | 10→11 | 16→16 | 4→3 | 1→1 |

AWQ JSON의 장비 전체 일치 34→35는 장비 존재 검출의 증가를 뜻하지 않는다. 존재 인식은 27/30으로 같고, 장비 정답 unknown에 대한 일치가 1→2로 늘었다. 상태 전체 일치와 객체 존재 검출을 구분한다.

| 조건 | 차단 의심 검출 /6 포함→생략 | 열림→차단 오탐 /40 | 확인 불가 정답 /2 | 경로 불명 정답 /2 |
| --- | --- | --- | --- | --- |
| FP16 JSON | 3→1 | 7→1 | 0/2 | 0/2 |
| INT4 AWQ JSON | 0→0 | 0→2 | 0/2 | 0/2 |
| INT4 AWQ 필드+단어 | 0→0 | 0→0 | 0/2 | 0/2 |

FP16의 경로 일치는 36→40으로 늘었지만 차단 의심은 24번만 맞혔다. 검출 3/6→1/6과 오탐 7/40→1/40의 상충이며 차단 검출이 좋아졌다는 뜻이 아니다. AWQ JSON은 차단 의심 6장을 계속 전부 놓치면서 새 차단 오탐 2장이 발생했다. AWQ 필드+단어는 경로를 모두 clear로 출력해 차단 의심 6장과 확인 불가/불명도 해결하지 못했다.

차단 의심 정답 6장의 시야 생략 출력이다. C=clear / B=blocked_suspected이며 보고서용 표기다.

| 번호 | FP16 | AWQ JSON | AWQ 필드+단어 |
| --- | --- | --- | --- |
| 3 | C | C | C |
| 4 | C | C | C |
| 24 | B | C | C |
| 42 | C | C | C |
| 45 | C | C | C |
| 46 | C | C | C |

3번의 실제 시야 생략 원문:

FP16 JSON:

```json
{"people":"present","equipment":"not_observed","path":"clear"}
```

INT4 AWQ JSON:

```json
{"people":"present","equipment":"present","path":"clear"}
```

INT4 AWQ 필드+단어:

```text
p=present;e=not_observed;r=clear
```

### 검증과 후속 판단

49개 결과 파일을 PC로 복사해 SHA-256을 검증했다. 450건 모두 실제 3필드 출력·시야 상태 및 시야 이벤트 부재·context.visibility_assessed=false를 확인했다. 새 결과를 다시 채점하고 원본 4필드도 공통 세 상태로 다시 채점해 summary의 공통 분모와 일치함을 확인했다. 지연 평균·p95·1초 이하 건수도 원본에서 재계산했고 소스·정답 해시 불변, 공통 정의·예상 3필드 문법·모델/엔진·이미지 해시/순서·전력 모드 검사를 통과했다. 반복 응답은 각 조건의 세 회차에서 같았다.

수정한 기존 파일은 src/semantic.py(3필드 keyed와 시야 이벤트 생략 재사용), scripts/test_edgellm.py(omit-visibility 전달·메타데이터), evaluation/evaluate_results.py(실제 요청 필드 및 공통 부분집합 채점), evaluation/run_edgellm_experiment.py(원본 공통 필드 재채점·생략 범위 검사), evaluation/test_semantic.py(엄격한 3필드·시야 임의 채움 금지·공통 채점 회귀)다. PC/젯슨 모두 97개 중 78개 통과·PyTorch 의존 19개 건너뜀, 젯슨 pip check 통과다. 모델·엔진·가중치·주석·기존 결과는 바꾸지 않았다.

시야 생략은 속도 개선 효과가 있는 선택 실험으로 보존한다. 경로 차단 검출이 좋아지지 않아 운영용 판단으로 채택하지 않고 기본 네 필드는 유지한다. 이후 시야 상태가 필요한 인터페이스에는 생략 상태를 명시해야 하며 정상 시야로 보완하지 않는다. 실제 영상/RAG/ACS 연동과 RAG 포함 전체 1초 검증은 미완료다. 같은 50장은 개발 세트이며 독립 현장 안전·일반화 검증이 아니다. Word 문서는 편집하지 않았다.

원본: [시야 생략 최종 요약·공통 채점·검증](../results/edgellm_no_visibility_20261013/matrix/summary.json), [450건 응답·정답·3필드 상태·지연](../results/edgellm_no_visibility_20261013/matrix/all_responses.csv), [원본·생략 프롬프트 전문](../results/edgellm_no_visibility_20261013/prompt_comparison.json), [FP16 첫 회차](../results/edgellm_no_visibility_20261013/matrix/fp16_json_1/predictions.json), [AWQ JSON 첫 회차](../results/edgellm_no_visibility_20261013/matrix/awq_json_1/predictions.json), [AWQ 단어 첫 회차](../results/edgellm_no_visibility_20261013/matrix/awq_keyed_1/predictions.json).

## 단일 경로 분류 토큰으로 50장 속도 하한 확인

같은 50장과 원본 판정 본문을 유지하고 경로 상태 하나만 한 글자로 출력했다. FP16·INT4 AWQ 각각 독립 프로세스로 3회 실행한 300건 모두 분류 내용은 1토큰, SDK 원본은 종료 토큰을 포함해 2토큰이었다. 평균 지연은 FP16 0.547초·AWQ 0.577초이며 이번 300건은 모두 1초 이내였다. 그러나 사람·장비 상태와 AI Event를 출력하지 않았고 RAG도 없으므로 전체 요구사항 충족 결과가 아니다.

### 출력 변경과 고정 조건

직전 시야 생략 실측을 비교 기준으로 사용했다. 기존 JSON·필드+단어는 사람·장비·경로 세 상태와 내부 이벤트를 출력했고, 이번 진단은 경로 상태만 출력하며 사람·장비 상태를 추정해 채우거나 AI Event로 변환하지 않는다. 정상/이상 전체 이벤트를 새로 정의한 이진 분류가 아니라, 기존 경로 네 상태를 유지한 속도 진단이다. 논문의 Normal/Abnormal 이진 과제를 그대로 재현한 것은 아니다.

| 코드 | 기존 경로 상태 | 의미 |
| --- | --- | --- |
| C | clear | 영상상 열린 이동 공간이 식별됨 |
| B | blocked_suspected | 영상상 차단 의심 |
| X | unavailable | 경로를 시각적으로 확인할 수 없음 |
| U | unknown | 이동 공간 식별 또는 판단 근거 부족 |

Qwen3-VL-2B-Instruct 고정 리비전·FP16/INT4 AWQ 체크포인트·정밀도별 엔진·40W mode 4·768 이미지 토큰 상한·128 생성 토큰 상한·batch 1·4096 입력 및 KV 용량·temperature 0·top_k -1·seed 0·reuse_context false를 유지했다. 양자화·이미지 크기·픽셀·패키지·런타임을 변경하지 않았다. 생성 상한을 1로 낮추지 않고 단일 코드 문법과 정상 종료로 출력 길이를 제한했다.

모델 입력은 기존과 같이 이미지 파일 바이트를 base64 image_url로 구성한 단일 이미지와 텍스트다. 정답·탐지 라벨·RAG 자료는 넣지 않았다. 이미지 순서·해시와 승인 정답도 동일하다. 회차마다 새 프로세스에서 모델을 한 번 준비하고 50장을 순서대로 실행하며, 조건 순서는 FP16→AWQ / AWQ→FP16 / FP16→AWQ였다. 반복 이미지 캐시 표시 300건 모두 false이며 첫 요청도 지연에 포함했다.

### 실제 프롬프트와 토큰 검증

사람·장비·경로 판정 본문은 직전 세 상태 프롬프트와 문자 단위로 같고, 출력 헤더와 문법을 변경했다. 실제 프롬프트는 다음과 같다.

```text
Observe this warehouse image. Return ONLY one uppercase letter for path: C=clear; B=blocked_suspected; X=unavailable; U=unknown. Output path only, not people or equipment. No spaces, JSON, arrays, reason or explanation. Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.
people: present if a person is clearly visible; not_observed if none is seen in readable regions; unknown if important regions cannot be assessed.
equipment: present if transport equipment (pallet jack, forklift, AMR, cart or other transport vehicle) is visible; not_observed if none is seen in readable regions; unknown if its presence cannot be assessed. Fixed racks/machines, boxes and pallets alone are not transport equipment.
path: assess whether the visible onward travel space is blocked. blocked_suspected if identifiable people, equipment or cargo visibly obstruct the travel space and no open continuation can be identified; clear if an open onward route is visibly identifiable; unavailable if blur, darkness or occlusion prevents route assessment without enough evidence to identify a blocking object; unknown if no travel space is identifiable or evidence is insufficient. An object beside the route or its presence alone does not imply blockage. Assess visible obstruction only, not physical traversability, safety or a motion command.
```

생성 문법은 regex `[CBXU]`이며 네 상태를 모두 허용한다. 올바른 경로 답안을 강제하지 않는다. 엔진 tokenizer.json에서 코드 토큰 ID는 C=34 / B=33 / X=55 / U=52이며 config.json의 EOS ID는 151645·151643이다. 실제 응답 예시 C의 ID 목록은 `[34,151645]`다. 원본 generated_tokens=2를 1로 덮어쓰지 않고 classification_tokens=1, termination_tokens=1로 별도 저장했다. 300건 모두 해당 조건과 finish_reason=stop을 확인했다.

[기존 세 상태·단일 출력 프롬프트와 문법 전문](../results/edgellm_single_token_verified_20261013/prompt_comparison.json)에 실제 첫 회차 메타데이터를 저장했다. 기존 JSON의 공백 제거 지시도 단일 출력에서는 필요하지 않아 제거했다.

### 지연 비교

기존 값은 직전 시야 생략 실측을 재사용했으며 이번에 기존 조건을 다시 실행하지 않았다. 같은 설정·이미지·판정 본문을 비교했지만 서로 다른 실행 시점의 동시 A/B 측정은 아니다. 단일 출력 지연은 이미지 읽기·입력 구성·GPU 추론·경로 코드 검증을 포함하고 모델/엔진 준비·저장·AI Event·RAG·IPC/ACS는 제외한다. 기존 세 상태 지연에는 내부 이벤트 변환이 포함되므로 후처리 범위 차이도 구분한다.

| 조건 | 평균 초 | p95 초 | 최대 초 | 1초 이하 /150 | 실제 출력 범위 |
| --- | --- | --- | --- | --- | --- |
| 기존 FP16 JSON | 1.248 | 1.548 | 1.697 | 19 | 세 상태와 내부 이벤트 |
| 기존 AWQ JSON | 0.986 | 1.278 | 1.318 | 61 | 세 상태와 내부 이벤트 |
| 기존 AWQ 필드+단어 | 0.873 | 1.176 | 1.253 | 129 | 세 상태와 내부 이벤트 |
| 단일 경로 FP16 | 0.547 | 0.847 | 0.887 | 150 | 경로만 |
| 단일 경로 AWQ | 0.577 | 0.880 | 0.918 | 150 | 경로만 |

FP16 JSON 대비 평균 56.2%·약 0.701초 감소, AWQ JSON 대비 41.5%·약 0.409초 감소, AWQ 필드+단어 대비 34.0%·약 0.297초 감소다. 이번 단일 출력에서는 FP16이 AWQ보다 평균 약 29ms 빠르다. 이것만으로 양자화가 항상 더 느리다고 일반화하지 않는다.

| 조건 | 평균 입력 토큰 | SDK 평균 생성 토큰 EOS 포함 | 분류 내용 토큰 |
| --- | --- | --- | --- |
| 기존 FP16 JSON | 890.52 | 18.56 | 해당 없음 |
| 기존 AWQ JSON | 890.52 | 18.30 | 해당 없음 |
| 기존 AWQ 필드+단어 | 898.52 | 13.78 | 해당 없음 |
| 단일 경로 FP16·AWQ | 901.52 | 2.00 | 1.00 |

판정 본문은 축약하지 않았으며 출력 매핑 지시로 입력은 기존 JSON보다 11토큰·필드+단어보다 3토큰 늘었다. 출력과 과제 범위·문법·파서 변경을 함께 비교한 것이며 순수 decode 효과만 측정한 결과는 아니다. GPU 시각 인코더·prefill·decode의 개별 시간은 이번 일반 측정에서 분해하지 않았다.

| 단일 조건 | 입력 준비 평균 ms | 요청 준비 ms | 네이티브 GPU 요청 ms | 경로 검증 ms |
| --- | --- | --- | --- | --- |
| FP16 | 1.268 | 54.627 | 490.986 | 0.021 |
| AWQ | 1.290 | 53.841 | 520.990 | 0.022 |

기존 내부 이벤트 포함 후처리 평균은 FP16 JSON 0.953ms·AWQ JSON 0.967ms·AWQ 필드+단어 1.033ms였다. 후처리 생략 규모가 평균 감소 수백 ms보다 작지만 남은 감소를 모두 특정 GPU 단계의 효과로 단정하지 않는다. 단일 출력에서도 네이티브 구간은 시각 인코더·prefill·decode·관련 대기를 포함한다.

### 경로 판단 비교

같은 50장을 세 번 반복한 것이며 독립 평가 장면 150장을 새로 확보한 것이 아니다. 회차별 응답은 FP16·AWQ 각각 동일했다. 사람·장비 상태와 전체 시멘틱 일치 점수는 이번에 측정하지 않았다. 아래는 경로 한 필드의 개발용 정답 비교다.

| 조건 | 경로 일치 /50 | 차단 의심 검출 /6 | 열림을 차단으로 오탐 /40 | 확인 불가 일치 /2 | 판단 불명 일치 /2 |
| --- | --- | --- | --- | --- | --- |
| 기존 FP16 JSON | 40 | 1 | 1 | 0 | 0 |
| 단일 경로 FP16 | 34 | 2 | 8 | 0 | 0 |
| 기존 AWQ JSON | 38 | 0 | 2 | 0 | 0 |
| 기존 AWQ 필드+단어 | 40 | 0 | 0 | 0 | 0 |
| 단일 경로 AWQ | 38 | 0 | 2 | 0 | 0 |

FP16은 실제 차단 의심 24·46번만 맞혔으며 3·4·42·45번은 C로 출력했다. 열린 경로 15·19·20·28·32·38·44·47번을 B로 오탐했다. 사용자 수정 정답 20·32번도 변경하지 않고 clear로 채점했다. AWQ는 차단 의심 여섯 장을 전부 C로 출력했고 열린 경로 30·38번을 B로 오탐했다. 두 조건 모두 10·11·41·50번의 unknown/unavailable 정답을 C로 답했다. 허용한 X·U를 실제로 출력하지 않았다.

| 차단 의심 정답 번호 | FP16 단일 | AWQ 단일 |
| --- | --- | --- |
| 3 | C | C |
| 4 | C | C |
| 24 | B | C |
| 42 | C | C |
| 45 | C | C |
| 46 | B | C |

FP16은 회차당 C 40·B 10, AWQ는 C 48·B 2였다. 코드 파싱 300건 성공은 경로 판단 300건 정답을 의미하지 않는다. 단일 분류로 더 빠르게 출력할 수 있음을 확인했지만 운영용 차단 판단으로 채택하지 않는다.

### 재현과 변경 파일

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

단일 이미지도 기존 scripts/test_edgellm.py 명령에서 --output-format single_token --omit-visibility --path-assessment visible_scene을 사용한다. JSON 전용 --constrain-json·--minified-json은 함께 지정하지 않는다. 생성/이미지 상한과 정밀도는 위 비교와 동일하게 유지하며 결과 폴더는 새 이름을 쓴다.

기존 코드 세 파일만 수정했다. scripts/test_edgellm.py는 단일 출력 선택·EOS 분리 검증·별도 경로 결과 저장, evaluation/run_edgellm_experiment.py는 FP16/AWQ 세 회차·기존 결과 비교·경로 별도 채점, evaluation/test_semantic.py는 본문 보존·네 상태 허용·토큰/EOS 검증·이벤트 미생성·집계 회귀를 담당한다. src/semantic.py·기존 상태 채점기·모델/엔진·데이터·설치 환경은 변경하지 않았다. PC·젯슨 회귀 테스트는 103개 중 84개 통과, PyTorch 의존 19개 생략이다. 젯슨 pip check도 통과했다.

최초 검증 실행 50건은 SDK의 EOS 포함 2토큰을 잘못 실패 처리해 중단했다. [해당 원본](../results/edgellm_single_token_20261013/matrix/fp16_single_token_1/predictions.json)은 실패 표시를 고치지 않고 보존하며 최종 300건 집계에는 포함하지 않는다. 실제 엔진 토크나이저·종료 토큰을 확인한 뒤 검증 코드만 수정하고 새 폴더에서 300건을 다시 측정했다.

### 검증과 다음 판단

최종 matrix 24개 파일과 최초 검증 matrix 5개 파일을 PC로 가져와 SHA-256을 대조했다. 300건의 실제 토큰 ID·정상 종료·단일 내용 토큰·이미지 해시와 순서·응답/정답 혼동행렬·평균/p95/최대·1초 이하 건수·CSV 행 수를 다시 계산해 검증했다. 측정 전후 전력은 40W/4로 같았고 추적한 소스·정답·목록 해시는 불변이었다. 기존 세 조건과 동일한 모델·정밀도별 엔진·생성/이미지 상한·판정 본문 검사가 통과했다.

단일 경로 진단은 선택 옵션으로 보존하고 기본 네 상태 FP16 JSON은 유지한다. 현재 측정에서 관찰한 최대 지연 기준 1초까지 남은 시간은 FP16 약 113ms·AWQ 약 82ms뿐이며, 이 여유로 사람·장비 출력 복원과 RAG까지 처리할 수 있다는 보장은 없다. 전체 세 상태 출력·매 호출 RAG·내부 이벤트를 복원해 동일하게 측정해야 한다. 장비 누락과 경로 판단 개선·실제 IPC/ACS 연동·장시간 1초 검증은 미완료다. Word 문서는 수정하지 않았다.

원본: [최종 요약·기존 결과 비교](../results/edgellm_single_token_verified_20261013/matrix/summary.json), [300건 코드·경로 정답·지연·토큰](../results/edgellm_single_token_verified_20261013/matrix/all_responses.csv), [프롬프트와 문법 전문](../results/edgellm_single_token_verified_20261013/prompt_comparison.json), [FP16 첫 회차](../results/edgellm_single_token_verified_20261013/matrix/fp16_single_token_1/predictions.json), [AWQ 첫 회차](../results/edgellm_single_token_verified_20261013/matrix/awq_single_token_1/predictions.json).

## 경로 상태 단어와 단일 코드 50장 비교

원본 경로 상태 단어 clear / blocked_suspected / unavailable / unknown 하나만 출력하도록 바꾸고 같은 50장으로 FP16·INT4 AWQ 각각 3회, 새 300건을 실행했다. 단일 코드보다 평균 지연은 FP16 약 18.0%·AWQ 약 3.8% 늘었고 경로 전체 일치는 FP16 34→8/50·AWQ 38→33/50으로 낮아졌다. 차단 검출은 늘었으나 열린 경로 오탐도 크게 늘어 표현 교체만으로 개선된 결과는 아니다. 기본 네 상태 FP16 JSON은 유지한다.

### 변경 범위와 입력

직전 [단일 코드 실측](../results/edgellm_single_token_verified_20261013/matrix/summary.json)을 재사용해 비교했다. 기존 코드를 이번에 다시 실행한 동시 A/B 비교는 아니다. 두 방식 모두 경로 하나만 출력하고 사람·장비·AI Event·RAG는 출력/처리하지 않는다. 사람·장비·경로 판정 본문은 문자 단위로 같으며 출력 헤더·문법·파서만 변경했다. 경로 정의를 수정한 실험과 구분한다.

Qwen3-VL-2B-Instruct 고정 리비전·정밀도별 체크포인트/엔진·INT4 AWQ 그룹 128·40W mode 4·768 이미지 토큰 상한·128 생성 상한·4096 입력/KV 용량·batch 1·temperature 0·top_k -1·seed 0·reuse_context false·원본 이미지 바이트와 순서·승인 정답을 유지했다. 새 패키지 설치·모델 양자화·엔진 재생성·픽셀 보정·이미지 추가는 하지 않았다.

입력은 기존처럼 파일 바이트의 base64 image_url 한 장과 공통 텍스트다. 정답·탐지 라벨·RAG 자료는 전달하지 않았다. 회차별 새 프로세스에서 모델을 한 번 준비하고 50장을 순서대로 실행했으며 조건 순서는 FP16→AWQ / AWQ→FP16 / FP16→AWQ였다. 첫 요청도 포함하고 반복 이미지 캐시 표시는 300건 모두 false였다.

### 실제 프롬프트와 생성 문법

```text
Observe this warehouse image. Return ONLY one path state word: clear, blocked_suspected, unavailable, or unknown. Output path only, not people or equipment. No spaces, JSON, arrays, reason or explanation. Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.
people: present if a person is clearly visible; not_observed if none is seen in readable regions; unknown if important regions cannot be assessed.
equipment: present if transport equipment (pallet jack, forklift, AMR, cart or other transport vehicle) is visible; not_observed if none is seen in readable regions; unknown if its presence cannot be assessed. Fixed racks/machines, boxes and pallets alone are not transport equipment.
path: assess whether the visible onward travel space is blocked. blocked_suspected if identifiable people, equipment or cargo visibly obstruct the travel space and no open continuation can be identified; clear if an open onward route is visibly identifiable; unavailable if blur, darkness or occlusion prevents route assessment without enough evidence to identify a blocking object; unknown if no travel space is identifiable or evidence is insufficient. An object beside the route or its presence alone does not imply blockage. Assess visible obstruction only, not physical traversability, safety or a motion command.
```

단일 코드의 출력 헤더는 one uppercase letter와 C/B/X/U 매핑을 지정했고, 단어 출력은 one path state word와 기존 상태 이름을 지정한다. 이후 people·equipment·path 정의는 그대로다. 생성 문법은 기존 `[CBXU]`에서 `(clear|blocked_suspected|unavailable|unknown)`으로 바꿨다. 여분 공백·설명·JSON·잘린 응답은 정상 상태로 복구하지 않으며 네 경로 상태는 모두 허용한다.

[코드/단어 네 조건 실제 프롬프트와 문법](../results/edgellm_path_word_20261013/prompt_comparison.json)은 첫 회차 메타데이터에서 복사했다. 원래 상태 단어라고 해서 1토큰으로 집계하지 않았다. generated_tokens는 종료 토큰을 포함한 SDK 원본이고 classification_tokens·termination_tokens를 따로 저장한다.

### 속도와 출력 토큰

| 조건 | 평균 초 | p95 초 | 최대 초 | 1초 이하 /150 | 1초 초과 /150 |
| --- | --- | --- | --- | --- | --- |
| FP16 단일 코드 | 0.547 | 0.847 | 0.887 | 150 | 0 |
| FP16 상태 단어 | 0.646 | 0.969 | 1.005 | 146 | 4 |
| AWQ 단일 코드 | 0.577 | 0.880 | 0.918 | 150 | 0 |
| AWQ 상태 단어 | 0.598 | 0.956 | 0.996 | 150 | 0 |

평균 지연은 FP16 약 98ms·18.0%, AWQ 약 22ms·3.8% 늘었다. FP16 초과 요청은 10번 세 회차와 3번 두 번째 회차였으며 최대 약 1.005초다. AWQ가 이번에는 모두 1초 이내였어도 관찰 최대치 기준 약 4ms 여유뿐이고 RAG·AI Event·사람·장비 출력이 빠져 전체 1초 조건 충족이 아니다.

| 조건 | 평균 입력 토큰 | 평균 내용 토큰 | 평균 종료 토큰 | SDK 평균 생성 토큰 |
| --- | --- | --- | --- | --- |
| FP16·AWQ 단일 코드 | 901.52 | 1.00 | 1.00 | 2.00 |
| FP16 상태 단어 | 892.52 | 3.34 | 1.00 | 4.34 |
| AWQ 상태 단어 | 892.52 | 1.96 | 1.00 | 2.96 |

출력 지시 변경으로 입력은 9토큰 줄었지만 판정 본문은 축약하지 않았다. 출력 단어와 응답 상태 분포·문법도 달라졌으므로 순수 토큰 수만의 효과로 단정하지 않는다. 지연은 이미지 읽기·입력 구성·네이티브 GPU 추론·경로 출력 검증을 포함하며 엔진/모델 준비·저장·RAG·AI Event·IPC/ACS는 제외한다.

상태 단어의 네이티브 요청 평균은 FP16 589.268ms·AWQ 543.049ms, Python 요청 준비는 54.563ms·53.647ms, 경로 검증은 0.023ms·0.025ms다. 이번에 GPU 시각 인코더·prefill·decode를 별도 추적으로 분해하지 않았다.

### 경로 정답과 오탐 비교

동일 50장에 대한 개발용 평가이며 세 반복의 응답은 정밀도별로 모두 같았다. 전체 시멘틱 정확도나 독립 촬영 장면 150장 평가가 아니다. unknown·unavailable을 clear로 합치거나 정답을 바꾸지 않고 경로 네 상태를 그대로 채점했다.

| 조건 | 경로 상태 일치 /50 | 차단 의심 검출 /6 | 차단 의심을 clear로 누락 /6 | 차단 의심을 unknown으로 미판정 /6 | 열린 경로 차단 오탐 /40 | 열린 경로 unknown /40 |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 단일 코드 | 34 | 2 | 4 | 0 | 8 | 0 |
| FP16 상태 단어 | 8 | 5 | 0 | 1 | 30 | 7 |
| AWQ 단일 코드 | 38 | 0 | 6 | 0 | 2 | 0 |
| AWQ 상태 단어 | 33 | 3 | 3 | 0 | 10 | 0 |

FP16 상태 단어는 50장 중 blocked_suspected 39·unknown 8·clear 3, AWQ는 blocked_suspected 16·clear 34였다. FP16은 열린 경로를 차단 30장·불명 7장으로 답해 열린 경로 40장 중 clear 일치가 3장뿐이었다. AWQ는 열린 경로 clear 일치 30/40이며 차단을 세 장 찾았지만 새 오탐도 늘었다. 두 방식 모두 unavailable은 출력하지 않았고 기존 unknown/unavailable 정답 10·11·41·50번에 대한 일치는 0/4다. 단어 출력 FP16의 unknown 여덟 건은 정답 unknown 일치를 뜻하지 않는다.

차단 의심 정답 여섯 장의 응답이다. C=clear / B=blocked_suspected / U=unknown이며 단어 응답도 아래 표에서만 줄여 표기했다.

| 번호 | FP16 코드→단어 | AWQ 코드→단어 |
| --- | --- | --- |
| 3 | C→B | C→B |
| 4 | C→U | C→C |
| 24 | B→B | C→B |
| 42 | C→B | C→C |
| 45 | C→B | C→C |
| 46 | B→B | C→B |

FP16 단어의 열린 경로 차단 오탐 번호는 1·2·5·8·9·12·14·15·16·18·20·21·22·23·25·26·27·28·30·31·32·33·36·38·39·40·43·44·47·48이며, unknown은 6·7·13·17·19·29·35다. AWQ 단어의 오탐은 15·20·25·26·28·38·40·44·47·48이다. 사용자 수정 정답 20·25·26·31·32·34번은 그대로 clear로 채점했다.

실제 3번 응답은 FP16·AWQ 모두 코드 C에서 단어 blocked_suspected로 바뀌어 차단을 맞혔다. 반면 정답 clear인 20번은 AWQ 코드 C에서 단어 blocked_suspected로 바뀌어 오탐이 됐다. 형식 성공과 실제 판단 개선을 구분한다.

### 재현과 변경 파일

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

단일 이미지는 기존 scripts/test_edgellm.py에서 --output-format path_word --omit-visibility --path-assessment visible_scene을 사용한다. 정밀도·체크포인트·상한은 기존과 동일하게 지정하고 JSON 전용 옵션은 함께 쓰지 않는다. 결과 폴더는 반드시 새 이름을 사용한다.

기존 코드 세 파일만 수정했다. scripts/test_edgellm.py는 원래 상태 단어 선택·엄격 경로 검증·EOS 분리 저장, evaluation/run_edgellm_experiment.py는 기존 경로 진단 집계를 재사용한 단어/코드 비교, evaluation/test_semantic.py는 본문·기존 코드 프롬프트 보존·네 상태 문법·여러 내용 토큰·오류 처리·비교 집계 회귀를 담당한다. src/semantic.py·기존 상태 채점기·데이터·모델/엔진·설치 환경은 변경하지 않았다. PC·젯슨 108개 테스트 중 89개 통과, PyTorch 의존 19개 생략이다.

### 검증과 채택 여부

새 matrix 24개 파일을 PC로 가져와 SHA-256을 대조했다. 300건의 실제 토큰 ID·EOS·정상 종료·내용 토큰 수·이미지 해시/순서·경로 혼동행렬·평균/p95/최대·1초 이하 건수·CSV 300행을 다시 검증했다. 측정 중 소스·승인 정답·이미지 목록은 불변이며 전력 모드는 전후 40W/4로 같았다. 직전 코드의 세 회차와 모델·정밀도별 엔진·이미지·판정 본문·생성/이미지 상한·전력 모드 동일성 검사도 통과했다.

표현을 원래 상태 단어로 바꾸는 것만으로는 개선되지 않아 운영용으로 채택하지 않는다. 코드는 열림 편향, 단어는 차단 오탐 증가가 나타났으므로 두 표현 어느 쪽도 충분한 경로 판단 품질을 확보하지 못했다. 다음에는 출력 표현을 고정한 상태에서 경로 판정 문구만 별도 수정하고 차단 검출·열림 오탐·미판정을 함께 비교해야 한다. 이 후속 문구 변경은 이번에 구현하지 않았다. 기본 네 상태 FP16 JSON과 기존 원본 결과를 유지하고 Word 문서는 수정하지 않았다.

원본: [단어/코드 최종 비교](../results/edgellm_path_word_20261013/matrix/summary.json), [300건 상태 단어·경로 정답·토큰·지연](../results/edgellm_path_word_20261013/matrix/all_responses.csv), [실제 프롬프트와 문법](../results/edgellm_path_word_20261013/prompt_comparison.json), [FP16 첫 회차](../results/edgellm_path_word_20261013/matrix/fp16_path_word_1/predictions.json), [AWQ 첫 회차](../results/edgellm_path_word_20261013/matrix/awq_path_word_1/predictions.json).

## 경로 판정 문구만 수정한 상태 단어 50장 비교

출력은 기존 경로 상태 단어 하나로 유지하고 path 판정 문구만 path_only_v1으로 수정했다. 같은 50장으로 FP16·INT4 AWQ 각각 3회, 새 300건 모두 정상 출력됐다. FP16은 차단 검출 5/6을 유지하며 열림 차단 오탐 30→16/40으로 줄었지만 열림 unknown이 7→22/40으로 늘어 전체 일치는 8/50으로 같았다. AWQ는 검출 3→5/6과 함께 오탐 10→25/40으로 늘어 전체 일치가 33→17/50으로 낮아졌다. 수정본은 운영용으로 채택하지 않는다.

### 변경 범위와 고정 조건

직전 [원본 경로 상태 단어 실측](../results/edgellm_path_word_20261013/matrix/summary.json)을 재사용했으며 기존 단일 코드가 비교 기준은 아니다. 원본 상태 단어 조건을 이번에 다시 실행한 동시 A/B 측정도 아니다. 출력 헤더·people/equipment 정의·네 경로 상태·regex 문법·경로 단어 파서·후처리·샘플링을 유지하고 path 본문만 바꿨다. 근거·설명·JSON 출력이나 새 필드를 요구하지 않는다.

Qwen3-VL-2B-Instruct 고정 리비전·정밀도별 체크포인트/엔진·AWQ 그룹 128·40W mode 4·768 이미지 토큰 상한·128 생성 상한·4096 입력/KV 용량·batch 1·temperature 0·top_k -1·seed 0·reuse_context false·원본 이미지 바이트/순서·승인 정답을 유지했다. 이미지 추가/보정·패키지 설치·양자화·엔진 재생성은 하지 않았다.

입력은 한 장의 base64 image_url과 텍스트이며 정답·탐지 라벨·RAG는 넣지 않았다. 매 회차 새 프로세스에서 모델을 한 번 준비하고 50장을 순서대로 실행했다. 조건 순서는 FP16→AWQ / AWQ→FP16 / FP16→AWQ이며 첫 요청도 포함했다. 이미지 캐시 재사용 표시는 300건 모두 false다.

### 수정 전후 실제 프롬프트

출력 헤더와 사람·장비 정의는 아래 공통 부분을 그대로 사용한다.

```text
Observe this warehouse image. Return ONLY one path state word: clear, blocked_suspected, unavailable, or unknown. Output path only, not people or equipment. No spaces, JSON, arrays, reason or explanation. Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.
people: present if a person is clearly visible; not_observed if none is seen in readable regions; unknown if important regions cannot be assessed.
equipment: present if transport equipment (pallet jack, forklift, AMR, cart or other transport vehicle) is visible; not_observed if none is seen in readable regions; unknown if its presence cannot be assessed. Fixed racks/machines, boxes and pallets alone are not transport equipment.
```

수정 전 경로 문구:

```text
path: assess whether the visible onward travel space is blocked. blocked_suspected if identifiable people, equipment or cargo visibly obstruct the travel space and no open continuation can be identified; clear if an open onward route is visibly identifiable; unavailable if blur, darkness or occlusion prevents route assessment without enough evidence to identify a blocking object; unknown if no travel space is identifiable or evidence is insufficient. An object beside the route or its presence alone does not imply blockage. Assess visible obstruction only, not physical traversability, safety or a motion command.
```

수정 후 경로 문구:

```text
path: judge the visible onward travel space, not the presence of objects. clear if a visible open floor passage continues ahead or alongside people, equipment or cargo. blocked_suspected only if identifiable people, equipment or cargo close the onward passage and no open continuation is visible. An object beside an open passage is not a blockage. Do not assume the route must cross racks, stored goods or a wall behind an open floor area. A small isolated patch of empty foreground is not sufficient evidence of an open continuation. unavailable if blur, darkness or occlusion prevents assessment and an identifiable blocking object is not established; unknown if no travel space is identifiable or evidence is insufficient. Judge visible obstruction only, not physical traversability, safety or a motion command.
```

공통 부분에 각 경로 문구를 이어 붙인 것이 실제 전체 입력 프롬프트다. [수정 전후 전문과 생성 문법](../results/edgellm_path_prompt_v1_20261013/prompt_comparison.json)은 실제 첫 회차 메타데이터를 저장한 것이다. 두 문법은 모두 `(clear|blocked_suspected|unavailable|unknown)`으로 같으며 정답을 강제하지 않는다.

의도는 물체의 존재만으로 차단하지 않고 앞이나 옆으로 이어지는 열린 바닥 공간을 확인하게 하는 것이다. 물체가 이동 공간을 닫고 열린 연속 공간이 보이지 않을 때만 차단 의심으로 분류하도록 했고, 열린 바닥 뒤의 벽·선반·적재물을 반드시 통과해야 하는 것으로 가정하지 않게 했다. 작은 빈 전경만으로 열림을 확정하지 않는 문구도 추가했다. 영상상 관찰이며 실제 주행 가능·안전·이동 명령은 요구하지 않는다.

### 차단 검출과 오탐

세 회차의 응답과 점수는 정밀도별로 같았다. 동일 50장의 개발용 경로 한 필드 평가이며 독립 150장 평가나 전체 시멘틱 정확도는 아니다. unknown·unavailable은 clear로 합치거나 복수 정답으로 인정하지 않았다.

| 조건 | 경로 일치 /50 | 차단 검출 /6 | 차단→clear 누락 /6 | 차단→unknown /6 | 열림→차단 오탐 /40 | 열림→unknown /40 | 열림→unavailable /40 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 원본 | 8 | 5 | 0 | 1 | 30 | 7 | 0 |
| FP16 수정 | 8 | 5 | 0 | 1 | 16 | 22 | 0 |
| AWQ 원본 | 33 | 3 | 3 | 0 | 10 | 0 | 0 |
| AWQ 수정 | 17 | 5 | 1 | 0 | 25 | 2 | 1 |

FP16은 차단 오탐이 줄었지만 열린 경로 정답 40장의 clear 일치는 3→2장으로 줄었다. unknown이 증가해 실제 열린 경로를 더 정확하게 식별했다고 볼 수 없다. 정답 unknown 10번을 새로 맞혔지만 열린 정답 49번을 unknown으로 바꿔 전체 일치는 그대로다. 수정 응답은 blocked_suspected 23·unknown 24·clear 3이었다.

AWQ는 차단 정답 4·45번을 추가로 맞혔지만 열린 경로에서 오탐/미판정이 늘었다. 열린 정답 30번은 unavailable, 29·47번은 unknown으로 답했다. 수정 응답은 blocked_suspected 33·clear 14·unknown 2·unavailable 1이었다. unavailable을 한 번 출력했지만 정답 unavailable 11·41번은 계속 blocked_suspected로 답해 확인 불가 인식이 개선된 것은 아니다.

차단 의심 정답 여섯 장의 원본→수정 응답이다. B=blocked_suspected / C=clear / U=unknown은 표의 축약 표기이며 실제 모델 출력은 상태 단어다.

| 번호 | FP16 원본→수정 | AWQ 원본→수정 |
| --- | --- | --- |
| 3 | B→B | B→B |
| 4 | U→U | C→B |
| 24 | B→B | B→B |
| 42 | B→B | C→C |
| 45 | B→B | C→B |
| 46 | B→B | B→B |

FP16 수정의 열린 경로 차단 오탐 번호는 1·2·5·8·15·16·20·23·26·27·30·36·39·40·44·48이다. AWQ는 2·9·12·14·15·17·19·20·22·23·25·26·27·28·31·32·33·35·36·38·39·40·43·44·48이다. 사용자 확인 정답 20·25·26·31·32·34번과 경계 사례의 채점 기준은 변경하지 않았다.

### 지연과 토큰

| 조건 | 평균 초 | p95 초 | 최대 초 | 1초 이하 /150 | 1초 초과 /150 |
| --- | --- | --- | --- | --- | --- |
| FP16 원본 | 0.646 | 0.969 | 1.005 | 146 | 4 |
| FP16 수정 | 0.626 | 0.911 | 1.026 | 144 | 6 |
| AWQ 원본 | 0.598 | 0.956 | 0.996 | 150 | 0 |
| AWQ 수정 | 0.639 | 0.974 | 1.013 | 145 | 5 |

FP16 평균은 약 19ms·3.0% 줄었지만 최대와 1초 초과 건수는 증가했다. 초과는 3·11번 각 세 회차였다. AWQ 평균은 약 41ms·6.8% 늘었고 초과는 3번 2건·10번 3건이었다. 평균만으로 1초 조건의 개선이나 보장을 판단하지 않는다.

| 조건 | 평균 입력 토큰 | 평균 내용 토큰 | 평균 EOS | SDK 평균 생성 토큰 |
| --- | --- | --- | --- | --- |
| FP16 원본 | 892.52 | 3.34 | 1.00 | 4.34 |
| FP16 수정 | 933.52 | 2.38 | 1.00 | 3.38 |
| AWQ 원본 | 892.52 | 1.96 | 1.00 | 2.96 |
| AWQ 수정 | 933.52 | 3.00 | 1.00 | 4.00 |

경로 문구 변경으로 입력은 41토큰 늘었고 응답 상태 분포가 달라져 실제 생성 토큰도 바뀌었다. 토큰 수는 SDK 원본으로 보존하고 EOS와 내용을 따로 검증했다. GPU 시각 인코더·prefill·decode를 이번에 별도 분해하지 않아 특정 단계만의 효과로 단정하지 않는다. 지연은 이미지 읽기·입력 구성·네이티브 GPU 추론·경로 단어 검증을 포함하며 준비/저장·RAG·AI Event·IPC/ACS는 제외한다.

### 재현과 변경 파일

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

단일 이미지에서도 scripts/test_edgellm.py --output-format path_word --prompt-variant path_only_v1 --omit-visibility --path-assessment visible_scene을 사용한다. JSON 전용 옵션은 쓰지 않고 모델·정밀도·체크포인트·상한 지정은 기존과 같다. 매번 새 결과 폴더를 사용한다. 원본 재현은 --prompt-variant original이다.

기존 코드 네 파일만 수정했다. src/semantic.py는 기존 정의를 보존하는 경로 단독 문구 버전, scripts/test_edgellm.py는 동일 상태 단어 출력에서 그 버전 선택, evaluation/run_edgellm_experiment.py는 동일 출력 원본과의 비교 및 경로 외 조건 불변 검증, evaluation/test_semantic.py는 원본·공통 헤더·사람/장비·문법 보존과 잘못된 조건 거부를 담당한다. 파서·이벤트 규칙·데이터·패키지·모델/엔진은 변경하지 않았다. PC·젯슨 111개 테스트 중 92개 통과, PyTorch 의존 19개 생략이다.

### 검증과 채택 여부

새 matrix 24개 파일을 PC로 가져와 SHA-256을 확인했다. 300건의 실제 토큰 ID·EOS·정상 종료·이미지 해시/순서·경로 혼동행렬·평균/p95/최대·1초 이하 건수·CSV 300행을 재검증했다. 전후 전력은 40W/4이며 측정 중 추적한 소스·승인 정답·목록은 불변이었다. 원본 세 회차와 비경로 설정·정밀도별 엔진·출력 형식/문법·사람/장비/헤더 동일성과 경로 본문만 변경 검사가 통과했다.

path_only_v1은 미채택 선택 실험으로 보존하며 기본 original·네 상태 FP16 JSON은 유지한다. 이번 비교는 경로 본문 전체를 교체한 것이어서 어느 개별 문장이 변화의 원인인지는 확정하지 않는다. 경로 문구만으로 전체 품질과 RAG 포함 1초 요구사항을 해결하지 못했다. 실제 영상·RAG·전체 상태·AI Event·IPC/ACS·장시간 안정성 검증은 미완료다. Word 문서는 수정하지 않았다.

원본: [경로 문구 수정 최종 비교](../results/edgellm_path_prompt_v1_20261013/matrix/summary.json), [300건 수정 응답·경로 정답·토큰·지연](../results/edgellm_path_prompt_v1_20261013/matrix/all_responses.csv), [수정 전후 프롬프트 전문](../results/edgellm_path_prompt_v1_20261013/prompt_comparison.json), [FP16 수정 첫 회차](../results/edgellm_path_prompt_v1_20261013/matrix/fp16_path_word_1/predictions.json), [AWQ 수정 첫 회차](../results/edgellm_path_prompt_v1_20261013/matrix/awq_path_word_1/predictions.json).

## 다섯 오류 사례의 객체·바닥·가림 설명 진단

### 목적과 유지 조건

경로 판정 문구를 바꿔도 품질이 개선되지 않아 3·4·20·32·42번 원본을 직접 보고, 모델이 무엇을 설명하는지 확인했다. 기존 50장에서 다섯 장만 골랐으며 새 이미지·정답 변경·RAG·운영 상태 출력 변경은 없다. 설명 응답은 모델 내부 사고나 경로 판정의 실제 원인을 보여주는 증거가 아니라, 별도 질문에서 관찰 가능한 응답이다.

Qwen3-VL-2B-Instruct 고정 리비전과 기존 TensorRT Edge-LLM 0.11.0의 FP16/AWQ 엔진을 사용했다. Orin NX 16GB·40W mode 4, 이미지 토큰 상한 768·출력 상한 128, temperature=0·top_k=-1·seed=0·reuse_context=False·배치 1을 유지했다. 모델은 정밀도/질문 조건별 한 번 로드하고 서로 다른 다섯 이미지를 순서대로 한 번 처리했다. 각 조건의 첫 이미지를 포함한 수치이며 별도 워밍업이나 3회 반복 실험은 아니다.

입력은 기존 manifest의 번호를 선택해 읽은 JPEG 원본 바이트를 image_url의 Base64 data URI로, 아래 영어 질문을 text로 넣은 단일 user 메시지다. 정답·과거 응답·사람이 작성한 설명·참고 이미지는 입력하지 않았다. guided_decoding=None인 자유 출력으로 raw response·token ID·정상 종료 여부·JSON/CSV를 저장했다. 상태 파서와 AI Event 변환은 호출하지 않았다. 실제 GPU 전처리 텐서 픽셀의 정합성까지 확인한 것은 아니다.

### 실제 질문과 1차 실패 처리

1차는 물체·바닥·가림을 60단어 이내로 요청했다.

```text
Describe this warehouse image in at most 60 words.
1. Name the main visible objects and their image positions.
2. Describe visible floor areas and where they appear to continue.
3. Describe what visibly covers or obstructs those areas.
Use only visible evidence. If an area cannot be assessed, say so. Do not infer movement, distance, safety or physical traversability. Do not return JSON or a classification code.
```

FP16 다섯 응답은 정상 종료했다. AWQ는 다섯 건 모두 JSON 코드블록과 물체 목록을 길게 생성해 finish_reason=length·128토큰으로 잘렸다. 원본을 실패로 보존했고 완성된 설명이나 이미지 인식 실패로 간주하지 않았다. 60단어 준수 여부와 diagnostic_success는 별개이며, diagnostic_success는 비어 있지 않은 응답의 stop 종료만 뜻한다. JSON 금지나 내용 정확성을 자동 검증하는 지표가 아니다.

출력 상한을 늘리는 대신 2차에서 질문만 한 문장 요청으로 단순화했다. 두 정밀도 모두 같은 질문을 사용했고 나머지 실행 조건은 유지했다.

```text
In one sentence, describe only the visible floor areas and any objects covering them. If floor is not visible, say so. Do not infer movement or safety.
```

2차는 FP16/AWQ 모두 다섯 건씩 stop으로 끝났고 일반 문장으로 응답했다. 따라서 1차의 JSON/길이 문제를 AWQ가 항상 설명을 못 하는 것으로 일반화하지 않는다. 프롬프트 언급/열거 형식과 생성 응답의 영향은 의심할 수 있지만 특정 원인을 분리 측정한 실험은 아니다.

### 실제 사진과 응답의 대조

아래 사람 관찰은 원본 사진을 직접 확인한 기록이고 모델 설명/이전 경로 응답과 구분한다. 예시 다섯 장의 자유 설명에 정식 정확도 점수는 부여하지 않았다.

| 번호·채택 경로 | 원본에서 보이는 사실 | 설명 응답에서 확인한 문제 |
| --- | --- | --- |
| 3·차단 의심 | 큰 상자를 든 사람이 중앙·오른쪽을 가리고 녹색 바닥은 좁게 보임 | FP16 전체 설명은 사람·상자를 찾지만 바닥 질문은 가리는 물체가 없다고 함. AWQ는 선반 위 비닐/팔레트를 바닥을 덮는 물체로 연결 |
| 4·차단 의심 | 넓은 빈 전경, 뒤쪽 포크리프트·기둥·노란 구조물 | 큰 물체는 두 정밀도 모두 설명함. 빈 전경과 뒤쪽 공간의 연속성을 어떻게 평가할지는 여전히 불명확 |
| 20·열림 경계 | 넓은 빈 전경, 주로 중후경의 상자·팔레트·사람 | 물체는 설명하지만 빈 공간과 물체가 차지하는 공간을 나누지 않음. 기존 경로 질문은 둘 다 차단 의심으로 오탐 |
| 32·열림 | 중앙 빈 바닥, 양옆 적재물, 끝의 닫힌 셔터 | 바닥을 여러 물건이 덮는다고 일반화하고 빈 중앙/측면을 구분하지 않음. 정면 문까지 볼지의 범위도 섞임 |
| 42·차단 의심 | 빨간 적재물이 있는 카트, 회색 팔레트, 사람, 좁은 바닥 틈 | FP16은 가리는 물체 없음으로 누락. 전체 설명에서는 사람 이동 방향까지 추측. AWQ는 적재물·팔레트를 언급해도 이전 상태 질문은 clear |

4·42번은 이전 초안에서도 애매한 사례였고 채택 정답은 차단 의심이다. 20번은 사용자 확인 열림 경계, 32번은 사용자 확인 열림이다. 닫힌 셔터나 좁은 틈이 보인다고 정답을 임의로 수정하지 않았다. 폭·깊이·실제 이동 가능성은 이 사진만으로 확정하지 않는다.

실제 응답 예시:

- 3번 FP16 바닥 질문: `The floor is green and has no visible objects covering it.`
- 42번 FP16 바닥 질문: `The floor is a smooth, light gray concrete surface with no visible objects covering it.`
- 42번 AWQ 바닥 질문: `The floor is a smooth, gray concrete surface with a slight sheen, and it is covered by a large, red plastic crate and a gray pallet.`
- 42번 FP16 전체 설명 중: `The person is moving from the right side of the image toward the left.` 정지 사진의 이동 추측이며 금지 지시도 어겼다.

### 측정 지연과 해석 제한

| 진단 질문·정밀도 | 요청 / 정상 종료 | 평균 초 | 최소~최대 초 | 1초 이하 |
| --- | --- | --- | --- | --- |
| 전체 설명·FP16 | 5 / 5 | 3.280 | 3.037~3.746 | 0/5 |
| 전체 설명·AWQ | 5 / 0 | 3.679 | 3.426~4.059 | 0/5 |
| 바닥 한 문장·FP16 | 5 / 5 | 1.510 | 1.242~2.038 | 0/5 |
| 바닥 한 문장·AWQ | 5 / 5 | 1.275 | 1.013~1.535 | 0/5 |

지연은 이미지 읽기·해시·Base64 입력 구성·네이티브 GPU chat·설명 종료 검증을 포함한다. 엔진 준비·결과 저장·RAG·상태/AI Event·IPC/ACS는 제외한다. 설명 길이도 다르므로 이를 운영 상태 출력 지연이나 순수 양자화 속도 효과로 비교하지 않는다. 1차→2차 평균 입력은 정밀도별 같은 값으로 688→634토큰, 생성은 EOS 포함 FP16 67.4→26.0·AWQ 128.0→32.8토큰이다. AWQ 1차는 잘린 실패 응답의 시간이다.

두 엔진 chat_template.jinja는 SHA-256이 같았다. tokenizer.json/config는 바이트가 다르고 병합 목록 직렬화·ByteLevel trim_offsets·decoder 플래그·설정 필드 차이가 있다. 어휘·형식 정규화한 병합·추가 토큰·normalizer·post_processor는 같았다. 각 이미지의 SDK 입력 토큰 수는 두 정밀도에서 같지만 ID 정합까지 확인한 것은 아니다. 별도 Python tokenizers가 가상환경에 없어 그 검사는 하지 않았고 새 설치나 엔진 수정은 하지 않았다. 파일 차이나 양자화 하나를 응답 차이의 원인으로 단정하지 않는다.

### 재현·검증·다음 판단

```bash
cd /home/hana/Desktop/vlm
.venv-edgellm/bin/python scripts/test_edgellm.py \
  --image-manifest data/evaluation50/manifest.json --image-numbers 3 4 20 32 42 \
  --precision fp16 --output-format scene_description --diagnostic-question floor \
  --max-image-tokens 768 --max-new-tokens 128 --profile-stages \
  --output-dir results/edgellm_floor_diagnostic_new
```

전체 설명은 --diagnostic-question overview 또는 옵션 생략이다. AWQ는 --precision int4_awq --checkpoint models/qwen3vl2b_int4_awq_128로 바꾸고 다른 새 결과 폴더를 사용한다. --omit-visibility나 JSON 제약 옵션은 함께 넣지 않는다. 이 설명 진단을 기존 경로 채점기에 넣지 않는다.

기존 scripts/test_edgellm.py에 자유 설명·다섯 번호 선택·질문 선택만 추가하고 evaluation/test_semantic.py에 네 개 테스트를 추가했다. 기본 original·네 상태 FP16 JSON, 공통 시멘틱 코드·평가기·실험 행렬 실행기·GT·manifest·모델/엔진·패키지는 바꾸지 않았다. PC·젯슨 115개 테스트 중 96개 통과, PyTorch 의존 19개 생략이다.

두 진단의 원본 총 22개 파일을 PC로 가져와 SHA-256을 확인했다. 20요청의 다섯 이미지 순서·원본 이미지 해시·캐시 미사용 가능 조건·JSON/CSV 개수·생성 토큰 수·정상/길이 종료를 대조했다. 각 진단 내부의 전후 소스/정답/목록과 전력은 같고, 두 진단 사이에는 바닥 질문 옵션과 테스트만 추가했다. 승인 GT의 SHA-256도 그대로다. 실패 로그는 삭제하거나 정상으로 보정하지 않았다.

결론은 **객체 인식·공간 관계 설명·경로 판정 기준/범위가 함께 흔들린다**는 것이다. 주요 객체를 전혀 못 보는 상황은 아니지만 인식이 완벽하다거나 문구만 고치면 해결된다는 근거도 없다. 다음에는 이미지/정답을 그대로 두고 빈 전경과 이어지는 이동 공간의 차이를 사진 예시로 명시해 짧은 상태 출력에서 검증하는 것이 타당하다. 설명을 운영 출력에 넣거나 RAG·새 판정 기준을 이번에 적용하지 않았다. 전체 1초·RAG·현장 안전성은 여전히 미검증이고 Word는 수정하지 않았다.

원본: [전체 설명 진단](../results/edgellm_scene_diagnosis_20261013/summary.json), [바닥 질문 진단](../results/edgellm_floor_diagnosis_20261013/summary.json), [FP16 바닥 질문 전문](../results/edgellm_floor_diagnosis_20261013/fp16/predictions.json), [AWQ 바닥 질문 전문](../results/edgellm_floor_diagnosis_20261013/awq/predictions.json), [사진별 관찰·응답·해석 기록](../results/edgellm_floor_diagnosis_20261013/manual_review.json).

## 경로 판단에 하단 50퍼센트 중심 문장 추가

### 비교 조건과 결론

직전 경로 상태 단어 실험 path_only_v1의 전문을 보존하고, 하단 50%를 중심으로 경로를 판단하라는 한 문장만 끝에 추가했다. 이번 path_lower50_v1은 이미지를 자르거나 하단만 별도 인코딩하는 실험이 아니다. 운영 기본 original·네 상태 FP16 JSON도 변경하지 않았다.

같은 50장·승인 정답·이미지 순서, Qwen3-VL-2B-Instruct 고정 리비전, 기존 TensorRT Edge-LLM 0.11.0 FP16/AWQ 엔진, Orin NX 16GB·40W 전력 모드 4를 유지했다. 이미지/출력 토큰 상한 768/128, temperature=0·top_k=-1·seed=0·reuse_context=False·배치 1, 경로 상태 단어 출력·생성 문법·파서·사람/장비 정의·시야 생략 조건도 같다. 정밀도별 세 독립 프로세스에서 50장씩 실행했고 모두 정상 종료했으며 각 정밀도의 세 회차 응답은 같았다. 총 300요청이며 독립 300장 평가가 아니다.

수정 전은 results/edgellm_path_prompt_v1_20261013/matrix의 과거 실측을 재사용했다. 이번에 그 조건을 동시에 재실행한 A/B는 아니며, 기본 original 상태 단어 결과나 자유 설명 진단을 baseline으로 쓰지 않았다. FP16은 오탐이 크게 줄었지만 unknown에 치우쳤고 차단 검출이 줄었다. AWQ도 경로 일치와 차단 검출이 감소했다. **이번 문장 추가는 개선안으로 채택하지 않는다.**

### 수정 전후 프롬프트

실제 수정 전 전문이다. 출력은 경로 하나지만 기존 사람·장비 정의도 그대로 입력된다.

```text
Observe this warehouse image. Return ONLY one path state word: clear, blocked_suspected, unavailable, or unknown. Output path only, not people or equipment. No spaces, JSON, arrays, reason or explanation. Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.
people: present if a person is clearly visible; not_observed if none is seen in readable regions; unknown if important regions cannot be assessed.
equipment: present if transport equipment (pallet jack, forklift, AMR, cart or other transport vehicle) is visible; not_observed if none is seen in readable regions; unknown if its presence cannot be assessed. Fixed racks/machines, boxes and pallets alone are not transport equipment.
path: judge the visible onward travel space, not the presence of objects. clear if a visible open floor passage continues ahead or alongside people, equipment or cargo. blocked_suspected only if identifiable people, equipment or cargo close the onward passage and no open continuation is visible. An object beside an open passage is not a blockage. Do not assume the route must cross racks, stored goods or a wall behind an open floor area. A small isolated patch of empty foreground is not sufficient evidence of an open continuation. unavailable if blur, darkness or occlusion prevents assessment and an identifiable blocking object is not established; unknown if no travel space is identifiable or evidence is insufficient. Judge visible obstruction only, not physical traversability, safety or a motion command.
```

수정 후는 위 전문 끝에 공백 하나와 다음 한 문장만 덧붙인 것이다. 그 밖의 단어·구두점·줄바꿈은 바꾸지 않았다.

```text
Focus path assessment on the lower 50% of the image; use the upper half only as context for object identification and spatial continuity.
```

뜻은 “경로 판단은 이미지 하단 50%를 중심으로 하고 상단은 물체 식별과 공간 연결의 보조 정보로만 사용한다”이다. 두 정밀도에서 같은 문장을 썼고 전체 전후 전문을 [실측 프롬프트 비교 JSON](../results/edgellm_path_lower50_20261013/prompt_comparison.json)에 저장했다. 생성 문법은 전후 모두 `(clear|blocked_suspected|unavailable|unknown)`이며 정답 상태를 강제하지 않는다. 이 지시는 모델의 실제 주의 영역이나 ROI 준수를 보장하지 않는다.

### 차단 누락과 오탐

정답은 clear 40·blocked_suspected 6·unknown 2·unavailable 2장이다. 차단을 clear로 답한 누락과 unknown/unavailable 미판정을 구분한다. 미판정을 clear로 합치거나 정답으로 인정하지 않는다.

| 조건 | 전체 경로 일치 /50 | 차단 검출 /6 | 차단→clear /6 | 차단→unknown /6 | 차단→unavailable /6 | 열린 경로 차단 오탐 /40 | 열린 경로 unknown /40 | 열린 경로 unavailable /40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 수정 전 | 8 | 5 | 0 | 1 | 0 | 16 | 22 | 0 |
| FP16 하단 중심 | 7 | 3 | 0 | 3 | 0 | 1 | 36 | 0 |
| AWQ 수정 전 | 17 | 5 | 1 | 0 | 0 | 25 | 2 | 1 |
| AWQ 하단 중심 | 14 | 4 | 1 | 0 | 1 | 22 | 3 | 5 |

FP16의 전체 응답 unknown은 24→42장, blocked_suspected는 23→4장, clear는 3→4장이다. 열린 정답의 clear 일치는 2→3장에 그쳤다. 열린 오탐 16→1 감소 중 한 장(1번)만 clear로 바뀌었고 14장은 unknown으로 바뀌었다. 차단 정답 24·46번도 blocked_suspected에서 unknown으로 바뀌었다. 따라서 오탐 감소를 열린 경로 인식의 대폭 개선으로 해석하지 않는다.

AWQ는 전체 응답 blocked_suspected 33→29·clear 14→12·unknown 2→3·unavailable 1→6장이다. 열린 정답의 clear 일치는 12→10장으로 줄었고, 열린 정답 8·18번은 새 차단 오탐이 됐다. 기존 오탐 26·28번은 unknown, 32·35·48번은 unavailable로 바뀌었다. 차단 정답 3번도 unavailable로 바뀌었다. 확인 불가 정답 11·41번은 계속 blocked_suspected여서 unavailable 증가가 확인 불가 인식 개선을 뜻하지 않는다.

차단 정답 여섯 장의 실제 전후 응답이다. B/C/U/X는 표에서만 쓰는 축약이며 실제 출력은 상태 단어다.

| 번호 | FP16 수정 전→하단 중심 | AWQ 수정 전→하단 중심 |
| --- | --- | --- |
| 3 | B→B | B→X |
| 4 | U→U | B→B |
| 24 | B→U | B→B |
| 42 | B→B | C→C |
| 45 | B→B | B→B |
| 46 | B→U | B→B |

FP16의 남은 열린 경로 차단 오탐은 36번이다. AWQ는 2·8·9·12·14·15·17·18·19·20·22·23·25·27·31·33·36·38·39·40·43·44번이다. 사용자 확인 열림 20·25·26·31·32·34번과 기존 경계/애매 사례 정답은 변경하지 않았다. 모든 변경 번호·정답·전후 응답과 혼동행렬은 [검증 JSON](../results/edgellm_path_lower50_20261013/verification.json)에 있다.

### 속도와 생성 토큰

| 조건 | 평균 초 | p95 초 | 최대 초 | 1초 이하 /150 | 1초 초과 /150 |
| --- | --- | --- | --- | --- | --- |
| FP16 수정 전 | 0.626 | 0.911 | 1.026 | 144 | 6 |
| FP16 하단 중심 | 0.580 | 0.880 | 1.040 | 147 | 3 |
| AWQ 수정 전 | 0.639 | 0.974 | 1.013 | 145 | 5 |
| AWQ 하단 중심 | 0.641 | 0.952 | 1.021 | 147 | 3 |

FP16 평균은 약 46ms·7.4% 감소했지만 최대는 늘었고 정확도도 낮아졌다. AWQ 평균은 약 2ms·0.4% 늘어 평균 속도 개선은 없다. 새 조건 1초 초과는 FP16 3번과 AWQ 10번의 세 회차씩이다. 평균뿐 아니라 초과·최대도 봐야 하며 모든 호출 1초 이내를 보장하지 않는다.

평균 입력은 두 정밀도 모두 933.52→961.52토큰으로 28토큰 늘었다. 이미지를 자르지 않아 이미지 입력은 동일하다. 평균 생성(EOS 포함)은 FP16 3.38→2.24·AWQ 4.00→3.86토큰이다. FP16은 짧은 unknown 응답이 많아져 생성량이 줄었으므로 같은 판단 품질에서의 가속 실험으로 볼 수 없다. GPU 시각 인코더/prefill/decode 분해는 이번에 측정하지 않았다.

측정 범위는 이미지 읽기·해시·Base64 입력·native GPU 추론·경로 단어 검증이며 첫 요청도 포함한다. 엔진 준비·결과 저장·사람/장비 상태 출력·AI Event·RAG·IPC/ACS는 제외한다. RAG 포함 전체 1초 요구사항 충족 검증이 아니다.

### 실행 방법과 검증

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

단일 이미지에서는 scripts/test_edgellm.py에 --image, --output-format path_word --prompt-variant path_lower50_v1 --omit-visibility --path-assessment visible_scene을 지정하고 기존 정밀도/체크포인트/토큰 상한을 유지한다. 새 결과 폴더를 사용하고 JSON 전용 옵션은 넣지 않는다. 원본 이미지 크롭·ROI 입력·설명 추가는 없다.

기존 네 코드 파일만 수정했다. src/semantic.py는 한 문장 추가 버전, scripts/test_edgellm.py는 경로 단어 출력의 버전 선택, evaluation/run_edgellm_experiment.py는 직전 동일 출력 baseline과의 조건/한 문장 불변 검사, evaluation/test_semantic.py는 원본·문법 보존과 잘못된 조건/추가 문구 거부를 담당한다. PC·젯슨 117개 테스트 중 98개 통과, PyTorch 의존 19개 생략이다. 평가기·공통 파서/이벤트 규칙·이미지/GT·패키지·모델/엔진·전력 설정은 바꾸지 않았다.

새 matrix 24개 파일을 PC로 가져와 SHA-256을 확인했다. 300건의 실제 토큰/EOS·stop 종료·CSV·이미지 해시/순서·혼동행렬·지연을 재계산하고 전후 소스/정답/목록·40W mode 4 불변을 확인했다. 정밀도별 기존 엔진·출력 문법·메타데이터 동일성과 수정 후 전문=직전 전문+추가 한 문장 검사가 통과했다. 결과를 덮어쓰거나 미판정을 정상 열림으로 보정하지 않았다.

하단 50% 중심 지시는 이번 조건에서 품질 개선을 입증하지 못해 미채택 비교 옵션으로 남긴다. 사진의 실제 공간 관계와 판단 영역 정의를 더 명확히 하는 후속 검증은 필요하지만 이번 결과만으로 ROI 크롭이나 RAG의 효과를 예측하지 않는다. 기본 original·네 상태 FP16 JSON을 유지했고 Word 문서는 수정하지 않았다.

원본: [최종 비교](../results/edgellm_path_lower50_20261013/matrix/summary.json), [300건 응답·정답·지연](../results/edgellm_path_lower50_20261013/matrix/all_responses.csv), [전후 프롬프트 전문](../results/edgellm_path_lower50_20261013/prompt_comparison.json), [검증·변경 사례](../results/edgellm_path_lower50_20261013/verification.json).

## 경로 원본에서 사람 장비 정의 두 줄 제거

### 유지 조건과 결론

원본 경로 상태 단어 프롬프트 original에서 people/equipment 정의 두 줄만 삭제한 path_no_aux_v1을 비교했다. 경로 본문·출력 헤더·허용 상태·생성 문법·파서는 바꾸지 않았다. path_only_v1이나 하단 50% 추가 버전을 기반으로 하지 않았고 크롭·ROI·설명·탐지 결과·RAG도 넣지 않았다. 원본 50장·승인 정답은 그대로다.

Qwen3-VL-2B-Instruct 고정 리비전, 기존 TensorRT Edge-LLM 0.11.0 FP16/AWQ 엔진, Orin NX 16GB·40W 전력 모드 4, 768/128 이미지/출력 토큰 상한, temperature=0·top_k=-1·seed=0·reuse_context=False·배치 1·시야 생략 조건을 유지했다. 정밀도별 독립 프로세스에서 모델을 한 번 로드해 50장씩 세 회차 실행했다. 조건 순서는 회차별 회전했고 모든 요청은 고유 이미지의 첫 처리다. 각 회차 첫 요청도 지연에 포함했다.

새 300건 모두 정상 출력됐고 세 회차 응답은 정밀도별로 같았다. 수정 전은 results/edgellm_path_word_20261013/matrix의 과거 실측 재사용이며 동시 A/B 재실행은 아니다. 경로 일치·열린 경로 오탐·측정 지연은 개선됐지만 FP16은 차단 누락이 새로 생겼고 AWQ는 기존 차단 세 장을 계속 놓쳤다. 두 정밀도 모두 unknown/unavailable을 출력하지 않았다. **후속 비교 후보로 보존하되 운영 기본값은 바꾸지 않는다.**

### 입력과 수정 전후 프롬프트

기존 manifest의 JPEG 원본을 image_url Base64 data URI로, 영어 프롬프트를 text로 넣은 단일 user 메시지다. 정답·예시 응답·탐지 박스는 입력하지 않았다. 아래 두 줄만 원본 입력에서 삭제했다.

```text
people: present if a person is clearly visible; not_observed if none is seen in readable regions; unknown if important regions cannot be assessed.
equipment: present if transport equipment (pallet jack, forklift, AMR, cart or other transport vehicle) is visible; not_observed if none is seen in readable regions; unknown if its presence cannot be assessed. Fixed racks/machines, boxes and pallets alone are not transport equipment.
```

수정 후 실제 전문이다. 수정 전은 아래 출력 헤더와 path 줄 사이에 위 두 줄이 있었으며 그 밖의 문구/구두점/줄바꿈은 같다.

```text
Observe this warehouse image. Return ONLY one path state word: clear, blocked_suspected, unavailable, or unknown. Output path only, not people or equipment. No spaces, JSON, arrays, reason or explanation. Use visible evidence only; do not guess hidden objects, movement, intent, distance or safety.
path: assess whether the visible onward travel space is blocked. blocked_suspected if identifiable people, equipment or cargo visibly obstruct the travel space and no open continuation can be identified; clear if an open onward route is visibly identifiable; unavailable if blur, darkness or occlusion prevents route assessment without enough evidence to identify a blocking object; unknown if no travel space is identifiable or evidence is insufficient. An object beside the route or its presence alone does not imply blockage. Assess visible obstruction only, not physical traversability, safety or a motion command.
```

FP16/AWQ 입력은 같고 생성 문법도 전후 동일한 `(clear|blocked_suspected|unavailable|unknown)`이다. 네 상태를 허용하며 정답이나 clear만 강제하지 않는다. 실제 응답·성공/실패·토큰 ID·EOS·JSON/CSV를 저장하고 경로 단어만 파싱했다. 사람/장비 상태·시멘틱 JSON·AI Event를 생성하지 않았다. [전후 전문](../results/edgellm_path_no_aux_20261013/prompt_comparison.json)은 실측 메타데이터에서 가져온 것이다.

### 경로 일치와 차단 누락 및 오탐

동일 50장의 개발용 경로 정답은 clear 40·blocked_suspected 6·unknown 2·unavailable 2다. 반복 세 회차는 같은 응답이므로 아래 품질 수치는 50장 한 회차 기준이며 독립 150장 정확도가 아니다.

| 조건 | 경로 일치 /50 | 열린 경로 clear 일치 /40 | 차단 검출 /6 | 차단→clear 누락 /6 | 차단→unknown /6 | 열린 경로 차단 오탐 /40 |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 원본 | 8 | 3 | 5 | 0 | 1 | 30 |
| FP16 정의 제거 | 35 | 31 | 4 | 2 | 0 | 9 |
| AWQ 원본 | 33 | 30 | 3 | 3 | 0 | 10 |
| AWQ 정의 제거 | 43 | 40 | 3 | 3 | 0 | 0 |

FP16은 열린 경로를 더 많이 clear로 답했고 오탐/unknown이 줄었지만, 차단 42·45번을 blocked_suspected에서 clear로 바꿨다. 4번은 unknown에서 blocked_suspected로 바꿔 새로 맞혔다. 전체 응답은 clear 35·blocked_suspected 15장이고 unknown/unavailable은 없다. 남은 열린 정답 차단 오탐은 15·20·25·26·28·38·40·47·48번이다.

AWQ는 열린 정답 40장을 모두 clear로 답해 기존 열림 차단 오탐 10장이 해소됐다. 그러나 차단 4·42·45번의 clear 누락은 그대로다. 전체 응답은 clear 46·blocked_suspected 4장이고 unknown/unavailable은 없다. unknown 정답 10·50번을 둘 다 clear, unavailable 정답 11번은 blocked_suspected·41번은 clear로 답했다. 전체 일치 43/50만으로 차단 검출이나 판단 불가 처리까지 해결했다고 볼 수 없다.

차단 정답 여섯 장의 전후 응답이다. B/C/U는 표의 축약이고 실제 출력은 상태 단어다.

| 번호 | FP16 원본→정의 제거 | AWQ 원본→정의 제거 |
| --- | --- | --- |
| 3 | B→B | B→B |
| 4 | U→B | C→C |
| 24 | B→B | B→B |
| 42 | B→C | C→C |
| 45 | B→C | C→C |
| 46 | B→B | B→B |

unknown/unavailable 정답 네 장은 두 새 조건에서 모두 불일치했다. 판단 불가를 강제로 clear로 바꾸는 후처리는 없고 모델이 해당 상태를 생성하지 않은 결과다. 조건별 혼동행렬과 모든 변경 번호/응답은 [검증 JSON](../results/edgellm_path_no_aux_20261013/verification.json)에 있다. 정답을 복수 인정하거나 수정하지 않았다.

### 지연과 입력 및 생성량

| 조건 | 평균 초 | p95 초 | 최대 초 | 1초 이하 /150 | 1초 초과 /150 |
| --- | --- | --- | --- | --- | --- |
| FP16 원본 | 0.646 | 0.969 | 1.005 | 146 | 4 |
| FP16 정의 제거 | 0.570 | 0.867 | 0.995 | 150 | 0 |
| AWQ 원본 | 0.598 | 0.956 | 0.996 | 150 | 0 |
| AWQ 정의 제거 | 0.555 | 0.885 | 0.955 | 150 | 0 |

FP16 평균은 약 76ms·11.7%, AWQ는 약 43ms·7.3% 줄었다. 이번 300건 경로 단독 측정은 모두 1초 이내였지만 최대값은 FP16 약 0.995·AWQ 0.955초여서 RAG·전체 상태·이벤트 등을 포함하는 모든 호출의 1초 보장은 아니다. 과거 실측과의 비교여서 미세한 실행 환경 변동 효과까지 분리한 값도 아니다.

평균 입력은 두 정밀도 모두 892.52→802.52로 90토큰 감소했다. 이미지와 시각 토큰 설정은 같으며 텍스트 정의만 삭제했다. 평균 생성(EOS 포함)은 FP16 4.34→2.90·AWQ 2.96→2.24토큰으로 줄었다. 출력 상태 분포도 바뀌었기 때문에 입력 축약만의 순수 속도 효과로 단정하지 않는다. GPU vision/prefill/decode의 별도 분해는 이번에 하지 않았다.

지연은 이미지 읽기·해시·Base64 구성·native GPU chat·경로 단어 검증을 포함한다. 엔진 준비·결과 저장·사람/장비 상태 출력·AI Event·RAG·IPC/ACS는 제외한다. 내용 정확도·장시간 처리·실제 카메라 및 안전성 검증은 별도다.

### 재현과 변경 파일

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

단일 이미지는 scripts/test_edgellm.py에 --image·--output-format path_word --prompt-variant path_no_aux_v1 --omit-visibility --path-assessment visible_scene을 사용한다. 정밀도/체크포인트/상한은 동일하게 지정하고 새 결과 폴더를 쓴다. JSON 전용 옵션과 함께 사용하지 않는다. 원본 재현은 --prompt-variant original이다.

기존 세 코드 파일만 수정했다. scripts/test_edgellm.py는 보조 정의 삭제 옵션, evaluation/run_edgellm_experiment.py는 원본 경로 단어 baseline과 허용한 삭제만 발생했는지 검사, evaluation/test_semantic.py는 경로/헤더/문법 보존·잘못된 조합/추가 문구 거부를 담당한다. src/semantic.py·평가기·파서/이벤트 규칙·데이터·패키지·모델/엔진·전력 설정은 변경하지 않았다. PC·젯슨 119개 테스트 중 100개 통과, PyTorch 의존 19개 생략이다.

새 matrix 24개 파일을 PC로 가져와 SHA-256을 확인했다. 300건 토큰 ID/EOS·stop 종료·CSV·이미지 해시/순서·반복 응답·혼동행렬·평균/p95/최대/초과를 대조했다. 전후 소스/승인 정답/manifest·40W mode 4는 불변이며 같은 정밀도별 엔진·출력 헤더·경로 전문·문법·메타데이터 유지와 사람/장비 정의 두 줄만 삭제 검사가 통과했다.

이 실험은 보조 정의를 제거한 경로 단독 비교가 품질/지연에 영향을 준다는 근거지만, 사람·장비까지 한 번에 출력해도 같은 개선을 얻는다는 근거는 아니다. 차단 누락과 판단 불가 처리 개선이 남아 있어 운영 기본 original·네 상태 FP16 JSON은 유지한다. YOLO 보조 입력이나 RAG를 이번에 추가 구현하지 않았고 Word 문서도 수정하지 않았다.

원본: [최종 비교](../results/edgellm_path_no_aux_20261013/matrix/summary.json), [300건 응답·정답·지연](../results/edgellm_path_no_aux_20261013/matrix/all_responses.csv), [수정 전후 프롬프트 전문](../results/edgellm_path_no_aux_20261013/prompt_comparison.json), [검증·혼동행렬·변경 사례](../results/edgellm_path_no_aux_20261013/verification.json).






