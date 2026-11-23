# VLM → ACS 이벤트 JSON 샘플 v2 (2026-11-23)

> 지금 기본 전송 형식은 flat이다(`reports/acs_event_samples_flat_20261123/`). v2는 `acs_schema:=2`일 때의 형식이고 실제 ACS 저장을 확인한 16건에 없다.

계약서: `reports/ACS_이벤트_필드_2026-11-18.md`(v2.0). v2는 모든 kind가 같은 모양이다(없는 묶음은 null, 물체는 빈 목록).
이 폴더의 본문은 VLM이 실제로 보낸 이벤트를 v2 변환(`scripts/event_forwarder.to_acs`)으로 바꾼 것이다(사진 포함, 실제 전송 크기).
ACS 개발자는 아래 curl로 그대로 POST해서 받기 시험을 할 수 있다. v1 샘플(`reports/acs_event_samples_20261123/`)은 대체됐다.

## 출처

- 2026-11-23 13:30~13:34 노트북 시험(커밋 345109c, amr 기록 재생 + 실제 Jetson 4B, 리프트형 `HANA_AI` / `HA-AMR-001`)
- 개발 PC 가짜 ACS가 받은 18건(`results/acs_mock_20261123_pm/events.jsonl`, 그때는 v1으로 받음)에 가짜 ACS가 따로 저장한 사진
  (`images/<번호>.png`, `<번호>_raw.png`)을 붙여 v2 `to_acs`로 다시 만들었다. 사진 바이트는 보낸 것과 같다.
- 막힘 path-30469711-12는 **blocked → cleared → blocked_detail** 순서로 왔다(막힘이 먼저 풀리고 4B 설명이 나중에 옴, 345109c).

## 파일

| 파일 | kind | 받은 번호 | 크기(B) | 설명 |
|---|---|---|---|---|
| `blocked.json` | blocked | #12 | 787,508 | 막힘 path-30469711-12, 설명 없이(description null) 감. 막은 물체는 번호만(물체 결과 없음). 사진 두 장 |
| `cleared.json` | cleared | #13 | 684 | 위 막힘 풀림. block에 block_id·blocked_s(전체 막힘 시간)만 |
| `blocked_detail.json` | blocked_detail | #15 | 1,219 | 위 막힘의 4B 설명. **cleared 뒤에 옴** |
| `blocked_with_description.json` | blocked | #10 | 785,726 | 4B 설명이 막힘 전에 나와 blocked의 description에 들어간 경우. 막은 물체 종류·2B 분류(item)·거리 있음 |
| `abnormal.json` | abnormal | #14 | 723,629 | 키오스크·걸레가 통로를 막음(critical). 막힘 path-30469711-13 중이라 related_event_id 있음. 4B 대상 없음(objects []) |
| `still_blocked_format_example.json` | still_blocked | — | 694 | **형식 예시(실측 아님)**. blocked.json 막힘이 30초 더 이어졌다고 가정 |
| `*_short.json` | | | 0.7–1.2 K | 읽기용: 사진 base64만 줄임(`iVBORw0KGgoA…(base64 N자)`) |

사진: PNG 512×384, 한 장 약 260–300 KB → base64 두 장으로 이벤트 하나 약 720–790 KB.

## 보내 보기

```bash
curl -X POST -H "Content-Type: application/json" --data @blocked.json http://192.168.0.177/api/acs/v1/vlm/events
```

다른 파일도 같은 방식. VLM은 2xx 응답을 받으면 보낸 것으로 본다.
같은 파일을 다시 보내면 `serial_number` + `delivery_id`가 같으므로 ACS는 중복으로 걸러야 한다.
