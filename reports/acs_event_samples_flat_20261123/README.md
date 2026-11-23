# VLM → ACS 이벤트 JSON 샘플 flat (2026-11-23, 기본 전송 형식)

> 11/23 확정. 실제 ACS에 이 값의 예시 네 건(F1~F4, `delivery_id`만 다름)을 포함해 16건이 저장됐다(총괄 확인). still_blocked는 그 16건에 없다.

계약서: `reports/ACS_이벤트_필드_2026-11-18.md`의 "flat 형식". 처음에 실제 ACS가 받은 v1 최소판에 `event_id`와 `image_raw_png_b64`(원본 사진) 두 필드를 더한 모양이다.
모든 kind가 같은 15개 키이고, 값이 없으면 null이다(키는 빠지지 않는다). 변환은 `scripts/event_forwarder.to_acs_flat`(`--schema flat`, launch `acs_schema:=flat`, 기본).

## 출처

- 2026-11-23 13:53~14:13 노트북 시험에서 개발 PC 가짜 ACS가 v2로 받은 기록(`results/acs_mock_20261123_v2/events.jsonl`)을 `to_acs_flat`으로 바꾼 것이다.
  값·사진 바이트·`delivery_id`는 그때 보낸 것과 같다. 본문은 총괄의 예시 F1~F4와 `delivery_id`만 다르고 나머지는 같다.

## 파일

| 파일 | kind | 받은 번호 | 크기(B) | 설명 |
|---|---|---|---|---|
| `abnormal.json` | abnormal | #18 | 745,293 | 4B 이상 판단. 한국어 문장, 4B 대상(`target`), 사진 두 장 |
| `blocked.json` | blocked | #1 | 778,540 | 막힘 path-2872cc6d-2. 설명이 아직 없어 문장은 null. `target`은 막은 물체 중 가장 가까운 것. 사진 두 장 |
| `blocked_detail.json` | blocked_detail | #2 | 544 | 위 막힘의 4B 설명 |
| `cleared.json` | cleared | #3 | 405 | 위 막힘 풀림 |
| `still_blocked_format_example.json` | still_blocked | — | 411 | **형식 예시(실측 아님)**. blocked.json 막힘이 30초 더 이어졌다고 가정 |
| `*_short.json` | | | 0.4–0.7 K | 읽기용: 사진 base64만 줄임(`iVBORw0KGgoA…(base64 N자)`) |

## 보내 보기

보내는 도구는 기본이 dry-run이다(보내지 않고 요약만). 실제로 보낼 때만 `--send`를 붙인다.

```bash
python3 scripts/send_event_once.py reports/acs_event_samples_flat_20261123/cleared.json --url http://192.168.0.177/api/acs/v1/vlm/events --acs-token-file ~/.config/vlm/acs_token
```

같은 파일을 다시 보내면 `serial_number` + `delivery_id`가 같아 중복으로 걸러질 수 있다. 다시 보낼 때는 `--new-delivery-id`.
