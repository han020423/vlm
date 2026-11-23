# VLM → ACS 이벤트 JSON 샘플 v1 (2026-11-23) — 대체됨

> **v1, 대체됨.** 11/23 v2 통합 형식으로 바뀌었다. 새 샘플은 `reports/acs_event_samples_v2_20261123/`, 계약서는 v2.0. 이 폴더는 v1 기록으로만 남긴다.

계약서: `reports/ACS_이벤트_필드_2026-11-18.md`(v1.0). 이 폴더의 본문은 VLM이 실제로 보낸 이벤트 그대로다(사진 포함, 실제 전송 크기).
ACS 개발자는 아래 curl로 그대로 POST해서 받기 시험을 할 수 있다.

## 출처

- 2026-11-23 08:57~09:13 종합 시험 2회, VLM 커밋 382168a, 노트북 IPC(amr 기록 재생) + 실제 Jetson(4B), 리프트형 설정(`HANA_AI` / `HA-AMR-001`)
- 개발 PC 가짜 ACS(`tools/acs_mock/server.py`)가 받은 22건 중 종류별로 하나씩(`results/acs_mock_20261123/events.jsonl`의 번호).
  가짜 ACS는 사진을 따로 저장하므로(`images/<번호>.png`, `<번호>_raw.png`) 그 PNG를 다시 base64로 넣어 보낸 본문과 같게 만들었다(사진 바이트 일치 확인).

## 파일

| 파일 | 종류 | 받은 번호 | 크기 | 설명 |
|---|---|---|---|---|
| `blocked.json` | blocked | #3 | 703 KB | 등록 물체 kiosk 2개가 0.7 m 앞을 막음. 4B 설명(`detail`)·한국어·사진 두 장(`image_source`/`image_overlay` amr) |
| `cleared.json` | cleared | #4 | 0.4 KB | 위 막힘이 풀림(전체 9.7초) |
| `blocked_detail.json` | blocked_detail | #8 | 0.9 KB | 다른 막힘의 4B 설명(나중에 옴)·한국어 |
| `abnormal.json` | abnormal | #22 | 732 KB | 옆으로 넘어진 의자(대상 1.77 m, 2B item)·한국어·사진 두 장 |
| `still_blocked_format_example.json` | still_blocked | — | 0.4 KB | **형식 예시(실측 아님)**. 이번 시험에 없어서 `src/blocking.py` 형식에 `blocked.json` 막힘이 30초 더 이어졌다고 가정한 값 |
| `*_short.json` | | | 1–2 KB | 읽기용: 같은 본문에서 사진 base64만 줄임(`iVBORw0KGgo…(base64 N자)`) |

사진: PNG 512×384, 한 장 약 250–290 KB → base64 두 장으로 이벤트 하나 약 700–750 KB.

## 보내 보기

```bash
curl -X POST -H "Content-Type: application/json" --data @blocked.json http://192.168.0.177/api/acs/v1/vlm/events
```

다른 파일도 같은 방식(`--data @abnormal.json` 등). VLM은 2xx 응답을 받으면 보낸 것으로 본다.
같은 파일을 다시 보내면 `serial_number` + `delivery_id`가 같으므로 ACS는 중복으로 걸러야 한다.
