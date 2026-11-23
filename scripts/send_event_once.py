#!/usr/bin/env python3
"""이벤트 JSON 파일 하나를 ACS로 한 번 보내 보는 수동 도구(11/23). 기본은 보내지 않고 요약만 보여 준다(dry-run).

키는 event_forwarder와 같게 --acs-token-file(저장소 밖 파일) 또는 환경변수 ACS_TOKEN에서만 읽고, 화면에 찍지 않는다.
찍는 것: 주소, kind, event_id, delivery_id, 크기, 인증 헤더를 붙이는지, (보냈으면) 응답 코드와 응답 본문 앞부분.
같은 파일을 다시 보내면 delivery_id가 같아 ACS가 중복으로 거를 수 있다 → --new-delivery-id(지금 시각 ns로 바꿔 보냄, 파일은 그대로).
실행: python scripts/send_event_once.py reports/acs_event_samples_v2_20261123/cleared.json --url <주소> --acs-token-file ~/.config/vlm/acs_token [--send]
"""
import argparse
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from event_forwarder import make_request, read_token, redact  # noqa: E402


def send(url, data, token, timeout):
    """(HTTP 상태 코드 또는 None, 응답 본문 앞부분 또는 오류 문구). 키는 가린다."""
    try:
        with urllib.request.urlopen(make_request(url, data, token), timeout=timeout) as res:
            return res.status, redact(res.read(2000).decode('utf-8', 'replace'), token)
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, redact(exc.read(2000).decode('utf-8', 'replace'), token)
    except Exception as exc:  # 연결 실패·시간 초과
        return None, redact(f'{type(exc).__name__}: {exc}', token)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('file', type=Path)
    ap.add_argument('--url', required=True)
    ap.add_argument('--acs-token-file', default='', help='ACS 인증 키 파일. 비우면 환경변수 ACS_TOKEN')
    ap.add_argument('--new-delivery-id', action='store_true', help='delivery_id를 지금 시각(ns)으로 바꿔 보냄')
    ap.add_argument('--send', action='store_true', help='실제로 보냄. 없으면 요약만(dry-run)')
    ap.add_argument('--timeout', type=float, default=10.)
    a = ap.parse_args(argv)
    event = json.loads(a.file.read_text(encoding='utf-8'))
    if not isinstance(event, dict):
        ap.error('JSON 객체가 아닙니다')
    if a.new_delivery_id:
        old, event['delivery_id'] = event.get('delivery_id'), str(time.time_ns())
        print(f"delivery_id 바꿈: {old} → {event['delivery_id']}")
    token, source, warnings = read_token(a.acs_token_file)
    for text in warnings:
        print('경고: ' + text)
    data = json.dumps(event, ensure_ascii=False).encode('utf-8')
    print(f"{a.url}\nkind {event.get('kind')} | event_id {event.get('event_id')} | delivery_id {event.get('delivery_id')} | {len(data):,} B | 인증 {source}")
    if not a.send:
        print('dry-run: 보내지 않았습니다(--send를 주면 보냄)')
        return 0
    status, text = send(a.url, data, token, a.timeout)
    note = ' (인증 실패)' if status in (401, 403) else ''
    print(f"응답 {status if status is not None else '없음'}{note} | delivery_id {event.get('delivery_id')} | {len(data):,} B\n{text[:300]}")
    return 0 if status is not None and 200 <= status < 300 else 1


if __name__ == '__main__':
    raise SystemExit(main())
