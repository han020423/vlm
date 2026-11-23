"""가짜 ACS 서버(11/17 시험용, 파이썬 기본 라이브러리만). VLM 이벤트를 받아 저장하고 HTML 표로 보여 준다.

POST /events 또는 /api/acs/v1/vlm/events(실제 개발 ACS와 같은 경로, 11/20) : 이벤트 JSON(scripts/event_forwarder.py가 보냄). image_png_b64는 images/<번호>.png로 따로 저장한다.
GET  /       : 받은 이벤트 표(최신이 위, 2초마다 새로 고침). 사진은 작게, 누르면 원본.
GET  /images/<파일> : 저장한 사진.
실행(개발 PC): python tools/acs_mock/server.py --port 8080 --out results/acs_mock_<날짜>
"""
import argparse
import base64
from datetime import datetime
import hmac
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

POST_PATHS = ('/events', '/api/acs/v1/vlm/events')  # 실제 개발 ACS: POST http://192.168.0.177/api/acs/v1/vlm/events (11/20 회신)
KINDS = {'blocked': '막힘', 'still_blocked': '계속 막힘', 'cleared': '막힘 해제', 'blocked_detail': '막힘 설명(4B)', 'abnormal': '이상(4B)'}


class Store:
    def __init__(self, out):
        self.out = Path(out)
        (self.out / 'images').mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.rows = []
        self.log = (self.out / 'events.jsonl').open('a', encoding='utf-8', buffering=1)

    def add(self, event):
        with self.lock:
            n = len(self.rows) + 1
            row = dict(n=n, received=datetime.now().isoformat(timespec='milliseconds'), event=event, image=None, image_raw=None)
            # 사진은 파일로 빼고 이벤트에는 남기지 않음. v2(11/23): image.post_png_b64·raw_png_b64, v1: image_png_b64·image_raw_png_b64
            photo = event.get('image') if isinstance(event.get('image'), dict) else {}
            for field, v2, key, suffix in (('image_png_b64', 'post_png_b64', 'image', ''), ('image_raw_png_b64', 'raw_png_b64', 'image_raw', '_raw')):
                image = event.pop(field, None) or photo.pop(v2, None)
                if image:
                    name = f'{n:05d}{suffix}.png'
                    (self.out / 'images' / name).write_bytes(base64.b64decode(image))
                    row[key] = name
            self.rows.append(row)
            self.log.write(json.dumps(row, ensure_ascii=False) + '\n')
            return n

    def page(self):
        with self.lock:
            rows = list(self.rows)
        counts = {}
        for r in rows:
            counts[r['event'].get('kind')] = counts.get(r['event'].get('kind'), 0) + 1
        e = html.escape
        out = ['<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="2">',
               '<title>ACS 이벤트</title></head><body>', f'<h3>ACS 이벤트 수신 ({len(rows)}건)</h3>',
               '<p>' + ' / '.join(f'{e(KINDS.get(k, str(k)))} {v}' for k, v in counts.items()) + '</p>',
               '<table border="1" cellpadding="4" cellspacing="0">',
               '<tr><th>#</th><th>받은 시각</th><th>기체</th><th>이벤트 시각(time)</th><th>종류</th><th>이벤트 번호</th><th>막힘</th><th>물체</th><th>4B 판단</th><th>사진</th></tr>']
        for r in reversed(rows):
            ev = r['event']
            v2 = ev.get('schema_version') == 2  # 11/23 통합 형식: description·block·objects(role)·image 묶음
            detail = (ev.get('description') if v2 else ev.get('detail') or ev) or {}
            b = (ev.get('block') or {}) if v2 else ev
            block = ' / '.join(t for t in (
                f"앞 {b['nearest_m']} m" if b.get('nearest_m') is not None else None,
                f"틈 {b['widest_gap_m']} m" if b.get('widest_gap_m') is not None else None,
                f"{b['blocked_s']}초" if b.get('blocked_s') is not None else None) if t)
            objects = ', '.join(('대상 ' if o.get('role') == 'target' else '') + str(o.get('class_id') or o.get('kind') or o.get('id'))
                                + (f" ({o['category']})" if o.get('category') else '') for o in ev.get('objects') or [])
            if not objects and isinstance(ev.get('target'), dict):
                t = ev['target']
                objects = str(t.get('kind') or t.get('class_id') or '') + (f" {t['distance_m']} m" if t.get('distance_m') is not None else '')
            if v2:
                photo = ev.get('image') or {}
                extra = [ev.get('level'), f"사진 {photo.get('source')}/{photo.get('overlay')}" if photo else None,
                         f"막힘 중 {ev['related_event_id']}" if ev.get('related_event_id') else None]
                block = ' / '.join(t for t in [block] + extra if t)
            # 한국어(*_ko, 11/20 event_translator)가 있으면 아래에 같이 보임
            # flat(11/23)은 *_ko만 온다
            judge = '<br>'.join(f'{k}: {e(str(detail.get(k) or detail.get(k + "_ko")))}'
                                + (f'<br>&nbsp;&nbsp;→ {e(str(detail[k + "_ko"]))}' if detail.get(k) and detail.get(k + '_ko') else '')
                                for k in ('see', 'implication', 'situation') if detail.get(k) or detail.get(k + '_ko'))
            img = ' '.join(f'<a href="/images/{r[k]}"><img src="/images/{r[k]}" width="160" title="{t}"></a>'
                           for k, t in (('image', '후처리'), ('image_raw', '원본')) if r.get(k))
            robot = ' '.join(str(ev[k]) for k in ('manufacturer', 'serial_number') if ev.get(k)) or '(없음)'
            out.append(f'<tr><td>{r["n"]}</td><td>{e(r["received"][11:])}</td><td>{e(robot)}</td><td>{e(str(ev.get("time") or ""))}</td>'
                       f'<td>{e(KINDS.get(ev.get("kind"), str(ev.get("kind"))))}</td>'
                       f'<td>{e(str(ev.get("event_id") or ev.get("stamp_ns") or ""))}</td><td>{e(block)}</td><td>{e(objects)}</td>'
                       f'<td>{judge}</td><td>{img}</td></tr>')
        out.append('</table></body></html>')
        return '\n'.join(out)


def make_handler(store, token=None):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            data = body if isinstance(body, bytes) else body.encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path not in POST_PATHS:
                return self._send(404, 'not found', 'text/plain; charset=utf-8')
            body = self.rfile.read(int(self.headers.get('Content-Length', 0)))  # 401이어도 본문은 다 읽어야 연결이 끊기지 않음
            if token and not hmac.compare_digest((self.headers.get('Authorization') or '').encode('utf-8', 'replace'), f'Bearer {token}'.encode()):
                print('인증 실패(401)', flush=True)  # 받은 헤더 값은 찍지 않음
                return self._send(401, 'unauthorized', 'text/plain; charset=utf-8')
            try:
                event = json.loads(body.decode('utf-8'))
                if not isinstance(event, dict):
                    raise ValueError('JSON 객체가 아님')
            except (ValueError, UnicodeDecodeError) as exc:
                return self._send(400, f'bad request: {exc}', 'text/plain; charset=utf-8')
            n = store.add(event)
            print(f"받음 #{n} {event.get('kind')} {event.get('event_id') or ''}", flush=True)
            self._send(200, json.dumps(dict(ok=True, n=n)), 'application/json')

        def do_GET(self):
            if self.path in ('/', '/index.html'):
                return self._send(200, store.page(), 'text/html; charset=utf-8')
            if self.path.startswith('/images/'):
                p = store.out / 'images' / Path(self.path[len('/images/'):]).name
                if p.is_file():
                    return self._send(200, p.read_bytes(), 'image/png')
            self._send(404, 'not found', 'text/plain; charset=utf-8')

        def log_message(self, *args):
            pass
    return Handler


def serve(port, out, host='127.0.0.1', token=None):
    store = Store(out)
    server = ThreadingHTTPServer((host, port), make_handler(store, token))
    return server, store


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--out', type=Path, default=Path('results') / ('acs_mock_' + datetime.now().strftime('%Y%m%d_%H%M%S')))
    ap.add_argument('--token-file', type=Path, help='시험용 키 파일: 주면 Authorization: Bearer <키>를 검사해 다르면 401(11/23). 안 주면 검사 안 함')
    a = ap.parse_args()
    token = a.token_file.expanduser().read_text(encoding='utf-8').strip() if a.token_file else None
    if a.token_file and not token:
        ap.error('--token-file이 비어 있습니다')
    server, _ = serve(a.port, a.out, a.host, token)
    print(f'가짜 ACS: http://{a.host}:{a.port}/ | 인증 검사 {"켬" if token else "끔"} | 저장 {a.out.resolve()}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
