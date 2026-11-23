"""ACS 인증 헤더(scripts/event_forwarder, scripts/send_event_once, 가짜 ACS --token-file, 11/23)의 ROS 없는 단위 검사.

키는 시험용 임의 문자열이다. 헤더 붙음/없음, 파일·환경변수 읽기, 401 구분, 로그·오류·outbox에 키가 안 나옴, dry-run이 안 보냄을 본다.
"""
import contextlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tools' / 'acs_mock'))
import event_forwarder as F  # noqa: E402
import send_event_once as O  # noqa: E402
import server as S  # noqa: E402

KEY = 'unit-test-key-4f9a.Zz_17'  # 시험용 임의 문자열


class Echo(BaseHTTPRequestHandler):
    """받은 요청을 적어 두는 서버. /redirect는 다른 서버로 넘기고, /echo는 받은 Authorization을 본문으로 되돌려 준다."""
    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length', 0)))
        self.server.seen.append((self.path, self.headers.get('Authorization'), self.headers.get('Content-Type')))
        if self.path == '/redirect':
            self.send_response(302)
            self.send_header('Location', self.server.target)
            self.end_headers()
            return
        body = (self.headers.get('Authorization') or '').encode() if self.path == '/echo' else b'{"ok":true}'
        self.send_response(403 if self.path == '/forbidden' else 200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST

    def log_message(self, *a):
        pass


class AcsAuthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.servers = []
        self.echo = self.start(HTTPServer(('127.0.0.1', 0), Echo))
        self.echo.seen = []
        self.url = f'http://127.0.0.1:{self.echo.server_address[1]}'

    def start(self, server):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.servers.append(server)
        return server

    def tearDown(self):
        for s in self.servers:
            s.shutdown()
            s.server_close()
        if hasattr(self, 'store'):
            self.store.log.close()
        self.tmp.cleanup()

    def key_file(self, text=f'  {KEY}\r\n\n', mode=0o600):
        p = self.dir / 'acs_token'
        p.write_bytes(text.encode('utf-8'))
        os.chmod(p, mode)
        return p

    def mock_acs(self):
        server, self.store = S.serve(0, self.dir / 'acs', token=KEY)
        self.start(server)
        return f'http://127.0.0.1:{server.server_address[1]}/api/acs/v1/vlm/events'

    def test_header_present_and_absent(self):
        F.post(self.url + '/a', dict(x=1), token=KEY)
        F.post(self.url + '/b', dict(x=1))
        self.assertEqual(self.echo.seen, [('/a', f'Bearer {KEY}', 'application/json'), ('/b', None, 'application/json')])

    def test_read_token_file_env_and_missing(self):
        token, source, warnings = F.read_token(str(self.key_file()), {})
        self.assertEqual((token, warnings), (KEY, []))  # 앞뒤 공백·줄바꿈 제거
        self.assertNotIn(KEY, source)
        self.assertEqual(F.read_token('', dict(ACS_TOKEN=f' {KEY}\n'))[0], KEY)
        self.assertEqual(F.read_token(str(self.key_file('from-file')), dict(ACS_TOKEN=KEY))[0], 'from-file')  # 파일을 주면 파일만
        self.assertEqual(F.read_token('', {}), (None, '없음', []))  # 없으면 지금처럼 헤더 없이, 경고도 없음
        token, _, warnings = F.read_token(str(self.dir / 'nope'), dict(ACS_TOKEN=KEY))
        self.assertIsNone(token)  # 파일을 줬는데 못 읽으면 환경변수로 넘어가지 않음
        self.assertEqual(len(warnings), 1)
        self.assertIsNone(F.read_token(str(self.key_file(' \n')), {})[0])

    def test_bad_key_text_is_never_shown(self):
        # 줄바꿈·공백·한글이 낀 키, UTF-8이 아닌 파일: 헤더 없이 가고, 경고에 키 내용이 없음
        for bad in (f'{KEY}\nsecond', f'{KEY} tail', f'{KEY}한글'):
            token, source, warnings = F.read_token(str(self.key_file(bad)), {})
            self.assertIsNone(token)
            self.assertNotIn('4f9a', source + ' '.join(warnings))
        p = self.dir / 'acs_token'
        p.write_bytes(KEY.encode() + b'\xff\xfe')
        token, source, warnings = F.read_token(str(p), {})
        self.assertIsNone(token)
        self.assertNotIn('4f9a', source + ' '.join(warnings))

    @unittest.skipUnless(os.name == 'posix', '파일 권한은 posix에서만')
    def test_open_permission_warning(self):
        self.assertEqual(F.read_token(str(self.key_file(mode=0o600)), {})[2], [])
        token, _, warnings = F.read_token(str(self.key_file(mode=0o644)), {})
        self.assertEqual((token, len(warnings)), (KEY, 1))  # 경고만 하고 씀
        self.assertNotIn(KEY, warnings[0])

    def test_header_not_sent_to_redirect_target(self):
        other = self.start(HTTPServer(('127.0.0.1', 0), Echo))
        other.seen = []
        self.echo.target = f'http://127.0.0.1:{other.server_address[1]}/moved'
        F.post(self.url + '/redirect', dict(x=1), token=KEY)
        self.assertEqual(self.echo.seen[0][1], f'Bearer {KEY}')
        self.assertEqual([auth for _, auth, _ in other.seen], [None])

    def test_mock_checks_key(self):
        url, big = self.mock_acs(), dict(kind='cleared', pad='x' * 800_000)  # 사진 이벤트 크기에서도 401이 깔끔히 옴
        self.assertEqual(F.post(url, big, token=KEY), 200)
        for token in (None, 'wrong'):
            with self.assertRaises(F.urllib.error.HTTPError) as cm:
                F.post(url, big, token=token)
            self.assertEqual(cm.exception.code, 401)
            cm.exception.close()
        self.assertEqual(len(self.store.rows), 1)

    def run_box(self, send, token, ready, log):
        box = F.Outbox(self.dir / 'outbox', 'x', log=log, send=send, min_wait_s=.01, max_wait_s=.02, token=token)
        box.put(dict(kind='cleared', event_id='e1'))
        stop = threading.Event()
        t = threading.Thread(target=box.run, args=(stop,), kwargs=dict(idle_s=.01))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            t.start()
            for _ in range(500):
                if ready(box):
                    break
                stop.wait(.01)
            files = ''.join(p.read_text(encoding='utf-8') for p in (self.dir / 'outbox').glob('*.json'))
            stop.set()
            t.join()
        return box, out.getvalue(), files

    def test_auth_failure_is_retried_and_logged_without_key(self):
        url, tries, log = self.mock_acs(), [], io.StringIO()
        def send(_, body):  # 두 번 틀린 키 → 맞는 키(키를 고친 경우)
            tries.append(1)
            return F.post(url, body, token='wrong-' + KEY if len(tries) <= 2 else KEY)
        box, out, _ = self.run_box(send, KEY, lambda b: b.counts['sent'], log)
        self.assertEqual((box.counts['sent'], box.counts['failed_tries'], box.pending()), (1, 2, []))
        self.assertIn('인증 실패: HTTP 401', out)
        self.assertIn('인증 실패: HTTP 401', log.getvalue())
        self.assertNotIn(KEY, out + log.getvalue() + json.dumps(box.status()))

    def test_403_and_change_from_connection_error(self):
        n = []
        def send(_, body):
            n.append(1)
            if len(n) == 1:
                raise ConnectionRefusedError('꺼짐')
            return F.post(self.url + '/forbidden', body, token=KEY)
        box, out, files = self.run_box(send, KEY, lambda b: b.counts['failed_tries'] >= 4, io.StringIO())
        self.assertEqual(box.counts['sent'], 0)  # 4xx도 지금처럼 버리지 않고 쌓아 둠
        self.assertEqual(len(box.pending()), 1)
        self.assertEqual(out.count('인증 실패: HTTP 403'), 1)  # 바뀐 때 한 번만 알림
        self.assertNotIn(KEY, out + files)

    def test_unexpected_exception_text_is_redacted(self):
        def send(_, body):
            raise ValueError(f"Invalid header value b'Bearer {KEY}'")
        log = io.StringIO()
        _, out, files = self.run_box(send, KEY, lambda b: b.counts['failed_tries'], log)
        self.assertIn('***', out)
        self.assertNotIn(KEY, out + log.getvalue() + files)

    def once(self, *args):
        f = self.dir / 'ev.json'
        f.write_text(json.dumps(dict(kind='cleared', event_id='e1', delivery_id='111')), encoding='utf-8')
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = O.main([str(f), *args])
        self.assertNotIn(KEY, out.getvalue())
        self.assertEqual(json.loads(f.read_text(encoding='utf-8'))['delivery_id'], '111')  # 파일은 그대로
        return code, out.getvalue()

    def test_send_once_dry_run_sends_nothing(self):
        code, out = self.once('--url', self.url + '/a', '--acs-token-file', str(self.key_file()))
        self.assertEqual((code, self.echo.seen), (0, []))
        self.assertIn('dry-run', out)

    def test_send_once_sends_and_hides_key(self):
        url, key = self.mock_acs(), str(self.key_file())
        code, out = self.once('--url', url, '--acs-token-file', key, '--send', '--new-delivery-id')
        self.assertEqual(code, 0)
        self.assertIn('응답 200', out)
        sent = self.store.rows[0]['event']['delivery_id']
        self.assertNotEqual(sent, '111')
        self.assertIn(f'111 → {sent}', out)
        (self.dir / 'acs_token').write_text('wrong', encoding='utf-8')
        code, out = self.once('--url', url, '--acs-token-file', key, '--send')
        self.assertEqual(code, 1)
        self.assertIn('응답 401 (인증 실패)', out)
        self.key_file()
        code, out = self.once('--url', self.url + '/echo', '--acs-token-file', key, '--send')  # 서버가 키를 되돌려 줘도 가림
        self.assertIn('Bearer ***', out)


if __name__ == '__main__':
    unittest.main()
