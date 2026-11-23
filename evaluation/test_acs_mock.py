"""가짜 ACS 서버(tools/acs_mock/server.py)와 이벤트 전달(scripts/event_forwarder.py의 to_acs·post)의 ROS 없는 단위 검사."""
import base64
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tools' / 'acs_mock'))
import event_forwarder as F  # noqa: E402
import server as S  # noqa: E402

PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==')


class AcsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.server, self.store = S.serve(0, Path(self.tmp.name) / 'acs')
        self.url = f'http://127.0.0.1:{self.server.server_address[1]}'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.store.log.close()
        self.tmp.cleanup()

    def test_events_with_image_reach_page(self):
        img = Path(self.tmp.name) / 'last_frame.png'
        img.write_bytes(PNG)
        blocked = dict(schema_version=1, kind='blocked', event_id='path-r-3', block_id=3, nearest_m=.42, widest_gap_m=.3, blocked_s=5.2,
                       objects=[dict(id='o5', class_id='registered:kiosk')], image=str(img))
        detail = dict(kind='blocked_detail', event_id='path-r-3', detail=dict(see='Kiosk ahead', implication='x', situation='Kiosk stays'))
        abnormal = dict(kind='abnormal', stamp_ns=7, see='Person lying on floor', situation='Person not moving', target=dict(kind='person'))
        body = F.to_acs(blocked)
        self.assertEqual(base64.b64decode(body['image']['post_png_b64']), PNG)
        self.assertIsNone(F.to_acs(abnormal)['image']['post_png_b64'])  # 사진 경로 없으면 붙이지 않음(v2: image.source none)
        for ev in (blocked, detail, abnormal):
            self.assertEqual(F.post(self.url + '/events', F.to_acs(ev)), 200)
        page = urllib.request.urlopen(self.url + '/').read().decode('utf-8')
        self.assertIn('ACS 이벤트 수신 (3건)', page)
        self.assertIn('막힘 1 / 막힘 설명(4B) 1 / 이상(4B) 1', page)
        self.assertIn('앞 0.42 m / 틈 0.3 m / 5.2초', page)
        self.assertIn('registered:kiosk', page)
        self.assertIn('see: Person lying on floor', page)
        self.assertIn('/images/00001.png', page)
        self.assertEqual(urllib.request.urlopen(self.url + '/images/00001.png').read(), PNG)
        rows = [json.loads(l) for l in (Path(self.tmp.name) / 'acs' / 'events.jsonl').open(encoding='utf-8')]
        self.assertEqual([r['event']['kind'] for r in rows], ['blocked', 'blocked_detail', 'abnormal'])
        self.assertNotIn('post_png_b64', rows[0]['event']['image'])

    def test_outbox_keeps_order_through_outage_and_restart(self):
        box_dir = Path(self.tmp.name) / 'outbox'
        # 1) 노드가 꺼진 동안 쌓인 이벤트: 보내지 않고 둔다(다시 켰을 때 이어서 보내는지 봄)
        first = F.Outbox(box_dir, self.url + '/events')
        first.put(dict(kind='blocked', event_id='e1'))
        first.put(dict(kind='blocked_detail', event_id='e1'))
        # 2) 다시 켬. 처음 4번은 연결 실패로 흉내 낸 뒤 연결됨
        tries = []
        def flaky(url, body):
            tries.append(body['kind'])
            if len(tries) <= 4:
                raise ConnectionRefusedError('ACS 꺼짐')
            return F.post(url, body)
        box = F.Outbox(box_dir, self.url + '/events', send=flaky, min_wait_s=.01, max_wait_s=.05)
        box.put(dict(kind='cleared', event_id='e1'))
        stop = threading.Event()
        th = threading.Thread(target=box.run, args=(stop,), daemon=True)
        th.start()
        for _ in range(200):
            if not box.pending():
                break
            stop.wait(.02)
        stop.set()
        th.join(2)
        self.assertEqual(box.pending(), [])
        self.assertEqual(tries[:5], ['blocked'] * 5)  # 실패 중에는 맨 앞 이벤트만 다시 시도
        rows = [json.loads(l)['event']['kind'] for l in (Path(self.tmp.name) / 'acs' / 'events.jsonl').open(encoding='utf-8')]
        self.assertEqual(rows, ['blocked', 'blocked_detail', 'cleared'])  # 순서 유지, 빠짐·중복 없음
        self.assertEqual((box.counts['sent'], box.counts['failed_tries']), (3, 4))

    def test_outbox_drops_oldest_over_limit(self):
        box = F.Outbox(Path(self.tmp.name) / 'outbox2', self.url + '/events', max_pending=2)
        for i in range(4):
            box.put(dict(kind='still_blocked', event_id=f'e{i}'))
        left = [json.loads(p.read_text(encoding='utf-8'))['event_id'] for p in box.pending()]
        self.assertEqual((left, box.counts['dropped']), (['e2', 'e3'], 2))

    def test_acs_reply_fields(self):
        """ACS 회신(11/20): 기체 구분·시간대 포함 time·실제 ACS 경로·2xx 성공."""
        ident = dict(manufacturer='HANA_AI', serial_number='HA-AMR-001')
        body = F.to_acs(dict(kind='abnormal', time='2026-11-17T13:45:37.847123', see='x'), ident)
        self.assertEqual((body['manufacturer'], body['serial_number']), ('HANA_AI', 'HA-AMR-001'))
        self.assertRegex(body['time'], r'^2026-11-17T13:45:37\.847[+-]\d\d:\d\d$')  # 시간대 붙이고 ms까지
        self.assertEqual(F.to_acs(dict(time='2026-11-17T13:45:37.847+09:00'))['time'], '2026-11-17T13:45:37.847+09:00')
        self.assertEqual(F.to_acs(dict(time='bad'))['time'], 'bad')
        self.assertIsNone(F.to_acs(dict(kind='cleared'))['manufacturer'])  # v2: 키는 늘 있고 값이 없으면 null
        self.assertEqual(F.post(self.url + '/api/acs/v1/vlm/events', body), 200)
        page = urllib.request.urlopen(self.url + '/').read().decode('utf-8')
        self.assertIn('HANA_AI HA-AMR-001', page)
        sent = []
        box = F.Outbox(Path(self.tmp.name) / 'outbox3', 'x', send=lambda url, ev: sent.append(ev) or 201, min_wait_s=.01, identity=ident)
        box.put(dict(kind='still_blocked', event_id='e1', time='2026-11-17T13:45:37.847'))
        stop = threading.Event()
        t = threading.Thread(target=box.run, args=(stop,), kwargs=dict(idle_s=.01))
        t.start()
        for _ in range(200):
            if box.counts['sent']:
                break
            stop.wait(.01)
        stop.set()
        t.join()
        self.assertEqual((box.counts['sent'], box.pending()), (1, []))  # 201도 받은 것
        self.assertEqual(sent[0]['serial_number'], 'HA-AMR-001')
        self.assertIn('delivery_id', sent[0])

    def test_raw_and_marked_images(self):
        """사진 두 장(11/20): image = 후처리본, image_raw = 원본 → v2 image.post_png_b64·raw_png_b64. 가짜 ACS는 따로 저장."""
        marked, raw = Path(self.tmp.name) / 'last_frame.png', Path(self.tmp.name) / 'raw_frame.png'
        marked.write_bytes(PNG)
        raw.write_bytes(PNG + b'raw')
        body = F.to_acs(dict(kind='abnormal', stamp_ns=9, see='x', image=str(marked), image_raw=str(raw)))
        self.assertEqual(base64.b64decode(body['image']['post_png_b64']), PNG)
        self.assertEqual(base64.b64decode(body['image']['raw_png_b64']), PNG + b'raw')
        self.assertNotIn('image_raw', body)
        self.assertIsNone(F.to_acs(dict(kind='abnormal', image=str(marked)))['image']['raw_png_b64'])  # 원본이 없으면 하나만
        self.assertEqual(F.post(self.url + '/events', body), 200)
        page = urllib.request.urlopen(self.url + '/').read().decode('utf-8')
        self.assertIn('/images/00001.png', page)
        self.assertIn('/images/00001_raw.png', page)
        self.assertEqual(urllib.request.urlopen(self.url + '/images/00001_raw.png').read(), PNG + b'raw')
        row = json.loads((Path(self.tmp.name) / 'acs' / 'events.jsonl').read_text(encoding='utf-8').splitlines()[0])
        self.assertEqual(row['event']['image'], dict(source=None, overlay=None))  # 사진은 파일로 빠지고 출처만 남음

    def test_sent_png_near(self):
        """IPC Link.sent_png_near: 0.5초 안 가장 가까운 보낸 사진(이벤트 원본용)."""
        from collections import OrderedDict
        from scripts.ipc_vlm import Link
        link = type('L', (), {})()
        link.sent_png_at = Link.sent_png_at.__get__(link)
        link.sent_pngs = OrderedDict([(1_000_000_000, b'a'), (1_400_000_000, b'b')])
        self.assertEqual(Link.sent_png_at(link, 1_350_000_000), (1_400_000_000, b'b'))  # 사진 촬영 stamp도 함께
        self.assertEqual(Link.sent_png_near(link, 1_350_000_000), b'b')
        self.assertEqual(Link.sent_png_near(link, 1_000_000_000), b'a')
        self.assertIsNone(Link.sent_png_near(link, 2_000_000_000))
        link.sent_pngs = OrderedDict()
        self.assertIsNone(Link.sent_png_near(link, 1))

    def test_bad_request(self):
        req = urllib.request.Request(self.url + '/events', data=b'[1,2]', method='POST')
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req)
        self.assertEqual(cm.exception.code, 400)


if __name__ == '__main__':
    unittest.main(verbosity=2)
