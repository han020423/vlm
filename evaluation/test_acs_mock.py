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
        blocked = dict(schema_version=1, kind='blocked', event_id='path-r-3', nearest_m=.42, widest_gap_m=.3, blocked_s=5.2,
                       objects=[dict(id='o5', class_id='registered:kiosk')], image=str(img))
        detail = dict(kind='blocked_detail', event_id='path-r-3', detail=dict(see='Kiosk ahead', implication='x', situation='Kiosk stays'))
        abnormal = dict(kind='abnormal', stamp_ns=7, see='Person lying on floor', situation='Person not moving', target=dict(kind='person'))
        body = F.to_acs(blocked)
        self.assertEqual(base64.b64decode(body['image_png_b64']), PNG)
        self.assertNotIn('image_png_b64', F.to_acs(abnormal))  # 사진 경로 없으면 붙이지 않음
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
        self.assertNotIn('image_png_b64', rows[0]['event'])

    def test_bad_request(self):
        req = urllib.request.Request(self.url + '/events', data=b'[1,2]', method='POST')
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req)
        self.assertEqual(cm.exception.code, 400)


if __name__ == '__main__':
    unittest.main(verbosity=2)
