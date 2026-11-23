"""ACS 이벤트 v2 통합 형식(scripts/event_forwarder.to_acs, 11/23)의 ROS 없는 단위 검사.

5종(blocked·still_blocked·cleared·blocked_detail·abnormal) 각각 내부(v1 모양) 이벤트 → v2: 키가 정확히 v2 목록인지(v1 최상위 필드 없음),
묶음(description·objects·block·image)이 맞게 채워지는지, 사진 base64가 파일 그대로인지, abnormal event_id가 다시 보내도 같은지 본다.
"""
import base64
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import event_forwarder as F  # noqa: E402

V2_KEYS = {'schema_version', 'kind', 'event_id', 'source', 'level', 'manufacturer', 'serial_number', 'time', 'stamp_ns', 'delivery_id',
           'source_id', 'description', 'objects', 'block', 'related_event_id', 'image'}
SRC = 'gemini335l_30469711aa22bb33cc44dd55ee66ff77_color_optical_frame'
IDENT = dict(manufacturer='HANA_AI', serial_number='HA-AMR-001')
DETAIL = dict(see='Kiosk ahead', implication='Kiosk blocks path', situation='Kiosk stays', expected='stays', status='normal',
              see_ko='앞쪽에 키오스크', implication_ko='키오스크가 경로를 막고 있음', situation_ko='키오스크가 남아 있음')
TRANS = dict(model='quickmt_en_ko_ft2_20261119', ms=50.1, unknown_words=[])


def common(kind, **kw):
    return dict(schema_version=1, kind=kind, stamp_ns=1795408452603681694, source_id=SRC, time='2026-11-23T13:34:20.123',
                delivery_id='1795408460000000000', **kw)


class AcsV2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        (d / 'last_frame.png').write_bytes(b'POST')
        (d / 'raw_frame.png').write_bytes(b'RAW')
        self.post, self.raw = str(d / 'last_frame.png'), str(d / 'raw_frame.png')

    def tearDown(self):
        self.tmp.cleanup()

    def check(self, body, kind, level):
        self.assertEqual(set(body), V2_KEYS)  # v1 최상위 필드(detail·target·block_event_id·image_png_b64 등) 없음
        self.assertEqual((body['schema_version'], body['kind'], body['level']), (2, kind, level))
        self.assertEqual((body['manufacturer'], body['serial_number']), ('HANA_AI', 'HA-AMR-001'))
        self.assertRegex(body['time'], r'^2026-11-23T13:34:20\.123[+-]\d\d:\d\d$')
        self.assertEqual(body['source_id'], SRC)

    def test_blocked(self):
        ev = common('blocked', source='amr_path_block', event_id='path-30469711-12', block_id=12, blocked_s=5.1, nearest_m=.7,
                    widest_gap_m=.6, visible_half_m=.69, blind_m=.56, blind_hold=False, wall=False, points=77, object_ids=['o36-2', 'o40'],
                    objects=[dict(id='o36-2', class_id='registered:kiosk', bbox=[1, 2, 3, 4], category=None, distance_m=.68)],
                    detail=DETAIL, translation=TRANS, image=self.post, image_raw=self.raw, image_source='amr', image_overlay='amr')
        body = F.to_acs(ev, IDENT)
        self.check(body, 'blocked', 'warning')
        self.assertEqual((body['event_id'], body['source'], body['related_event_id']), ('path-30469711-12', 'amr_path_block', None))
        self.assertEqual(body['description'], dict(DETAIL, translation=TRANS))
        self.assertEqual(body['block'], dict(block_id=12, blocked_s=5.1, nearest_m=.7, widest_gap_m=.6, visible_half_m=.69, blind_m=.56,
                                             blind_hold=False, wall=False, points=77, stop_reason=None))
        self.assertEqual(body['objects'], [  # objects + object_ids(중복 o36-2는 한 번), 모두 role blocking
            dict(id='o36-2', role='blocking', class_id='registered:kiosk', kind=None, category=None, distance_m=.68, bbox=[1, 2, 3, 4]),
            dict(id='o40', role='blocking', class_id=None, kind=None, category=None, distance_m=None, bbox=None)])
        self.assertEqual(body['image'], dict(post_png_b64=base64.b64encode(b'POST').decode(), raw_png_b64=base64.b64encode(b'RAW').decode(),
                                             source='amr', overlay='amr'))

    def test_blocked_without_description_or_photo(self):
        body = F.to_acs(common('blocked', source='amr_path_block', event_id='path-r-1', block_id=1, blocked_s=5., detail=None,
                               image_source='none'), IDENT)
        self.assertIsNone(body['description'])
        self.assertEqual(body['objects'], [])
        self.assertEqual(body['image'], dict(post_png_b64=None, raw_png_b64=None, source='none', overlay=None))

    def test_still_blocked_and_cleared(self):
        sb = F.to_acs(common('still_blocked', source='amr_path_block', event_id='path-r-1', block_id=1, blocked_s=35.1, nearest_m=.7), IDENT)
        self.check(sb, 'still_blocked', 'warning')
        self.assertEqual({k: v for k, v in sb['block'].items() if v is not None}, dict(block_id=1, blocked_s=35.1, nearest_m=.7))
        self.assertEqual((sb['description'], sb['objects'], sb['image']), (None, [], None))
        cl = F.to_acs(common('cleared', source='amr_path_block', event_id='path-r-1', block_id=1, blocked_s=40.2), IDENT)
        self.check(cl, 'cleared', 'info')
        self.assertEqual({k: v for k, v in cl['block'].items() if v is not None}, dict(block_id=1, blocked_s=40.2))
        self.assertIsNone(cl['image'])

    def test_blocked_detail(self):
        body = F.to_acs(common('blocked_detail', source='amr_path_block', event_id='path-r-1', block_id=1, detail=DETAIL,
                               translation=TRANS), IDENT)
        self.check(body, 'blocked_detail', 'warning')
        self.assertEqual(body['description']['situation_ko'], '키오스크가 남아 있음')
        self.assertEqual(body['block']['block_id'], 1)
        self.assertIsNone(body['image'])

    def test_abnormal(self):
        ev = common('abnormal', see='Chair on its side', implication='Chair blocking path', situation='Chair lying on side',
                    expected='stays', see_ko='옆으로 넘어진 의자', implication_ko='의자가 경로를 막고 있음', situation_ko='옆으로 누워 있는 의자',
                    translation=TRANS, block_event_id='path-30469711-13', image=self.post, image_raw=self.raw, image_source='amr',
                    image_overlay='amr', target=dict(class_id='obstacle', kind='unknown obstacle (possibly an item)', category='item',
                                                     distance_m=1.77, bbox=[208.8, 265.6, 97.6, 89.6]))
        body = F.to_acs(ev, IDENT)
        self.check(body, 'abnormal', 'critical')
        self.assertEqual(body['event_id'], 'abn-30469711-1795408452603681694')
        self.assertEqual(F.to_acs(ev, IDENT)['event_id'], body['event_id'])  # 다시 보내도 같은 번호
        self.assertEqual((body['source'], body['block'], body['related_event_id']), ('jetson_4b', None, 'path-30469711-13'))
        self.assertEqual(body['description']['status'], 'abnormal')
        self.assertEqual(body['description']['see_ko'], '옆으로 넘어진 의자')
        self.assertEqual(body['objects'], [dict(id=None, role='target', class_id='obstacle', kind='unknown obstacle (possibly an item)',
                                                category='item', distance_m=1.77, bbox=[208.8, 265.6, 97.6, 89.6])])
        self.assertEqual(body['image']['raw_png_b64'], base64.b64encode(b'RAW').decode())


if __name__ == '__main__':
    unittest.main()
