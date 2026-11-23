"""ACS 전송 형식 선택(scripts/event_forwarder --schema 1|2|flat, 11/23)의 ROS 없는 단위 검사.

5종 이벤트로 v1 결과가 345109c의 to_acs와, v2 결과가 948054b의 to_acs와 JSON 글자까지 같은지(git에서 그 커밋 코드를 꺼내 실행) 보고,
git 기록이 없어도 돌아가는 고정값 검사와 outbox 재전송(형식을 바꿔 다시 켜도 같은 delivery_id)을 함께 본다.
"""
import base64
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import event_forwarder as F  # noqa: E402

SRC = 'gemini335l_30469711aa22bb33cc44dd55ee66ff77_color_optical_frame'
IDENT = dict(manufacturer='HANA_AI', serial_number='HA-AMR-001')
DETAIL = dict(see='Kiosk ahead', implication='Kiosk blocks path', situation='Kiosk stays', expected='stays', status='normal',
              see_ko='앞쪽에 키오스크', implication_ko='키오스크가 경로를 막고 있음', situation_ko='키오스크가 남아 있음')
TRANS = dict(model='quickmt_en_ko_ft2_20261119', ms=50.1, unknown_words=[])


def old_to_acs(commit):
    """그 커밋의 to_acs. 커밋을 못 꺼내면 None(얕은 복제·git 없는 설치)."""
    try:
        out = subprocess.run(['git', 'show', f'{commit}:scripts/event_forwarder.py'], cwd=ROOT, capture_output=True)
    except OSError:
        return None
    if out.returncode:
        return None
    space = dict(__name__='old_event_forwarder', __file__=F.__file__)
    exec(compile(out.stdout.decode('utf-8'), commit, 'exec'), space)
    return space['to_acs']


class AcsSchemaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / 'last_frame.png').write_bytes(b'POST')
        (self.dir / 'raw_frame.png').write_bytes(b'RAW')

    def tearDown(self):
        self.tmp.cleanup()

    def events(self):
        """내부 이벤트 5종 + 사진 파일이 없는 막힘 + 시간대가 이미 있는 이벤트."""
        photo = dict(image=str(self.dir / 'last_frame.png'), image_raw=str(self.dir / 'raw_frame.png'), image_source='amr', image_overlay='amr')
        path = dict(source='amr_path_block', event_id='path-30469711-12', block_id=12)
        def ev(kind, time='2026-11-23T13:34:20.123', **kw):
            return dict(schema_version=1, kind=kind, stamp_ns=1795408452603681694, source_id=SRC, time=time, delivery_id='1795408460000000000', **kw)
        return [
            ev('blocked', **path, blocked_s=5.1, nearest_m=.7, widest_gap_m=.6, visible_half_m=.69, blind_m=.56, blind_hold=False, wall=False,
               points=77, object_ids=['o36-2', 'o40'], detail=DETAIL, translation=TRANS, **photo,
               objects=[dict(id='o36-2', class_id='registered:kiosk', bbox=[1, 2, 3, 4], category=None, distance_m=.68)]),
            ev('still_blocked', **path, blocked_s=35.1, nearest_m=.7),
            ev('cleared', **path, blocked_s=40.2),
            ev('blocked_detail', **path, detail=DETAIL, translation=TRANS),
            ev('abnormal', see='Chair on its side', implication='Chair blocking path', situation='Chair lying on side', expected='stays',
               see_ko='옆으로 넘어진 의자', implication_ko='의자가 경로를 막고 있음', situation_ko='옆으로 누워 있는 의자', translation=TRANS,
               block_event_id='path-30469711-13', **photo,
               target=dict(class_id='obstacle', kind='unknown obstacle (possibly an item)', category='item', distance_m=1.77, bbox=[1., 2., 3., 4.])),
            ev('blocked', **path, blocked_s=5., detail=None, image=str(self.dir / 'gone.png'), image_source='none'),
            ev('cleared', time='2026-11-23T13:34:20.123+09:00', **path, blocked_s=1.)]

    def same_as(self, commit, convert):
        old = old_to_acs(commit)
        if old is None:
            self.skipTest(f'git 커밋 {commit}을 꺼낼 수 없음')
        for event in self.events():
            for identity in (IDENT, None):
                # 키 순서·글자까지 같아야 실제 전송 본문이 같다
                self.assertEqual(json.dumps(convert(event, identity), ensure_ascii=False), json.dumps(old(event, identity), ensure_ascii=False))

    def test_v1_same_as_345109c(self):
        self.same_as('345109c', F.SCHEMAS['1'])

    def test_v2_same_as_948054b(self):
        self.same_as('948054b', F.SCHEMAS['2'])

    def test_v1_fixed_values(self):
        events = self.events()
        for event in events:
            body = F.to_acs_v1(event, IDENT)
            photo = {}
            if event.get('image_source') == 'amr':
                photo = dict(image_png_b64=base64.b64encode(b'POST').decode(), image_raw_png_b64=base64.b64encode(b'RAW').decode())
            self.assertRegex(body.pop('time'), r'^2026-11-23T13:34:20\.123[+-]\d\d:\d\d$')
            # 나머지는 내부 이벤트 그대로(translation·detail·target·schema_version 1 포함) + 기체 구분 + 사진, 사진 경로는 없음
            self.assertEqual(body, {**{k: v for k, v in event.items() if k not in ('time', 'image', 'image_raw')}, **IDENT, **photo})
        self.assertEqual([e['kind'] for e in events[:5]], ['blocked', 'still_blocked', 'cleared', 'blocked_detail', 'abnormal'])

    def test_flat_same_15_keys_for_every_kind(self):
        keys = ['schema_version', 'manufacturer', 'serial_number', 'kind', 'event_id', 'time', 'stamp_ns', 'delivery_id', 'see_ko',
                'implication_ko', 'situation_ko', 'expected', 'target', 'image_png_b64', 'image_raw_png_b64']
        got = {}
        for event in self.events():
            body = F.to_acs_flat(event, IDENT)
            self.assertEqual(list(body), keys)
            self.assertEqual((body['schema_version'], body['serial_number'], body['stamp_ns']), (1, 'HA-AMR-001', event['stamp_ns']))
            self.assertEqual(body['time'], F.to_acs(event, IDENT)['time'])
            got.setdefault(body['kind'], body)
        post, raw = (base64.b64encode(b).decode() for b in (b'POST', b'RAW'))
        ko = dict(see_ko=DETAIL['see_ko'], implication_ko=DETAIL['implication_ko'], situation_ko=DETAIL['situation_ko'], expected='stays')
        none = dict.fromkeys(['see_ko', 'implication_ko', 'situation_ko', 'expected', 'target', 'image_png_b64', 'image_raw_png_b64'])
        want = dict(blocked=dict(ko, event_id='path-30469711-12', target=dict(class_id='registered:kiosk', distance_m=.68),
                                 image_png_b64=post, image_raw_png_b64=raw),
                    still_blocked=dict(none, event_id='path-30469711-12'), cleared=dict(none, event_id='path-30469711-12'),
                    blocked_detail=dict(none, **ko, event_id='path-30469711-12'),
                    abnormal=dict(see_ko='옆으로 넘어진 의자', expected='stays', event_id='abn-30469711-1795408452603681694',
                                  target=dict(class_id='obstacle', distance_m=1.77), image_png_b64=post, image_raw_png_b64=raw))
        self.assertEqual(set(got), set(want))
        for kind, values in want.items():
            self.assertEqual({k: got[kind][k] for k in values}, values)

    def test_flat_edge_values(self):
        blocked, abnormal = self.events()[0], self.events()[4]
        # 번역이 비면 같은 이름의 영어, 설명이 없으면 모두 null
        body = F.to_acs_flat(dict(blocked, detail=dict(DETAIL, see_ko='', implication_ko=None)), IDENT)
        self.assertEqual((body['see_ko'], body['implication_ko'], body['situation_ko']), ('Kiosk ahead', 'Kiosk blocks path', DETAIL['situation_ko']))
        body = F.to_acs_flat(dict(blocked, detail=None), IDENT)
        self.assertEqual([body[k] for k in ('see_ko', 'implication_ko', 'situation_ko', 'expected')], [None] * 4)
        # 막힘 target: 거리 있는 것 중 가장 가까운 것(번호만 있는 물체·거리 없는 물체는 빼고), 없으면 null
        far, near, unknown = dict(id='a', class_id='x', distance_m=.8), dict(id='b', class_id='y', distance_m=.39), dict(id='c', class_id='z')
        self.assertEqual(F.to_acs_flat(dict(blocked, objects=[far, unknown, near]), IDENT)['target'], dict(class_id='y', distance_m=.39))
        self.assertIsNone(F.to_acs_flat(dict(blocked, objects=[unknown]), IDENT)['target'])
        # 이상 target: 4B 대상이 없으면 null, 거리를 모르면 distance_m만 null
        self.assertIsNone(F.to_acs_flat(dict(abnormal, target=None), IDENT)['target'])
        self.assertEqual(F.to_acs_flat(dict(abnormal, target=dict(class_id='person')), IDENT)['target'], dict(class_id='person', distance_m=None))
        # 사진이 없거나 사진이 붙지 않는 종류면 null
        self.assertIsNone(F.to_acs_flat(dict(blocked, image=None, image_raw=None), IDENT)['image_png_b64'])
        self.assertIsNone(F.to_acs_flat(dict(self.events()[2], image=blocked['image']), IDENT)['image_png_b64'])

    def test_default_is_flat(self):
        self.assertIs(F.SCHEMAS['2'], F.to_acs)
        self.assertIs(F.Outbox(self.dir / 'o', 'x').convert, F.to_acs_flat)
        self.assertIs(F.Outbox(self.dir / 'o', 'x', schema='2').convert, F.to_acs)
        self.assertIs(F.Outbox(self.dir / 'o', 'x', schema='1').convert, F.to_acs_v1)
        self.assertIs(F.Outbox(self.dir / 'o', 'x', schema='flat').convert, F.to_acs_flat)
        with self.assertRaises(KeyError):
            F.Outbox(self.dir / 'o', 'x', schema='3')

    def test_forward_log_has_delivery_id_status_and_sent_event_id(self):
        """전송 기록(11/23): 성공·실패 모두 delivery_id·HTTP 상태, abnormal event_id는 보낸 값, 재시도 때 같은 delivery_id."""
        log, out, bodies = io.StringIO(), io.StringIO(), []
        answers = iter([ConnectionError('꺼짐'), urllib.error.HTTPError('x', 500, 'err', {}, None), 204, 201])

        def send(_, body):
            bodies.append(body)
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer
        box = F.Outbox(self.dir / 'outbox', 'x', log=log, send=send, min_wait_s=.01, max_wait_s=.02, identity=IDENT)
        for event in (self.events()[4], self.events()[2]):  # abnormal, cleared
            box.put({k: v for k, v in event.items() if k != 'delivery_id'})
        stop = threading.Event()
        t = threading.Thread(target=box.run, args=(stop,), kwargs=dict(idle_s=.01))
        with contextlib.redirect_stdout(out):
            t.start()
            for _ in range(500):
                if box.counts['sent'] == 2:
                    break
                stop.wait(.01)
            stop.set()
            t.join()
        rows = [json.loads(l) for l in log.getvalue().splitlines()]
        self.assertEqual([(r['result'], r['kind'], r['status']) for r in rows],
                         [('retry', 'abnormal', None), ('retry', 'abnormal', 500), ('sent', 'abnormal', 204), ('sent', 'cleared', 201)])
        self.assertEqual([r['event_id'] for r in rows], ['abn-30469711-1795408452603681694'] * 3 + ['path-30469711-12'])
        self.assertEqual([r['delivery_id'] for r in rows], [b['delivery_id'] for b in bodies])
        self.assertEqual(len({r['delivery_id'] for r in rows[:3]}), 1)
        self.assertNotEqual(rows[2]['delivery_id'], rows[3]['delivery_id'])
        self.assertIn(f"ACS OK abnormal abn-30469711-1795408452603681694 | HTTP 204 | delivery_id {rows[0]['delivery_id']}", out.getvalue())
        # IPC 화면이 맞추는 key는 내부 이벤트 값 그대로(abnormal은 stamp_ns)
        self.assertEqual(list(box.recent), ['abnormal:1795408452603681694', 'cleared:path-30469711-12'])

    def test_outbox_keeps_delivery_id_across_retry_and_schema_change(self):
        bodies = []

        def run(schema, fail, until):
            def send(_, body):
                bodies.append(body)
                if fail:
                    raise ConnectionError('꺼짐')
                return 200
            box = F.Outbox(self.dir / 'outbox', 'x', send=send, min_wait_s=.01, max_wait_s=.02, identity=IDENT, schema=schema)
            if schema == '1':
                box.put({k: v for k, v in self.events()[0].items() if k != 'delivery_id'})
            stop, start = threading.Event(), len(bodies)
            t = threading.Thread(target=box.run, args=(stop,), kwargs=dict(idle_s=.01))
            t.start()
            for _ in range(500):
                if len(bodies) >= start + until:
                    break
                stop.wait(.01)
            stop.set()
            t.join()
            return box
        run('1', True, 3)  # v1로 보내다 계속 실패
        waiting = run('2', False, 1)  # 노드를 다시 켜며 v2로 바꿈 → 쌓인 이벤트가 v2로 감
        self.assertEqual(waiting.pending(), [])
        self.assertTrue(all('image_png_b64' in b and 'detail' in b and b['schema_version'] == 1 for b in bodies[:-1]))
        self.assertEqual((bodies[-1]['schema_version'], bodies[-1]['image']['post_png_b64']), (2, base64.b64encode(b'POST').decode()))
        self.assertGreaterEqual(len(bodies), 4)
        self.assertEqual(len({b['delivery_id'] for b in bodies}), 1)


if __name__ == '__main__':
    unittest.main()
