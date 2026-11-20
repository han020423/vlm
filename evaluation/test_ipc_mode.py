"""깊이 물체 IPC 일원화 Jetson 판단(src/objects/ipc_mode.decide)의 모델 없는 단위 검사.

가짜 FastSAM 조각과 3D 점으로 나누기(바닥 자리 떨어진 두 조각)·합치기(한 조각이 붙은 두 후보를 덮음)·위치 대체(깊이 없는 후보)를 본다.
실행(Jetson 시스템 python3, cv2·scipy 필요): python3 evaluation/test_ipc_mode.py
"""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.objects import core, ipc_mode

GH, GW, C = core.H // core.CELL, core.W // core.CELL, core.CELL


def scene():
    labels = np.zeros((GH, GW), np.uint16)
    x = np.zeros((core.H, core.W), np.float32)
    z = np.zeros((core.H, core.W), np.float32)
    def put(v, rows, cols, xr, zv):
        labels[rows[0]:rows[1], cols[0]:cols[1]] = v
        xs = np.linspace(xr[0], xr[1], (cols[1] - cols[0]) * C, dtype=np.float32)
        x[rows[0] * C:rows[1] * C, cols[0] * C:cols[1] * C] = xs[None, :]
        z[rows[0] * C:rows[1] * C, cols[0] * C:cols[1] * C] = zv
    put(1, (40, 80), (20, 60), (-1.0, -0.6), 2.0)    # o1 왼쪽 물체
    put(1, (40, 80), (60, 100), (0.4, 0.8), 2.0)     # o1 오른쪽 물체(바닥 자리 1m 떨어짐)
    put(2, (90, 110), (20, 40), (-0.6, -0.4), 1.5)   # o2
    put(3, (90, 110), (42, 60), (-0.35, -0.15), 1.5)  # o3(o2와 5cm 거리)
    labels[10:20, 120:140] = 4                       # o4: 깊이 없음
    y = np.zeros_like(x)
    masks = np.zeros((3, GH, GW), bool)
    masks[0, 40:80, 20:60] = True
    masks[1, 40:80, 60:100] = True
    masks[2, 88:112, 18:62] = True
    obst = (labels > 0) & (labels != 4)
    dist = np.where(obst, z[C // 2::C, C // 2::C], np.nan)
    cands = [dict(id=f'o{i}', index=i - 1, class_id='obstacle', box=[0, 0, 10, 10], position=None) for i in (1, 2, 3)]
    cands.append(dict(id='o4', index=3, class_id='obstacle', box=[480, 40, 560, 80], position=[1.0, 0.0, 3.2]))
    return masks, obst, dist, (x, y, z), cands, labels


class DecideTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(core.DEFAULTS)

    def test_split_merge_and_fallback(self):
        masks, obst, dist, xyz, cands, labels = scene()
        objects, hints = ipc_mode.decide(masks, obst, dist, xyz, cands, labels, self.cfg)
        ids = [o['id'] for o in objects]
        self.assertEqual(ids, ['o1-1', 'o1-2', 'o2', 'o3', 'o4'])
        split = [h for h in hints if h['action'] == 'split']
        self.assertEqual(len(split), 1)
        self.assertEqual(split[0]['id'], 'o1')
        self.assertEqual(sorted(b[0] for b in split[0]['parts']), [20 * C, 60 * C])
        self.assertEqual([h for h in hints if h['action'] == 'merge'], [dict(action='merge', id='o2', merge_with='o3')])
        o4 = objects[-1]
        self.assertEqual(o4['position'], [1.0, 0.0, 3.2])
        self.assertEqual(o4['distance_m'], 3.2)
        self.assertAlmostEqual(objects[0]['distance_m'], 2.0, places=3)

    def test_keeper_resends_split_merge_names(self):
        keeper = ipc_mode.HintKeeper(forget_s=2., name_keep_s=10.)
        cand = lambda oid, x: dict(id=oid, index=0, class_id='obstacle', box=[x, 0, x + 10, 10], position=None)
        # 처음: Jetson이 o1을 나누고 o2·o3를 합침 → 그대로
        hints = [dict(action='split', id='o1', parts=[[0, 0, 5, 5], [5, 0, 10, 5]]), dict(action='merge', id='o2', merge_with='o3')]
        self.assertEqual(keeper.keep([cand('o1', 0), cand('o2', 20), cand('o3', 40)], hints, 0.), hints)
        # 다음: amr이 반영해 o1-1·o1-2, o2만 남음 → Jetson 근거가 없어도 다시 보냄(조각 박스는 지금 후보 박스, k 순)
        out = keeper.keep([cand('o1-2', 60), cand('o1-1', 50), cand('o2', 20)], [], 1.)
        self.assertEqual(out, [dict(action='split', id='o1', parts=[[50., 0., 60., 10.], [60., 0., 70., 10.]], resent=True),
                               dict(action='merge', id='o2', merge_with='o3', resent=True)])
        # o3가 따로 다시 나타나면(amr이 풀었음) 합치기를 잊는다. 조각이 하나만 남으면 나누기도 안 보냄
        self.assertEqual(keeper.keep([cand('o1-1', 50), cand('o2', 20), cand('o3', 40)], [], 2.), [])
        # 남는 쪽이 forget_s 넘게 안 보이면 잊는다
        keeper.keep([cand('o5', 0)], [dict(action='merge', id='o5', merge_with='o6')], 3.)
        self.assertEqual(keeper.keep([], [], 6.), [])
        self.assertEqual(keeper.keep([cand('o5', 0)], [], 6.5), [])
        # 이름: 비교한 결과, 비교 안 한 물체는 최근 이름(10초 안) 다시, name_vote 유지 이름도 다시, 기준 미만은 CLEAR_NAME
        objs = [dict(id='o7', name='kiosk', score=.7), dict(id='o8', name=None, score=.5)]
        self.assertEqual(keeper.name_hints(objs, {'o8': 'registered:kiosk'}, 10.), [('name', 'o7', 'kiosk', .7), ('clear_name', 'o8', '', .5)])
        self.assertEqual(keeper.name_hints([dict(id='o7'), dict(id='o9', name='our_amr', score=.66, held=True)], {}, 15.),
                         [('name', 'o7', 'kiosk', .7), ('name', 'o9', 'our_amr', .66)])
        self.assertEqual(keeper.name_hints([dict(id='o7')], {}, 21.), [])

    def test_yolo_extra_objects_use_their_cells_without_split(self):
        h, w = core.H // core.CELL, core.W // core.CELL
        labels = np.zeros((h, w), np.uint16)
        labels[10:30, 10:40] = 1   # detections[0] = YOLO cart
        obst = labels > 0
        dist = np.where(obst, 2.0, np.nan)
        v, u = np.mgrid[0:core.H, 0:core.W].astype(np.float32)
        xyz = ((u - 320) / 300 * 2, (v - 240) / 300 * 2, np.full(u.shape, 2.0, np.float32))
        extra = [dict(id='t5', index=0, class_id='cart', box=[40, 40, 160, 120], position=None)]
        objects, hints = ipc_mode.decide(np.zeros((0, h, w), bool), obst, dist, xyz, [], labels, dict(core.DEFAULTS), extra=extra)
        self.assertEqual(hints, [])
        self.assertEqual(len(objects), 1)
        self.assertEqual((objects[0]['id'], objects[0]['yolo']), ('t5', 'cart'))
        self.assertTrue(objects[0]['cells'][15, 20])
        self.assertAlmostEqual(objects[0]['distance_m'], 2.0)

    def test_keeper_with_name_vote_resends_only_held(self):
        # name_vote가 켜지면 jetson_objects가 name_keep_s 0으로 만든다: 자기 기억 없이 NameVote 유지 이름만 다시 보냄
        keeper = ipc_mode.HintKeeper(forget_s=2., name_keep_s=0.)
        self.assertEqual(keeper.name_hints([dict(id='o7', name='kiosk', score=.7)], {}, 10.), [('name', 'o7', 'kiosk', .7)])
        self.assertEqual(keeper.name_hints([dict(id='o7')], {}, 10.2), [])  # 비교 안 했고 held도 아님 → 안 보냄
        self.assertEqual(keeper.name_hints([dict(id='o7', name='kiosk', score=.68, held=True)], {}, 10.4), [('name', 'o7', 'kiosk', .68)])
        # NameVote 판단 보류(점수는 기준 이상, 횟수 부족)면 IPC 이름을 지우지 않는다
        self.assertEqual(keeper.name_hints([dict(id='o7', name=None, score=.65, pending=True)], {'o7': 'registered:kiosk'}, 10.5), [])
        # NameVote가 지우면(비교한 프레임, 이름 없음) IPC가 이름을 달고 있을 때 CLEAR_NAME
        self.assertEqual(keeper.name_hints([dict(id='o7', name=None, score=.5)], {'o7': 'registered:kiosk'}, 10.6), [('clear_name', 'o7', '', .5)])

    def test_no_split_when_footprints_overlap(self):
        masks, obst, dist, (x, y, z), cands, labels = scene()
        x[40 * C:80 * C, 60 * C:100 * C] = x[40 * C:80 * C, 20 * C:60 * C]   # 오른쪽 조각을 왼쪽과 같은 자리로(위아래로 겹친 책상 상판·다리처럼)
        objects, hints = ipc_mode.decide(masks, obst, dist, (x, y, z), cands, labels, self.cfg)
        self.assertNotIn('split', [h['action'] for h in hints])
        self.assertIn('o1', [o['id'] for o in objects])

    def test_labels_from_msg(self):
        grid = np.arange(GH * GW, dtype=np.uint16).reshape(GH, GW)
        padded = np.zeros((GH, GW + 2), np.uint16)
        padded[:, :GW] = grid
        out = ipc_mode.labels_from_msg('16UC1', GH, GW, (GW + 2) * 2, padded.astype('<u2').tobytes())
        self.assertTrue((out == grid).all())
        with self.assertRaises(ValueError):
            ipc_mode.labels_from_msg('16UC1; png', GH, GW, GW * 2, grid.tobytes())

    def test_label_size_checked(self):
        masks, obst, dist, xyz, cands, labels = scene()
        with self.assertRaises(ValueError):
            ipc_mode.decide(masks, obst, dist, xyz, cands, labels[:-1], self.cfg)


if __name__ == '__main__':
    unittest.main(verbosity=2)
