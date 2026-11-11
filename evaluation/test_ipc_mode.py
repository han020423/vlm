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
        self.assertEqual([h for h in hints if h['action'] == 'merge'], [dict(action='merge', id='o3', merge_with='o2')])
        o4 = objects[-1]
        self.assertEqual(o4['position'], [1.0, 0.0, 3.2])
        self.assertEqual(o4['distance_m'], 3.2)
        self.assertAlmostEqual(objects[0]['distance_m'], 2.0, places=3)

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
