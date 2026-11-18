"""IPC 화면 3D 상자·분할 색칠(src/ipc_view.box_corners·overlay3d·segment_blend, 11/18)의 ROS 없는 단위 검사.
실행(cv2 필요): python3 evaluation/test_ipc_view3d.py
"""
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import ipc_view as V  # noqa: E402

K = [300., 0, 320., 0, 300., 240., 0, 0, 1.]


def box(z=2., size=(1., .5, .8)):
    return (np.array([0., 0., z], np.float32), np.eye(3, dtype=np.float32), np.array(size, np.float32))


class View3dTests(unittest.TestCase):
    def test_corners_project_like_amr(self):
        uv = V.box_corners(box(), K)
        # x 반폭 0.5 m, 앞 1.6~2.4 m → 가까운 면 u = 320 ± 0.5*300/1.6
        self.assertAlmostEqual(float(uv[:, 0].min()), 320 - .5 * 300 / 1.6, places=3)
        self.assertAlmostEqual(float(uv[:, 0].max()), 320 + .5 * 300 / 1.6, places=3)
        self.assertIsNone(V.box_corners(box(z=.3), K))  # 꼭짓점이 카메라 앞 0.2 m 안쪽
        rot = V.quat_matrix(0., 0., np.sin(np.pi / 4), np.cos(np.pi / 4))  # z축 90° 회전: 상자 x축 = 광학 y축
        self.assertTrue(np.allclose(rot[:, 0], [0, 1, 0], atol=1e-6))

    def test_overlay3d_falls_back_to_rectangle(self):
        img = Image.new('RGB', (512, 384))
        objs = [dict(id='o1', class_id='obstacle', score=1., bbox=[256, 192, 80, 60], position=[0, 0, 2.]),
                dict(id='t2', class_id='person', score=.9, bbox=[100, 192, 40, 120], position=[-1, 0, 2.5])]
        n = V.overlay3d(img, objs, {'o1': box()}, K, 512 / 640, 1., font=None, korean=False)
        self.assertEqual(n, 2)  # o1은 3D, t2는 사각형
        self.assertGreater(np.asarray(img).sum(), 0)

    def test_segment_blend_colors_only_object_cells(self):
        pic = np.full((480, 640, 3), 100, np.uint8)
        grid = np.zeros((120, 160), np.uint16)
        grid[30:60, 40:80] = 1   # objects[0]
        grid[0:10, 0:10] = 2     # objects[1]: 5 m라 far 꺼짐이면 안 칠함
        grid[100:110, 0:10] = 9  # 없는 번호는 무시
        objs = [dict(id='o1', class_id='obstacle', bbox=[0, 0, 1, 1], position=[0, 0, 1.]),
                dict(id='o2', class_id='obstacle', bbox=[0, 0, 1, 1], position=[0, 0, 5.])]
        out = V.segment_blend(pic, grid, objs, far=False)
        self.assertFalse((out[150, 200] == 100).all())   # 칠함(칸 4 px)
        self.assertTrue((out[10, 10] == 100).all())      # 먼 물체
        self.assertTrue((out[410, 10] == 100).all())     # 없는 번호
        self.assertTrue((out[300, 600] == 100).all())    # 물체 밖
        self.assertTrue((V.segment_blend(pic, grid, objs, far=True)[10, 10] != 100).any())


if __name__ == '__main__':
    unittest.main(verbosity=2)
