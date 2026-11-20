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

    def test_labels_and_colors_match_amr_window(self):
        objs = [dict(id='t3', class_id='person', score=.874, bbox=[0, 0, 1, 1], position=[0., 0., 2.]),
                dict(id='o5', class_id='registered:kiosk', score=.66, bbox=[0, 0, 1, 1], position=[.9, 0., 1.2]),
                dict(id='t5', class_id='registered:our_amr', score=.71, yolo=['forklift', .8], bbox=[0, 0, 1, 1], position=[0., 0., 2.]),
                dict(id='o7', class_id='obstacle', score=1., bbox=[0, 0, 1, 1], position=[0., 0., 1.2]),
                dict(id='o8', class_id='obstacle', score=1., bbox=[0, 0, 1, 1], position=[0., 0., float('nan')]),
                dict(id='f2', class_id='cart', score=.5, bbox=[0, 0, 1, 1], position=[0., 0., 3.])]
        self.assertEqual([V.amr_label(o) for o in objs],
                         ['person 0.87 ID:3 2.0m', 'registered:kiosk 0.66 1.5m', 'registered:our_amr 0.71 (forklift 0.80) ID:5 2.0m',
                          '1.2m', '', 'cart 0.50 3.0m'])
        # 11/20: 이름 없는 장애물에만 2B 분류(보류는 ?)를 거리 앞에, 이름 있는 물체는 그대로
        self.assertEqual([V.amr_label(objs[3], 'item'), V.amr_label(objs[3], 'structure?'), V.amr_label(objs[1], 'item')],
                         ['item 1.2m', 'structure? 1.2m', 'registered:kiosk 0.66 1.5m'])
        c = V.amr_colors(objs)
        # 11/20: 등록 이름은 YOLO 물체(t5)라도 보라, 이름 없는 YOLO 초록
        self.assertEqual((c['t3'], c['o5'], c['t5'], c['f2']), (V.AMR_YOLO, V.AMR_REGISTERED, V.AMR_REGISTERED, V.AMR_YOLO))
        # 장애물은 번호마다 고정 색: 목록 순서를 바꿔도 같고, 등록 보라·YOLO 초록은 쓰지 않음
        again = V.amr_colors(list(reversed(objs)))
        self.assertEqual((c['o7'], c['o8']), (again['o7'], again['o8']))
        self.assertTrue(all(v in V.AMR_PALETTE for v in (c['o7'], c['o8'])))
        self.assertNotIn(V.AMR_REGISTERED, V.AMR_PALETTE)
        self.assertNotIn((255, 130, 200), V.AMR_PALETTE)  # 분홍 뺌


if __name__ == '__main__':
    unittest.main(verbosity=2)
