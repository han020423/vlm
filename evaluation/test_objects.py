"""Jetson 물체 노드 처리 모듈(src/objects/core.py)의 ROS·모델 없는 부분 시험."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.objects import core


class WallTests(unittest.TestCase):
    def test_quaternion_identity_and_yaw(self):
        self.assertTrue(np.allclose(core.quat_to_matrix(0, 0, 0, 1), np.eye(3)))
        # 광학 y축(아래) 둘레 90°: 상자 x축이 광학 -z로
        s = np.sqrt(0.5)
        R = core.quat_to_matrix(0, s, 0, s)
        self.assertTrue(np.allclose(R @ np.array([1, 0, 0]), [0, 0, -1], atol=1e-6))

    def test_point_inside_rotated_wall_box(self):
        # 카메라 정면 2m에 선 벽: 상자 x = 광학 x(가로), y = 광학 -y(위쪽), z = 광학 -z(법선, 카메라 쪽)
        R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], np.float32)
        walls = [([0, 0, 2.0], R, [2.0, 1.0, 0.2])]
        x = np.array([[0.0, 0.9, 1.1, 0.0, 0.0]], np.float32)
        y = np.array([[0.0, 0.0, 0.0, 0.0, 0.0]], np.float32)
        z = np.array([[2.05, 1.95, 2.0, 2.2, 0.0]], np.float32)
        self.assertEqual(core.in_walls(x, y, z, walls).tolist(), [[True, True, False, False, False]])

    def test_wall_pixels_removed_except_inside_amr_boxes(self):
        k = [100, 0, 320, 0, 100, 240, 0, 0, 1]
        depth = np.full((core.H, core.W), 2000, np.uint16)  # 정면 2m 평면
        plane = {'normal': [0, -1, 0], 'd': 0.5}  # 카메라 0.5m 높이, 광학 y 아래
        cfg = dict(core.DEFAULTS)
        R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], np.float32)
        walls = [([0, 0, 2.0], R, [20.0, 20.0, 0.2])]
        no_wall, _, _, _ = core.obstacle_cells(depth, k, plane, [], None, cfg)
        removed, _, _, _ = core.obstacle_cells(depth, k, plane, walls, None, cfg)
        keep = np.zeros((core.H, core.W), bool)
        keep[200:280, 280:360] = True
        kept, _, _, _ = core.obstacle_cells(depth, k, plane, walls, keep, cfg)
        self.assertGreater(no_wall.sum(), 0)
        self.assertEqual(removed.sum(), 0)
        self.assertGreater(kept[50:70, 70:90].sum(), 0)  # amr 박스 칸
        self.assertEqual(kept.sum(), kept[50:70, 70:90].sum())


class HelperTests(unittest.TestCase):
    def test_depth_roundtrip_with_ipc_encoder(self):
        from scripts.ipc_vlm import encode_depth
        rng = np.random.default_rng(1)
        depth = rng.integers(0, 6000, size=(384, 512), dtype=np.uint16)
        self.assertTrue(np.array_equal(core.decode_depth('16UC1; compressedDepth png', encode_depth(depth, 1.0)), depth))
        with self.assertRaises(ValueError):
            core.decode_depth('bgr8; png compressed bgr8', b'0' * 20)

    def test_to_processing_scales_image_depth_and_k(self):
        bgr = np.zeros((384, 512, 3), np.uint8)
        depth = np.arange(384 * 512, dtype=np.uint32).reshape(384, 512).astype(np.uint16)
        out_bgr, out_depth, k, s = core.to_processing(bgr, depth, [295.2, 0, 254.0, 0, 295.1, 191.9, 0, 0, 1])
        self.assertEqual(out_bgr.shape, (480, 640, 3))
        self.assertEqual(out_depth.dtype, np.uint16)
        self.assertTrue(np.isin(out_depth, depth).all())  # 최근접: 새 거리값 없음
        self.assertAlmostEqual(s, 1.25)
        self.assertAlmostEqual(k[0], 295.2 * 1.25, places=4)

    def test_box_helpers(self):
        self.assertAlmostEqual(core.box_iou([0, 0, 10, 10], [5, 0, 15, 10]), 50 / 150)
        m = np.zeros((120, 160), bool)
        m[10:12, 20:25] = True
        self.assertEqual(core.cell_box(m), [80, 40, 100, 48])


if __name__ == '__main__':
    unittest.main()
