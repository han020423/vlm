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


class NameVoteTests(unittest.TestCase):
    def vote(self):
        from src.objects.names import NameVote
        return NameVote(threshold=0.61, clear=0.56, window=3, need=2, switch=2)

    def test_needs_two_hits_and_holds_near_threshold(self):
        v = self.vote()
        names = [v.update('o1', dict(our_amr=s, kiosk=0.3), t)[0] for t, s in enumerate((0.63, 0.64, 0.59, 0.62, 0.58, 0.60))]
        self.assertEqual(names, [None, 'our_amr', 'our_amr', 'our_amr', 'our_amr', 'our_amr'])  # 0.59·0.58에도 안 지움

    def test_clears_when_average_drops(self):
        v = self.vote()
        for t, s in enumerate((0.7, 0.7, 0.5, 0.45)):
            name, _ = v.update('o1', dict(our_amr=s, kiosk=0.3), t)
        self.assertIsNone(name)  # 평균 (0.7+0.5+0.45)/3 = 0.55 < 0.56

    def test_single_wrong_frame_does_not_switch(self):
        v = self.vote()
        for t in range(3):
            v.update('o1', dict(our_amr=0.7, kiosk=0.3), t)
        self.assertEqual(v.update('o1', dict(our_amr=0.5, kiosk=0.72), 3)[0], 'our_amr')
        self.assertEqual(v.update('o1', dict(our_amr=0.5, kiosk=0.72), 4)[0], 'kiosk')  # 2번 연속이면 바꿈

    def test_held_and_forget(self):
        v = self.vote()
        for t in (0.0, 0.2):
            v.update('o1', dict(our_amr=0.7, kiosk=0.3), t)
        self.assertEqual(v.held('o1', 1.0)[0], 'our_amr')
        v.forget(4.0)
        self.assertIsNone(v.held('o1', 4.0))


class NegativeGalleryTests(unittest.TestCase):
    def test_vote_never_names_negative(self):
        from src.objects.names import NameVote
        v = NameVote(threshold=0.65, clear=0.56)
        for t in range(3):
            name, _ = v.update('o1', dict(neg_desk=0.8, black_chair=0.66), t)
        self.assertIsNone(name)
        for t in range(3, 6):
            v.update('o2', dict(neg_desk=0.5, black_chair=0.7), t)
        self.assertEqual(v.tracks['o2']['name'], 'black_chair')
        for t in range(6, 8):
            name, _ = v.update('o2', dict(neg_desk=0.8, black_chair=0.66), t)
        self.assertIsNone(name)  # 오답이 2번 연달아 1위면 이름을 내린다

    def test_recognize_skips_negative(self):
        class G:
            names = ['black_chair', 'neg_desk']
            def search(self, v):
                return np.array([[0.66, 0.75]] * len(v))
        obj = dict(source='box', box=[10, 10, 50, 50], distance_m=1.0, cells=None)
        original = core.embed
        core.embed = lambda dino, inputs: np.zeros((len(inputs), 4), np.float32)
        try:
            core.recognize(np.zeros((480, 640, 3), np.uint8), [obj], None, G(), dict(core.DEFAULTS, threshold=0.65))
        finally:
            core.embed = original
        self.assertIsNone(obj['name'])
        self.assertEqual(obj['scores'], {'black_chair': 0.66, 'neg_desk': 0.75})


if __name__ == '__main__':
    unittest.main()
