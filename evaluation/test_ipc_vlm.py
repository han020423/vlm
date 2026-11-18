"""ROS 전송용 전처리가 기존 VLM 입력과 같고 비정상 크기를 거부하는지 확인한다."""
import base64
from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.ipc_vlm import check_result, encode_image
from scripts.jetson_vlm import png_dimensions
from src.fast_state import encode_frame


class TransportTests(unittest.TestCase):
    def test_preprocessing_matches_existing_path512(self):
        import numpy as np
        rng = np.random.default_rng(123)
        for shape in [(800,1280,3),(1080,1920,3),(1280,800,3),(90,120,3)]:
            with self.subTest(shape=shape):
                frame = rng.integers(0,256,size=shape,dtype=np.uint8)
                uri,metadata = encode_frame(frame,512,'opencv_area')
                raw = encode_image(frame)
                self.assertEqual(raw,base64.b64decode(uri.split(',',1)[1]))
                self.assertEqual(png_dimensions(raw),tuple(metadata['sent_size']))

    def test_reject_invalid_png_before_decode(self):
        for raw in (b'',b'JPEG'+b'0'*100):
            with self.assertRaises(ValueError):
                png_dimensions(raw)
        for width,height in [(513,1),(1,513),(0,1),(1,0),(100000,100000)]:
            raw = b'\x89PNG\r\n\x1a\n'+struct.pack('>I',13)+b'IHDR'+struct.pack('>II',width,height)+b'0'*9
            with self.assertRaises(ValueError):
                png_dimensions(raw)


class DepthTransportTests(unittest.TestCase):
    """depth_enable: 정렬 깊이를 compressedDepth(12바이트 헤더 + 16비트 PNG)로 무손실 전송하고 컬러와 짝짓는다."""
    def test_depth_is_nearest_scaled_and_lossless(self):
        import cv2
        import numpy as np
        from scripts.ipc_vlm import encode_depth, send_ratio
        rng = np.random.default_rng(7)
        depth = rng.integers(0, 6000, size=(480, 640), dtype=np.uint16)
        ratio = send_ratio(np.zeros((480, 640, 3), np.uint8))
        raw = encode_depth(depth, ratio)
        fmt, p0, p1 = struct.unpack('<iff', raw[:12])
        self.assertEqual((fmt, p0, p1), (1, 0., 0.))
        decoded = cv2.imdecode(np.frombuffer(raw[12:], np.uint8), cv2.IMREAD_UNCHANGED)
        self.assertEqual(decoded.dtype, np.uint16)
        self.assertEqual(decoded.shape, (384, 512))
        expected = cv2.resize(depth, (512, 384), interpolation=cv2.INTER_NEAREST)
        self.assertTrue(np.array_equal(decoded, expected))
        # 축소 결과의 값은 원본 깊이 값 중 하나여야 한다(보간으로 새 거리가 생기지 않음).
        self.assertTrue(np.isin(decoded, depth).all())

    def test_depth_pairs_with_color_within_slop(self):
        import threading
        import numpy as np
        from scripts.ipc_vlm import RosCamera
        cam = RosCamera({'topic': '/camera/color/image_raw'}, threading.Event())
        a, b = np.zeros((2, 2), np.uint16), np.ones((2, 2), np.uint16)
        cam.depths.extend([(1_000_000_000, a), (1_033_000_000, b)])
        cam.info = 'info'
        depth, info = cam.depth_for(1_030_000_000, 15_000_000)
        self.assertIs(depth, b)
        self.assertEqual(info, 'info')
        depth, _ = cam.depth_for(1_060_000_000, 15_000_000)
        self.assertIsNone(depth)


class RegistryPackageTests(unittest.TestCase):
    """amr 갤러리 폴더 → Jetson으로 보낼 묶음: 박스 둘레만 잘라 줄이고 박스 좌표를 바꾼다. 버전은 meta.json으로 정한다."""
    def make(self, root, description='white kiosk'):
        import cv2
        import numpy as np
        folder = Path(root)/'objects'/'kiosk'
        (folder/'images').mkdir(parents=True, exist_ok=True)
        image = np.zeros((3000, 2000, 3), np.uint8)
        image[1000:2000, 800:1200] = 255
        cv2.imwrite(str(folder/'images'/'001.jpg'), image)
        meta = dict(schema_version=1, name='kiosk', category='fixed_equipment', description=description,
                    images=[dict(file='001.jpg', box=[800., 1000., 1200., 2000.])])
        (folder/'meta.json').write_text(__import__('json').dumps(meta), encoding='utf-8')
        (Path(root)/'objects'/'.kiosk.staging').mkdir(exist_ok=True)  # 등록 중 임시 폴더는 무시

    def test_package_crops_box_and_versions(self):
        import base64
        import tempfile
        import cv2
        import numpy as np
        from scripts.ipc_vlm import registry_package, registry_version
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            package = registry_package(root)
            self.assertEqual([o['name'] for o in package['objects']], ['kiosk'])
            image = package['objects'][0]['images'][0]
            crop = cv2.imdecode(np.frombuffer(base64.b64decode(image['jpeg_b64']), np.uint8), cv2.IMREAD_COLOR)
            self.assertLessEqual(max(crop.shape[:2]), 640)
            x1, y1, x2, y2 = (int(round(v)) for v in image['box'])
            inside = crop[y1+5:y2-5, x1+5:x2-5].mean()
            self.assertGreater(inside, 240)  # 바뀐 박스 안이 흰 물체
            self.assertLess(crop[:max(1, y1-5)].mean(), 15)
            before = registry_version(root)
            self.assertEqual(before, package['gallery_version'])
            self.make(root, 'white kiosk with a screen')
            self.assertNotEqual(registry_version(root), before)

    def test_jetson_reads_package(self):
        import tempfile
        from scripts.ipc_vlm import registry_package
        from src.objects.core import photos_from_package
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            photos, objects = photos_from_package(registry_package(root))
        self.assertEqual(len(photos), 1)
        self.assertEqual(photos[0]['name'], 'kiosk')
        self.assertEqual(objects, [dict(name='kiosk', category='fixed_equipment', description='white kiosk', images=1)])


class RecordTests(unittest.TestCase):
    def test_detections_json_keeps_box_class_position(self):
        from types import SimpleNamespace as N
        from scripts.ipc_vlm import detections_json
        result = N(hypothesis=N(class_id='registered:our_amr', score=0.7), pose=N(pose=N(position=N(x=1.0, y=2.0, z=3.0))))
        det = N(id='d0', results=[result], bbox=N(center=N(position=N(x=10.0, y=20.0)), size_x=4.0, size_y=6.0))
        empty = N(id='d1', results=[], bbox=N(center=N(position=N(x=0.0, y=0.0)), size_x=1.0, size_y=1.0))
        out = detections_json(N(detections=[det, empty]))
        self.assertEqual(out[0], dict(id='d0', class_id='registered:our_amr', score=0.7, bbox=[10.0, 20.0, 4.0, 6.0], position=[1.0, 2.0, 3.0]))
        self.assertIsNone(out[1]['class_id'])


class ViewTests(unittest.TestCase):
    OBJECTS = [dict(id='t3', class_id='person', score=0.9, bbox=[100, 100, 40, 80], position=[0, 0, float('nan')]),
               dict(id='a', class_id='registered:our_amr', score=0.7, bbox=[400, 200, 100, 60], position=[0.5, 0, 0.8]),
               dict(id='o', class_id='obstacle', score=1.0, bbox=[256, 150, 30, 30], position=[0, 0, 4.2])]

    def test_rows_sorted_by_distance_with_direction(self):
        from src.ipc_view import object_rows
        rows, total = object_rows(self.OBJECTS, 512)
        self.assertEqual(total, 3)
        # 11/17부터 YOLO 점수·등록 유사도를 붙이고, 11/18부터 이름 없는 장애물에 2B 분류를 괄호로 붙인다(장애물 점수는 안 씀).
        self.assertEqual(rows, ['our_amr 0.70  0.8m  오른쪽', '장애물  4.2m  가운데', '사람 0.90 #3  거리 없음  왼쪽'])
        rows, _ = object_rows(self.OBJECTS, 512, categories={'o': '놓인 물체', 'a': '건물 구조'})
        self.assertEqual(rows[:2], ['our_amr 0.70  0.8m  오른쪽', '장애물(놓인 물체)  4.2m  가운데'])

    def test_view_keys_work_in_english_and_korean_input(self):
        from src.ipc_view import view_key
        self.assertEqual([view_key(c) for c in 'bNwpDf'], ['boxes', 'names', 'region', 'path', 'depth', 'far'])
        self.assertEqual(view_key('ㅇ'), 'depth')
        self.assertEqual([view_key(c) for c in 'oLtSㅐㅣㅅㄴ'], ['box3d', 'segment', 'trails', 'save'] * 2)
        self.assertIsNone(view_key('x'))
        self.assertIsNone(view_key(''))

    def test_overlay_hides_far_unless_asked(self):
        from PIL import Image
        from src.ipc_view import load_font, overlay
        font, korean = load_font(14)
        image = Image.new('RGB', (640, 480))
        self.assertEqual(overlay(image, self.OBJECTS, 1.25, far=False, font=font, korean=korean), 2)  # 거리 없는 사람은 표시
        self.assertEqual(overlay(image, self.OBJECTS, 1.25, far=True, font=font, korean=korean), 3)

    def test_region_masks_find_floor_and_wall(self):
        import numpy as np
        from src.ipc_view import quat_matrix, region_masks
        # 카메라 높이 0.5m 수평, 광학 y가 아래. 바닥 높이 = -y + 0.5 (normal=[0,-1,0], d=0.5)
        k = [320, 0, 320, 0, 320, 240, 0, 0, 1]
        plane = dict(normal=[0, -1, 0], d=0.5, camera_k=k, image_width=640)
        depth = np.zeros((480, 640), np.uint16)
        v = np.arange(480, dtype=np.float64)[:, None]
        with np.errstate(divide='ignore'):
            ground = np.where(v > 240, 0.5 * 320 / (v - 240 + 1e-6) * 1000, 0)  # 바닥 위 점의 깊이
        depth[240:] = np.clip(ground[240:], 0, 8000).astype(np.uint16) * np.ones((1, 640), np.uint16)
        depth[:200, :300] = 2000  # 앞 2m 벽: 왼쪽 위
        walls = [(np.array([-1.0, -0.8, 2.0], np.float32), quat_matrix(0, 0, 0, 1), np.array([2.0, 1.0, 0.1], np.float32))]
        floor, wall = region_masks(depth, plane, walls)
        self.assertGreater(floor[80:].mean(), 0.9)   # 아래쪽은 바닥
        self.assertFalse(floor[:40].any())
        self.assertGreater(wall[:40, :60].mean(), 0.5)   # 벽 칸
        self.assertFalse(wall[80:].any())

    def test_trails_follow_tracked_objects_only(self):
        from src.ipc_view import Trails
        trails = Trails(length=3, keep_s=2.0)
        person = lambda x: dict(id='t3', class_id='person', bbox=[x, 100, 40, 80])
        other = dict(id='f0', class_id='person', bbox=[10, 10, 5, 5])
        for at, x in ((1.0, 10), (1.0, 99), (1.2, 20), (1.4, 30), (1.6, 40)):
            trails.update([person(x), other], at)
        self.assertEqual(list(trails.paths), ['t3'])                     # f 번호는 추적 전이라 선을 안 그린다
        self.assertEqual([p[0] for p in trails.paths['t3']['points']], [20, 30, 40])  # 같은 결과는 한 번만, 최근 3개
        trails.update([], 4.0)
        self.assertEqual(trails.paths, {})                               # 2초 넘게 안 보이면 지운다

    def test_depth_blend_keeps_pixels_without_depth(self):
        import numpy as np
        from src.ipc_view import depth_blend
        picture = np.full((48, 64, 3), 100, np.uint8)
        depth = np.zeros((24, 32), np.uint16)
        depth[:12] = 2000
        out = depth_blend(picture, depth)
        self.assertTrue((out[40:] == 100).all())
        self.assertFalse((out[:10] == 100).all())


class OutputModeTests(unittest.TestCase):
    SENT = {'stamp_ns': 7, 'input_sha256': 'abc'}
    STATES = {'people': 'present', 'equipment': 'not_observed', 'path': 'clear'}

    def item(self, **extra):
        return dict(schema_version=1, path_mode='path512_v2', stamp_ns=7, input_sha256='abc', **extra)

    def test_existing_result_without_output_mode_is_states(self):
        self.assertEqual(check_result(self.item(success=True, states=self.STATES), self.SENT), 'states')

    def test_sentence_requires_description_not_states(self):
        ok = self.item(output_mode='sentence', success=True, description='A person stands near a rack.')
        self.assertEqual(check_result(ok, self.SENT), 'sentence')
        with self.assertRaises(ValueError):
            check_result(self.item(output_mode='sentence', success=True, description=' '), self.SENT)
        # 실패 응답은 원문 없이도 실패로 기록한다.
        self.assertEqual(check_result(self.item(output_mode='sentence', success=False, error='x'), self.SENT), 'sentence')

    def test_append_summary_keeps_states_when_summary_fails(self):
        failed = self.item(output_mode='append_summary', success=False, state_success=True,
                           states=self.STATES, summary_success=False)
        self.assertEqual(check_result(failed, self.SENT), 'append_summary')
        with self.assertRaises(ValueError):
            check_result(dict(failed, input_sha256='other'), self.SENT)
        with self.assertRaises(ValueError):
            check_result(dict(failed, states=dict(self.STATES, path='open')), self.SENT)

    def test_reject_unknown_mode_and_metadata(self):
        with self.assertRaises(ValueError):
            check_result(self.item(output_mode='event_json', success=False), self.SENT)
        with self.assertRaises(ValueError):
            check_result(dict(self.item(success=True, states=self.STATES), stamp_ns=8), self.SENT)


if __name__=='__main__':
    unittest.main(verbosity=2)
