"""ACS 후처리 사진(scripts/ipc_vlm.Link.event_picture, src/ipc_view.render_scene)의 ROS 없는 단위 검사(11/20).

같은 촬영 시각 amr 결과가 있으면 화면과 같은 상자를 그리고('amr'), 없으면 이벤트 상자만('none'), 사진 크기는 원본과 같은지 본다.
"""
from collections import OrderedDict
from pathlib import Path
import sys
import threading
import types
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ipc_vlm import Link  # noqa: E402
from src import ipc_view  # noqa: E402

STAMP = 1_000_000_000


def fake_link(history):
    link = types.SimpleNamespace(config=dict(ipc={}), lock=threading.Lock(), amr_history=OrderedDict(history), boxes3d=OrderedDict(),
                                 label_grids=OrderedDict(), last_result=None, event_font=None,
                                 camera=types.SimpleNamespace(actual=dict(width=640), info=None))
    for name in ('amr_at', 'view3d', 'event_picture'):
        setattr(link, name, getattr(Link, name).__get__(link))
    return link


def gray_png():
    ok, png = cv2.imencode('.png', np.full((384, 512, 3), 128, np.uint8))
    return png.tobytes()


def decode(png):
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)


class EventPictureTests(unittest.TestCase):
    # amr 상자: 카메라 화소(640 폭) 중심 (320, 240), 크기 160×120 → 전송 512에서 (256, 192), 128×96
    ITEMS = [dict(id='t1', class_id='person', score=.9, bbox=[320., 240., 160., 120.], position=[0., 0., 1.5])]

    def test_same_time_amr_boxes_drawn(self):
        raw = gray_png()
        post, overlay = fake_link({STAMP + 20_000_000: (0., self.ITEMS)}).event_picture(raw, STAMP)
        self.assertEqual(overlay, 'amr')  # 20 ms 차이는 같은 시각(50 ms 안)
        a, b = decode(post), decode(raw)
        self.assertEqual(a.shape, b.shape)
        self.assertTrue((a[192, 192] != 128).any())  # 상자 왼쪽 변(256-64)에 선
        self.assertTrue((a[192, 256] == 128).all())  # 상자 가운데는 그대로

    def test_other_time_amr_not_used_but_event_boxes_drawn(self):
        raw = gray_png()
        block = dict(state='blocked', held_s=5., objects=[dict(id='o1', bbox=[100., 100., 40., 40.])])
        post, overlay = fake_link({STAMP + 300_000_000: (0., self.ITEMS)}).event_picture(raw, STAMP, block_item=block)
        self.assertEqual(overlay, 'none')  # 300 ms 떨어진 amr 결과는 다른 사진이라 안 씀
        a = decode(post)
        self.assertTrue((a[192, 192] == 128).all())  # amr 상자 없음
        self.assertGreater(a[100, 80, 2], 200)  # 막힘 빨간 상자 왼쪽 변(BGR의 R)

    def test_marked_number_box(self):
        post, _ = fake_link({}).event_picture(gray_png(), STAMP, marked=[dict(n=1, bbox=[300., 200., 60., 60.])])
        a = decode(post)
        self.assertGreater(a[200, 270, 2], 200)  # 4B 대상 번호 상자(빨강) 왼쪽 변

    def test_render_scene_size_and_no_objects(self):
        picture = np.full((384, 512, 3), 128, np.uint8)
        image = ipc_view.render_scene(picture)
        self.assertEqual(image.size, (512, 384))
        self.assertTrue((np.asarray(image) == 128).all())


if __name__ == '__main__':
    unittest.main()
