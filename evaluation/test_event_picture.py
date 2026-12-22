"""ACS 후처리 사진(scripts/ipc_vlm.Link.event_picture, src/ipc_view.render_scene)의 ROS 없는 단위 검사(11/20).

같은 촬영 시각 amr 결과가 있으면 화면과 같은 상자를 그리고('amr'), 없으면 이벤트 상자만('none'), 사진 크기는 원본과 같은지 본다.
12/22: ACS 사진은 이름 있는 물체만 + 한글 이름만 그리는지(NamesOnlyTests), IPC 화면 쪽 그림(기본 style)은 그대로인지도 본다.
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

    def test_amr_frames_and_photo(self):
        """amr 결과가 온 촬영 시각 프레임을 512로 줄여 두고(keep_amr_frame), 이벤트 때 가까운 amr 결과 사진을 고른다(amr_photo)."""
        frames = [(i, 0., STAMP + i*100_000_000, np.full((800, 1280, 3), i*20, np.uint8)) for i in range(5)]
        link = fake_link({})
        link.amr_frames = OrderedDict()
        link.camera.recent_frames = lambda: frames
        for name in ('keep_amr_frame', 'amr_photo'):
            setattr(link, name, getattr(Link, name).__get__(link))
        link.keep_amr_frame(STAMP + 100_000_000)
        link.keep_amr_frame(STAMP + 300_000_000)
        link.keep_amr_frame(STAMP + 999)  # 같은 stamp 프레임 없음 → 안 둠
        self.assertEqual(list(link.amr_frames), [STAMP + 100_000_000, STAMP + 300_000_000])
        self.assertEqual(link.amr_frames[STAMP + 100_000_000].shape, (320, 512, 3))  # 전송 크기
        near, png = link.amr_photo(STAMP + 250_000_000)
        self.assertEqual(near, STAMP + 300_000_000)
        self.assertEqual(decode(png)[0, 0, 0], 60)
        self.assertEqual(link.amr_photo(STAMP + 250_000_000, before=True)[0], STAMP + 100_000_000)  # 4B: 본 사진 이전 결과
        self.assertEqual(link.amr_photo(STAMP + 5_000_000_000), (None, None))  # 1초 밖

    def test_render_scene_size_and_no_objects(self):
        picture = np.full((384, 512, 3), 128, np.uint8)
        image = ipc_view.render_scene(picture)
        self.assertEqual(image.size, (512, 384))
        self.assertTrue((np.asarray(image) == 128).all())


class NamesOnlyTests(unittest.TestCase):
    """12/22: ACS 사진은 12/21 객체탐지 화면처럼 이름 있는 물체만 + 한글 이름만(render_scene style names_ko)."""
    # 카메라 화소(640 폭) → 전송 512: 사람 x 192~320·y 144~240, 키오스크 x 48~112·y 200~280, 이름 없는 장애물 x 392~472·y 80~160
    MIX = [dict(id='t1', class_id='person', score=.9, bbox=[320., 240., 160., 120.], position=[0., 0., 1.5]),
           dict(id='o2', class_id='registered:kiosk', score=.7, bbox=[100., 300., 80., 100.], position=[-1., 0., 2.]),
           dict(id='o3', class_id='obstacle', score=1., bbox=[540., 150., 100., 100.], position=[1., 0., 2.])]
    GREEN, MAGENTA, RED = [0, 230, 0], [255, 0, 255], [40, 40, 255]  # BGR: YOLO 초록, 등록 이름 보라, 막힘 빨강

    def test_labels_are_korean_names_only(self):
        objs = [dict(id='t3', class_id='person', score=.874, position=[0., 0., 2.]),
                dict(id='o5', class_id='registered:kiosk', score=.66, position=[.9, 0., 1.2]),
                dict(id='t5', class_id='registered:our_amr', score=.71, yolo=['forklift', .8]),
                dict(id='t6', class_id='AMR', score=.6), dict(id='t7', class_id='palletjack', score=.6),
                dict(id='f2', class_id='cart', score=.5), dict(id='t8', class_id='forklift', score=.5),
                dict(id='o6', class_id='registered:black_chair', score=.7), dict(id='o9', class_id='registered:new_thing', score=.7),
                dict(id='t9', class_id='registered:', score=.7, yolo=['person', .8]),
                dict(id='o7', class_id='obstacle', score=1., position=[0., 0., 1.2]), dict(id='o8', class_id=''), dict(id='o10')]
        self.assertEqual([ipc_view.name_label(o) for o in objs],
                         ['사람', '키오스크', 'AMR', 'AMR', '핸드 파렛트', '카트', '지게차', '검은 의자', '물건', '사람', '', '', ''])
        self.assertEqual([ipc_view.is_named(o) for o in objs], [True]*10 + [False]*3)
        # 한글 글꼴이 없을 때(korean 거짓)는 영어 이름만. 점수·거리·번호는 어느 쪽에도 없다.
        self.assertEqual([ipc_view.name_label(o, korean=False) for o in objs[:3] + objs[10:11]], ['person', 'kiosk', 'our_amr', ''])

    def test_only_named_objects_drawn(self):
        raw = gray_png()
        post, overlay = fake_link({STAMP: (0., self.MIX)}).event_picture(raw, STAMP)
        self.assertEqual(overlay, 'amr')
        a = decode(post)
        self.assertEqual(a[192, 192].tolist(), self.GREEN)    # 사람 상자 왼쪽 변: YOLO 초록
        self.assertEqual(a[240, 48].tolist(), self.MAGENTA)   # 키오스크 상자 왼쪽 변: 등록 이름 보라
        self.assertTrue((a[40:200, 352:512] == 128).all())    # 이름 없는 장애물: 상자·글씨 자리까지 원본 그대로
        self.assertTrue((a[192, 256] == 128).all())           # 상자 안은 그대로(칸 번호 영상 없음)
        label = a[118:144, 192:260].reshape(-1, 3)             # 사람 상자 왼쪽 위 바로 위: 검은 바탕 + 초록 글씨
        self.assertTrue((label == 0).all(1).any())
        self.assertTrue((label == self.GREEN).all(1).any())
        self.assertTrue((a[144:240, 330:352] == 128).all())   # 이름 뒤에 붙던 점수·번호·거리 글씨 자리(상자 오른쪽)는 비어 있음

    def test_segment_and_3d_only_for_named(self):
        grid = np.zeros((120, 160), np.uint16)
        grid[70:74, 70:90] = 1     # 사람(MIX[0]) 칸 → 512 사진 x 224~288, y 224~236
        grid[30:40, 130:140] = 3   # 이름 없는 장애물(MIX[2]) 칸 → x 416~448, y 96~128
        box = (np.array([0., 0., 2.], np.float32), np.eye(3, dtype=np.float32), np.array([1., .5, .8], np.float32))
        far = (np.array([1., 0., 2.], np.float32), np.eye(3, dtype=np.float32), np.array([.4, .4, .4], np.float32))
        pictures = []
        for boxes in ({'t1': box}, {'t1': box, 'o3': far}):
            link = fake_link({STAMP: (0., self.MIX)})
            link.label_grids[STAMP], link.boxes3d[STAMP] = grid, boxes
            link.camera.info = types.SimpleNamespace(k=[300., 0, 320., 0, 300., 240., 0, 0, 1.])
            pictures.append(decode(link.event_picture(gray_png(), STAMP)[0]))
        a = pictures[0]
        self.assertGreater(int(a[230, 256, 1]), int(a[230, 256, 0]))  # 사람 칸은 초록 쪽으로 색칠
        self.assertTrue((a[40:200, 352:512] == 128).all())            # 장애물 칸은 색칠 안 함
        # 사람은 3D 상자(가까운 면 u = (320 ± 0.5*300/1.6)*0.8 = 181~331)로 그려 사각형 왼쪽 변(192)에는 선이 없다
        self.assertTrue((a[170, 192] == 128).all())
        self.assertEqual(a[192, 181].tolist(), self.GREEN)
        self.assertTrue((pictures[0] == pictures[1]).all())           # 이름 없는 장애물은 3D 상자가 있어도 안 그림

    def test_block_box_text_is_object_name(self):
        by_id = {o['id']: o for o in self.MIX}
        self.assertEqual(ipc_view.block_name(dict(id='o2', class_id='registered:kiosk')), '키오스크')
        self.assertEqual(ipc_view.block_name(dict(id='o3', class_id='obstacle')), '장애물')
        self.assertEqual(ipc_view.block_name(dict(id='t1'), by_id), '사람')        # 설명에 이름이 없으면 같은 번호 amr 결과 이름
        self.assertEqual(ipc_view.block_name(dict(id='o2-1'), by_id), '키오스크')  # 나눈 물체는 원래 물체 이름
        self.assertEqual(ipc_view.block_name(dict(id='o3-1'), by_id), '장애물')
        self.assertEqual([ipc_view.block_name(dict(id=i), by_id, korean=False) for i in ('o2', 'o3')], ['kiosk', 'obstacle'])
        self.assertEqual(ipc_view.block_ids(dict(objects=[dict(id='o2-1', bbox=[1, 1, 1, 1]), dict(id='o4')])), {'o2-1', 'o2'})
        # 사진: 이름 없는 막은 물체(o3)는 빨간 상자 + 검은 바탕 글씨만, amr 색 상자는 없음
        block = dict(state='blocked', held_s=5., objects=[dict(id='o3', class_id='obstacle', bbox=[432., 120., 80., 80.])])
        a = decode(fake_link({STAMP: (0., self.MIX)}).event_picture(gray_png(), STAMP, block_item=block)[0])
        self.assertEqual(a[120, 392].tolist(), self.RED)                     # 막힘 빨간 상자 왼쪽 변
        self.assertTrue((a[100:140, 400:465] == 128).all())                  # 상자 안은 그대로
        label = a[54:80, 392:470].reshape(-1, 3)
        self.assertTrue((label == 0).all(1).any())                           # 글씨는 검은 바탕
        self.assertTrue((label == self.RED).all(1).any())                    # 빨간 글씨
        self.assertEqual(a[192, 192].tolist(), self.GREEN)                   # 이름 있는 물체는 그대로 그림

    def test_blocking_named_object_label_once(self):
        """이름 있는 물체가 막으면 그 물체 이름은 빨간 상자 글씨로 한 번만(물체 색 글씨를 겹쳐 쓰지 않음)."""
        block = dict(state='blocked', held_s=5., objects=[dict(id='o2', class_id='registered:kiosk', bbox=[80., 240., 64., 80.])])
        a = decode(fake_link({STAMP: (0., self.MIX)}).event_picture(gray_png(), STAMP, block_item=block)[0])
        label = a[170:200, 40:140].reshape(-1, 3)
        self.assertTrue((label == self.RED).all(1).any())
        self.assertFalse((label == self.MAGENTA).all(1).any())

    def test_no_korean_font_does_not_crash(self):
        from PIL import ImageFont
        picture = np.full((384, 512, 3), 128, np.uint8)
        block = dict(state='blocked', held_s=5., objects=[dict(id='o3', class_id='obstacle', bbox=[432., 120., 80., 80.])])
        for font in (None, ImageFont.load_default()):
            image = ipc_view.render_scene(picture, objects=ipc_view.rescale(self.MIX, .8), font=font, korean=False,
                                          block_item=block, style='names_ko')
            self.assertEqual(image.size, (512, 384))
            self.assertFalse((np.asarray(image) == 128).all())

    def test_screen_style_unchanged_by_default(self):
        """IPC 화면(style 기본 detail)은 예전처럼 이름 없는 장애물도 그린다. 모르는 style은 오류."""
        picture = np.full((384, 512, 3), 128, np.uint8)
        objs = ipc_view.rescale(self.MIX, .8)
        detail = np.asarray(ipc_view.render_scene(picture, objects=objs, korean=False))
        self.assertFalse((detail[40:200, 352:512] == 128).all())   # 장애물 상자·거리 글씨
        names = np.asarray(ipc_view.render_scene(picture, objects=objs, korean=False, style='names_ko'))
        self.assertTrue((names[40:200, 352:512] == 128).all())
        with self.assertRaises(ValueError):
            ipc_view.render_scene(picture, style='names')


if __name__ == '__main__':
    unittest.main()
