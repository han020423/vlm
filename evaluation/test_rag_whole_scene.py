"""배경을 포함한 사진의 네 가장자리가 전처리에서 잘리지 않는지 검증한다."""
import unittest
import numpy as np
from PIL import Image, ImageDraw
from src.rag_whole_scene import whole_scene_canvas, encode_whole_scene


class WholeSceneTests(unittest.TestCase):
    def test_all_four_edges_preserved_for_wide_and_tall_frames(self):
        for width, height in [(512, 256), (256, 512), (300, 300)]:
            with self.subTest(size=(width, height)):
                image = Image.new('RGB', (width, height), 'white')
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, width - 1, 15), fill='red')
                draw.rectangle((0, height - 16, width - 1, height - 1), fill='blue')
                draw.rectangle((0, 16, 15, height - 17), fill='green')
                draw.rectangle((width - 16, 16, width - 1, height - 17), fill='yellow')
                canvas, g = whole_scene_canvas(image)
                x, y = g['offset']; w, h = g['resized_size']
                self.assertEqual(canvas.getpixel((x + w // 2, y)), (255, 0, 0))
                self.assertEqual(canvas.getpixel((x + w // 2, y + h - 1)), (0, 0, 255))
                self.assertEqual(canvas.getpixel((x, y + h // 2)), (0, 128, 0))
                self.assertEqual(canvas.getpixel((x + w - 1, y + h // 2)), (255, 255, 0))
                self.assertEqual(canvas.size, (256, 256))
                self.assertFalse(g['object_crop']); self.assertFalse(g['center_crop'])
                if (x, y) != (0, 0):
                    self.assertEqual(canvas.getpixel((0, 0)), (128, 128, 128))

    def test_odd_dimensions_remain_within_canvas(self):
        for size in [(1920, 1081), (1, 500), (501, 1)]:
            canvas, g = whole_scene_canvas(Image.new('RGB', size))
            self.assertEqual(max(g['resized_size']), 256)
            self.assertTrue(all(1 <= v <= 256 for v in g['resized_size']))
            self.assertEqual(canvas.size, (256, 256))


if __name__ == '__main__':
    unittest.main()
