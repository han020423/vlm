"""검색 입력의 모든 영역을 보존하는 비율 유지 축소와 회색 여백 전처리."""
import time

import numpy as np
from PIL import Image


def whole_scene_canvas(image):
    """객체 선택·중앙 자르기 없이 원본 전체를 256 정사각형 안에 넣는다."""
    image = image.convert('RGB')
    width, height = image.size
    scale = 256 / max(width, height)
    resized = (max(1, round(width * scale)), max(1, round(height * scale)))
    offset = ((256 - resized[0]) // 2, (256 - resized[1]) // 2)
    canvas = Image.new('RGB', (256, 256), (128, 128, 128))
    canvas.paste(image.resize(resized, Image.Resampling.BILINEAR), offset)
    geometry = {'original_size': [width, height], 'resized_size': list(resized),
                'offset': list(offset), 'padding_rgb': [128, 128, 128],
                'object_crop': False, 'center_crop': False}
    return canvas, geometry


def encode_whole_scene(encoder, path):
    """기존 TensorRT 가중치에 전체 사진을 매번 인코딩하고 구간 시간을 반환한다."""
    started = time.perf_counter()
    with Image.open(path) as image:
        image = image.convert('RGB')
    read_end = time.perf_counter()
    canvas, geometry = whole_scene_canvas(image)
    tensor = np.ascontiguousarray(np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / np.float32(255))
    prep_end = time.perf_counter()
    vector = encoder.encode_tensor(tensor)
    end = time.perf_counter()
    return vector, {'image_read_ms': (read_end - started) * 1000,
                    'preprocess_ms': (prep_end - read_end) * 1000,
                    'trt_transfer_encode_normalize_ms': (end - prep_end) * 1000,
                    'encode_total_ms': (end - started) * 1000,
                    'geometry': geometry}, canvas
