"""평가용 통로 그리기. 그리기 함수는 실시간 프로그램과 같은 src/corridor.py를 쓴다.

dim_outside_corridor는 깊이 영상으로 통로 공간(바닥에서 max_h 높이까지) 밖의 화소를 어둡게 한다(평가 전용).
기본 범위는 평가 이력 재현을 위해 10/26 값(옆 ±0.45m, 0.3~5m)을 유지한다. 호출 시 범위를 넘긴다.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corridor import draw_corridor  # noqa: E402,F401
from src.corridor import corridor_polygon as _polygon  # noqa: E402

HALF_W, NEAR_Z, FAR_Z = .45, .3, 5.0  # 10/26 초안 값(반폭 규칙 초안, 최대 거리 amr obstacle_max_range_m)
MAX_H = 2.0  # 통로 공간 높이(m): 서 있는 사람 키를 덮는 값


def corridor_polygon(camera_k, plane, half_w=HALF_W, near_z=NEAR_Z, far_z=FAR_Z):
    return _polygon(camera_k, plane, half_w, near_z, far_z)


def corridor_mask(depth_m, camera_k, plane, half_w=HALF_W, near_z=NEAR_Z, far_z=FAR_Z, max_h=MAX_H):
    """깊이(m, 0=없음)와 같은 크기의 통로 공간 마스크.

    통로 공간(바닥 위 max_h까지) 안의 화소 + 통로 바닥 다각형(초록 영역)은 남긴다.
    깊이가 없는 화소는 통로 밖으로 본다(초록 영역 안이면 남음)."""
    fx, cx, fy, cy = camera_k[0], camera_k[2], camera_k[4], camera_k[5]
    h, w = depth_m.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_m
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    n, d = plane['normal'], plane['d']
    height = n[0] * x + n[1] * y + n[2] * z + d  # 바닥 위 높이(법선이 위쪽, -y)
    inside = (z > 0) & (np.abs(x) <= half_w) & (z >= near_z) & (z <= far_z) & (height >= -.1) & (height <= max_h)
    mask = cv2.morphologyEx(inside.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    cv2.fillPoly(mask, [corridor_polygon(camera_k, plane, half_w, near_z, far_z).astype(np.int32)], 1)
    return mask.astype(bool)


def dim_outside(image, mask, keep=.3):
    """mask 밖을 keep 비율 밝기로 어둡게 한다. mask는 image와 같은 크기."""
    out = image.astype(np.float32)
    out[~mask] *= keep
    return out.astype(np.uint8)
