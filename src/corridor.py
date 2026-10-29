"""진행 통로를 이미지 바닥에 초록색으로 그린다(VLM 시각 표시, 실시간 프로그램·평가 공용).

바닥 평면(카메라 광학 좌표, normal·p + d = 0, normal은 위쪽)과 카메라 K로
바닥 위 직사각형(|x| ≤ half_w, near_z ≤ z ≤ far_z)을 이미지에 투영한다.
"""
import cv2
import numpy as np

# 2026-10-27 사용자 선택 범위 B: 옆 ±0.75m(폭 1.5m) × 앞 0.3~4m (reports/vlm_prompt_config_v1_2026-10-26.md 18-1)
HALF_W, NEAR_Z, FAR_Z = .75, .3, 4.0


def corridor_polygon(camera_k, plane, half_w=HALF_W, near_z=NEAR_Z, far_z=FAR_Z):
    """camera_k(3x3 행 우선 9개)·plane({'normal','d'})을 쓰는 이미지 픽셀 다각형(4점)."""
    fx, cx, fy, cy = camera_k[0], camera_k[2], camera_k[4], camera_k[5]
    n, d = plane['normal'], plane['d']
    pts = []
    for x, z in [(-half_w, near_z), (-half_w, far_z), (half_w, far_z), (half_w, near_z)]:
        y = -(d + n[0] * x + n[2] * z) / n[1]
        pts.append([fx * x / z + cx, fy * y / z + cy])
    return np.array(pts)


def draw_corridor(image, polygon, scale=1.0, alpha=.35):
    """polygon(K 기준 픽셀)×scale 영역을 초록 반투명으로 칠하고 테두리를 그린다."""
    poly = (polygon * scale).astype(np.int32)
    over = image.copy()
    cv2.fillPoly(over, [poly], (0, 200, 0))
    out = cv2.addWeighted(over, alpha, image, 1 - alpha, 0)
    cv2.polylines(out, [poly], True, (0, 200, 0), 2)
    return out


def valid_plane(info):
    """floor_plane 메시지(JSON dict)가 그리기에 쓸 수 있는지."""
    try:
        n, d, k = info['normal'], float(info['d']), info['camera_k']
        return (len(n) == 3 and len(k) == 9 and abs(float(n[1])) > .5 and np.isfinite([*n, d, *k]).all()
                and int(info['image_width']) > 0)
    except (KeyError, TypeError, ValueError):
        return False
