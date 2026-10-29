"""amr 기록 scene.json의 바닥 평면을 카메라 광학 좌표로 바꾼다(평가·기록 재생용).

scene.json의 floor.plane은 장착 pitch/roll로 돌린 "수평 좌표" 기준이다(amr_vision.obstacles.floor_plane_optical 설명).
광학 좌표 법선 = Rᵀ·수평 법선, d는 같다. R = Rx(pitch)·Rz(roll). 평면이 없으면 수평 위쪽(0,−1,0)과 camera_height_m.
실시간 /amr/vision/floor_plane 메시지는 이미 광학 좌표라 이 변환이 필요 없다.
"""
import math

import numpy as np


def level_rotation(pitch_deg, roll_deg):
    """amr_vision.obstacles.level_rotation과 같은 식(광학 → 수평)."""
    p, r = math.radians(pitch_deg), math.radians(roll_deg)
    rx = np.array([[1, 0, 0], [0, math.cos(p), math.sin(p)], [0, -math.sin(p), math.cos(p)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return rx @ rz


def mount_angles(scene):
    cfg = scene.get('obstacle_config') or {}
    if 'camera_pitch_deg' in cfg:
        return float(cfg['camera_pitch_deg']), float(cfg.get('camera_roll_deg', 0.0))
    res = ((scene.get('mount') or {}).get('result') or {})
    return float(res.get('camera_pitch_deg', 0.0)), float(res.get('camera_roll_deg', 0.0))


def optical_plane(scene):
    """scene → {'normal': [3], 'd': float} (광학 좌표, normal·p + d = 바닥 위 높이)."""
    floor = scene['floor']
    if floor.get('plane') is not None:
        normal_level, d = np.asarray(floor['plane']['normal'], float), float(floor['plane']['d'])
    else:
        normal_level, d = np.array([0.0, -1.0, 0.0]), float(floor['camera_height_m'])
    pitch, roll = mount_angles(scene)
    return {'normal': (level_rotation(pitch, roll).T @ normal_level).tolist(), 'd': d}


def floor_message(scene):
    """scene → /amr/vision/floor_plane 형식 메시지(dict)."""
    plane = optical_plane(scene)
    return {'schema_version': 1, 'stamp_ns': scene.get('stamp_ns'), 'frame_id': scene.get('frame_id'),
            'normal': plane['normal'], 'd': plane['d'], 'source': scene['floor'].get('source'),
            'camera_k': scene['camera_k'], 'image_width': scene['image_width'], 'image_height': scene['image_height']}
