"""잘라낸 물체(crop_objects_prepare 결과)마다 깊이로 잰 사실을 글로 만든다(VLM 물체 질문 C안 시험용, WSL python3).

물체 박스(640 좌표) 안 깊이 점 중 가장 가까운 거리 ~ +0.6m 범위를 물체로 보고, 바닥 평면(광학 좌표, normal·p + d = 바닥 위 높이)으로
바닥 위 높이 범위(5~95%), 좌우 폭(5~95%)을 잰다. 점이 50개 미만이면 사실을 만들지 않는다.
출력: {crop: {"text": 영어 한 줄 또는 null, "height": [h0, h1], "width": w, "touch": bool, "edge": bool, "points": n}}
실행: python3 evaluation/crop_objects_facts.py --session <기록> --core <core.json> --manifest <crop manifest> --out <facts.json>
"""
import argparse
import glob
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.floor_from_scene import optical_plane


def facts(scene, depth_m, box, dist, extent=.6):
    k = scene['camera_k']; fx, cx, fy, cy = k[0], k[2], k[4], k[5]
    plane = optical_plane(scene); n, d = np.asarray(plane['normal']), plane['d']
    h, w = depth_m.shape
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    z = depth_m[y0:y1, x0:x1]
    ys, xs = np.nonzero((z > 0) & (z >= dist - .05) & (z <= dist + extent))
    if len(ys) < 50:
        return dict(text=None, points=int(len(ys)))
    zz = z[ys, xs]; u = xs + x0; v = ys + y0
    p = np.stack([(u - cx) * zz / fx, (v - cy) * zz / fy, zz], 1)
    hgt = p @ n + d
    h0, h1 = np.percentile(hgt, [5, 95]); wx = np.percentile(p[:, 0], 95) - np.percentile(p[:, 0], 5)
    touch = bool(h0 < .08); edge = bool(x0 <= 2 or x1 >= w - 2 or y1 >= h - 2 or y0 <= 2)
    text = (f'Depth sensor: about {dist:.1f} m ahead, from {max(0., h0):.2f} to {h1:.2f} m above the floor, about {wx:.1f} m wide'
            + (', touching the floor' if touch else ', not touching the floor') + (', cut off at the image edge' if edge else '') + '.')
    return dict(text=text, height=[round(float(h0), 3), round(float(h1), 3)], width=round(float(wx), 3), touch=touch, edge=edge, points=int(len(ys)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, required=True)
    ap.add_argument('--core', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    scenes = sorted(glob.glob(str(a.session / '*_scene.json')))
    core = {f['frame']: {o['id']: o for o in f['objects']} for f in json.loads(a.core.read_text())['frames']}
    out = {}
    for it in json.loads(a.manifest.read_text())['items']:
        s = json.loads(Path(scenes[it['frame']]).read_text())
        dep = cv2.imread(str(a.session / s['depth_file']), cv2.IMREAD_UNCHANGED).astype(np.float32) * s.get('depth_16u_scale_m', .001)
        o = core[it['frame']][it['id']]
        out[it['crop']] = facts(s, dep, o['box640'], it['distance_m'])
    a.out.write_text(json.dumps(out, indent=0))
    print(len(out), sum(1 for v in out.values() if v['text']))


if __name__ == '__main__':
    main()
