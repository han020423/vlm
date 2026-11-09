"""막힘 원인 v2 + 등록 사진(시험용, 2026-10-30): 등록 물체가 표시된 장면에 그 물체의 등록 사진을 두 번째 이미지로 함께 넣는다.

v2와 다른 점은 이것뿐이다: 등록 물체(registered:*)가 표시되면 갤러리 대표 사진 1장(물체 박스만 잘라 최대 384px)을 덧붙이고,
글에 "Image 1 = 로봇 시점, Image N = 등록 물체 X의 등록 사진" 한 단락을 넣는다. 등록 물체가 없는 장면은 v2와 같다.
등록 사진: 노트북 amr 갤러리(data/registry_gallery_laptop_20261030, amr_detection rag/gallery_dinov2_cam_clean 사본).
"""
import json
from pathlib import Path

from evaluation import block_prompt_v2 as V2

ROOT = Path(__file__).resolve().parents[1]
GALLERY = ROOT / 'data/registry_gallery_laptop_20261030/objects'
REF_FILE = {'our_amr': '008.jpg', 'black_chair': '004.jpg'}   # 물체가 잘 보이는 사진(사람이 고른 것이 아니라 Claude가 고름)
ANCHOR = '\nHow to use the findings:'


def reference(name, max_side=384):
    """등록 물체 대표 사진(BGR, 물체 박스만). 없으면 None."""
    import cv2
    if name not in REF_FILE:
        return None
    meta = json.loads((GALLERY / name / 'meta.json').read_text(encoding='utf-8'))
    box = next(im['box'] for im in meta['images'] if im['file'] == REF_FILE[name])
    img = cv2.imread(str(GALLERY / name / 'images' / REF_FILE[name]))
    x0, y0, x1, y1 = [int(v) for v in box]
    crop = img[y0:y1, x0:x1]
    s = min(1., max_side / max(crop.shape[:2]))
    return cv2.resize(crop, (round(crop.shape[1] * s), round(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)


def build(frame_dir, item_id):
    """기록 한 장 → (512px BGR 이미지, 프롬프트, 등록 사진 목록[(이름, BGR)])."""
    img, text = V2.build(frame_dir, item_id)
    scene = json.loads((Path(frame_dir) / f'{item_id}_scene.json').read_text())
    _, marks, _ = V2.findings(scene)
    names = []
    for _, det in marks:
        cid = det['class_id']
        if cid.startswith('registered:') and cid.split(':', 1)[1] not in names:
            names.append(cid.split(':', 1)[1])
    refs = [(n, reference(n)) for n in names]
    refs = [(n, r) for n, r in refs if r is not None]
    if refs:
        lines = ['', 'Reference photos: Image 1 is the robot\'s camera view.']
        for k, (n, _) in enumerate(refs, 2):
            lines.append(f'Image {k} is a photo of the registered object "{n}" taken earlier. Compare it with the marked object in Image 1.')
        assert text.count(ANCHOR) == 1
        text = text.replace(ANCHOR, '\n'.join(lines) + '\n' + ANCHOR)
    return img, text, refs
