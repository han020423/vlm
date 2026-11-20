"""새 등록 사진(갤러리) 폴더를 만든다: 지금 사진 + 로봇 카메라 정답 후보 + 헷갈리는 물체(오답 등록).

형식은 amr 갤러리와 같다(objects/<이름>/meta.json + images/). 오답은 이름 앞에 'neg_'를 붙이고 category 'negative'로 둔다.
Jetson 물체 노드는 1위가 neg_* 이면 이름을 붙이지 않는다(src/objects/core.py NEGATIVE_PREFIX). 근거: results/registry_compare_20261117.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/registry_gallery_laptop_20261030/objects'
CAND = ROOT / 'results/registry_candidates_20261117/db_ready'
POS = {'1_our_amr': 'our_amr', '3_black_chair': 'black_chair', '4_kiosk': 'kiosk'}
NEG = {'5_헷갈리는물체_책상탁자': ('neg_desk', 'desks and tables that are not registered objects'),
       '6_헷갈리는물체_다른의자': ('neg_chair', 'other chairs that are not the registered black chair'),
       '7_헷갈리는물체_기타': ('neg_other', 'other things often mistaken for registered objects')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out', type=Path)
    ap.add_argument('--negatives', action='store_true', help='헷갈리는 물체를 neg_*로 오답 등록(11/17 사용자: 쓰지 않음, 정답만 추가)')
    a = ap.parse_args()
    objects = {}
    for meta in sorted(BASE.glob('*/meta.json')):
        m = json.loads(meta.read_text(encoding='utf-8'))
        objects[m['name']] = dict(meta=dict(m, images=[]), files=[(meta.parent / 'images' / im['file'], im['box'], 'phone') for im in m['images']])
    for folder, name in POS.items():
        for p in json.loads((CAND / folder / 'meta.json').read_text(encoding='utf-8'))['photos']:
            objects[name]['files'].append((CAND / folder / p['file'], p['box'], f"robot #{p['no']}"))
    for folder, (name, description) in (NEG.items() if a.negatives else ()):
        objects[name] = dict(meta=dict(schema_version=1, name=name, category='negative', description=description, images=[]), files=[])
        for p in json.loads((CAND / folder / 'meta.json').read_text(encoding='utf-8'))['photos']:
            objects[name]['files'].append((CAND / folder / p['file'], p['box'], f"robot #{p['no']}"))
    for name, o in objects.items():
        folder = a.out / 'objects' / name / 'images'
        folder.mkdir(parents=True, exist_ok=True)
        for n, (src, box, source) in enumerate(o['files'], 1):
            file = f'{n:03d}{src.suffix.lower()}'
            shutil.copyfile(src, folder / file)
            o['meta']['images'].append(dict(file=file, box=[float(v) for v in box], source_name=source,
                                            sha256=hashlib.sha256((folder / file).read_bytes()).hexdigest()))
        (folder.parent / 'meta.json').write_text(json.dumps(o['meta'], ensure_ascii=False, indent=2), encoding='utf-8')
        print(name, len(o['files']))


if __name__ == '__main__':
    main()
