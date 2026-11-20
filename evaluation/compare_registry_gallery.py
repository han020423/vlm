"""등록 사진 보충 효과 비교(Jetson, 실제 FastSAM + DINOv2 TRT). 갤러리를 만들 때와 같은 방식(best_photo_mask + SAM 모양 안 평균)으로 잰다.

갤러리
- base: 지금 등록 사진(data/registry_gallery_laptop_20261030, 핸드폰 3종 34장).
- plus_pos: base + 로봇 카메라 후보 정답(results/registry_candidates_20261117/db_ready 1·3·4번 폴더) 중 학습 쪽 날짜.
- plus_pos_neg: plus_pos + 헷갈리는 물체(5·6·7번 폴더) 학습 쪽을 'neg'로. 1위가 neg면 이름을 붙이지 않는다.
평가는 2겹: 같은 장면이 학습·평가에 함께 들어가지 않게 날짜로 나눈다(FOLDS). 평가 쪽 후보 정답과 헷갈리는 물체만 쓴다.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.objects import core

CAND = ROOT / 'results/registry_candidates_20261117/db_ready'
POS = {'1_our_amr': 'our_amr', '3_black_chair': 'black_chair', '4_kiosk': 'kiosk'}
NEG = ('5_헷갈리는물체_책상탁자', '6_헷갈리는물체_다른의자', '7_헷갈리는물체_기타')
# 겹 A의 학습 날짜(이름별). 겹 B는 반대(나머지 날짜가 학습, A 학습 날짜가 평가).
FOLD_A_TRAIN = {'our_amr': ('20261112', '20261113'), 'black_chair': ('20261116',), 'kiosk': ('20261112',), 'neg': ('20261112', '20261113')}


def base_photos():
    out = []
    for meta in sorted((ROOT / 'data/registry_gallery_laptop_20261030/objects').glob('*/meta.json')):
        m = json.loads(meta.read_text(encoding='utf-8'))
        for im in m['images']:
            out.append(dict(name=m['name'], box=im['box'], image=str(meta.parent / 'images' / im['file'])))
    return out


def candidates():
    items = []
    for folder, name in list(POS.items()) + [(n, 'neg') for n in NEG]:
        m = json.loads((CAND / folder / 'meta.json').read_text(encoding='utf-8'))
        for p in m['photos']:
            date = p['frame'].split('/')[1].split('_')[2][:8]
            items.append(dict(name=name, folder=folder, no=p['no'], box=p['box'], image=str(CAND / folder / p['file']), date=date))
    return items


def train_side(it, fold):
    a = it['date'] in FOLD_A_TRAIN[it['name']]
    return a if fold == 'A' else not a


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--threshold', type=float, default=0.61)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sam, dino = core.load_models(ROOT / 'models/jetson_sam_dino_20261102', 'trt')
    base, cands = base_photos(), candidates()
    # 후보 사진 특징은 한 번만 계산(갤러리에 넣을 때와 평가할 때 같은 특징).
    vec = {}
    for it in cands:
        bgr = cv2.imread(it['image'])
        mask = core.best_photo_mask(bgr, it['box'], sam)
        vec[(it['folder'], it['no'])] = core.embed(dino, [core.dino_input(bgr, core.padded(it['box'], bgr.shape[1], bgr.shape[0], 0.1), mask)])[0]
    rows, summary = [], {}
    for fold in ('A', 'B'):
        train = [it for it in cands if train_side(it, fold)]
        test = [it for it in cands if not train_side(it, fold)]
        configs = {'base': base,
                   'plus_pos': base + [dict(name=it['name'], box=it['box'], image=it['image']) for it in train if it['name'] != 'neg'],
                   'plus_pos_neg': base + [dict(name=it['name'], box=it['box'], image=it['image']) for it in train]}
        for cname, photos in configs.items():
            gallery = core.Gallery(photos, sam, dino, 0.1)
            for it in test:
                s = gallery.search(vec[(it['folder'], it['no'])][None])[0]
                scores = {n: float(v) for n, v in zip(gallery.names, s)}
                top = max(scores, key=scores.get)
                real = {n: v for n, v in scores.items() if n != 'neg'}
                best_real = max(real, key=real.get)
                said = None if top == 'neg' or scores[top] < a.threshold else top
                rows.append(dict(fold=fold, config=cname, truth=it['name'], folder=it['folder'], no=it['no'], said=said,
                                 best_real=best_real, best_real_score=round(real[best_real], 4), scores={k: round(v, 4) for k, v in scores.items()}))
            print(fold, cname, 'gallery photos', len(photos), 'test', len(test), flush=True)
    for cname in ('base', 'plus_pos', 'plus_pos_neg'):
        r = [x for x in rows if x['config'] == cname]
        pos = [x for x in r if x['truth'] != 'neg']
        neg = [x for x in r if x['truth'] == 'neg']
        s = dict(pos=len(pos), pos_correct=sum(x['said'] == x['truth'] for x in pos), pos_wrong_name=sum(x['said'] not in (None, x['truth']) for x in pos),
                 pos_missed=sum(x['said'] is None for x in pos), neg=len(neg), neg_named=sum(x['said'] is not None for x in neg))
        s['per_name'] = {n: f"{sum(x['said'] == n for x in pos if x['truth'] == n)}/{sum(x['truth'] == n for x in pos)}" for n in POS.values()}
        tp = [x['scores'][x['truth']] for x in pos]
        fp = [x['best_real_score'] for x in neg]
        s['auc_pos_vs_neg'] = round(float(np.mean([[p > q for q in fp] for p in tp])), 3) if tp and fp else None
        s['median_pos_score'], s['median_neg_score'] = round(float(np.median(tp)), 3), round(float(np.median(fp)), 3)
        summary[cname] = s
        print(cname, s, flush=True)
    (a.out / 'rows.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    (a.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
