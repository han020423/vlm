"""통로 안 사람 판단: 깊이 위치 규칙과 VLM(v2, MIXXBO) 비교.

같은 141장(범위 B 정답: 옆 ±0.75m, 앞 0.3~4m)에서 두 방법을 채점한다.
깊이 규칙은 amr 기록(scene.json)의 사람 탐지 position_xyz(카메라 광학 좌표, 가장 가까운 점)를 쓰며,
통로 크기는 VLM 그림과 같은 값으로 고정한다(이 자료로 기준값을 고르지 않는다).
VLM 답은 이미 측정한 margins.json(MIXXBO)을 다시 읽기만 한다(Jetson 재실행 없음).
"""
import argparse
import collections
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETS = [  # (결과 폴더, 정답 파일)
    ('results/prompt_person_path_20261026', 'labels_any_person_rangeB.json'),
    ('results/prompt_person_path_val_20261026', 'labels_val_rangeB.json'),
]
HALF_W, NEAR_Z, FAR_Z = 0.75, 0.3, 4.0


def wsl_path(p, distro):
    # 기록은 WSL에 있으므로 Windows에서 읽을 때만 경로를 바꾼다.
    # 평가 때 /tmp에 복사해 쓴 기록은 지워졌을 수 있어 원본 기록 폴더(~/amr_vision_records)로 대신 찾는다.
    for cand in (p, '/home/rnd-001/amr_vision_records/' + '/'.join(Path(p).parts[-2:])):
        q = Path(cand) if Path(cand).exists() else Path(rf'\\wsl.localhost\{distro}' + cand.replace('/', '\\'))
        if q.exists():
            return q
    raise FileNotFoundError(p)


def persons(scene):
    for d in scene.get('detections', []):
        if d.get('class_id') == 'person':
            yield d


def in_corridor(pos):
    if not pos or any(v is None or not math.isfinite(v) for v in pos):
        return None  # 깊이 없음
    x, _, z = pos
    return abs(x) <= HALF_W and NEAR_Z <= z <= FAR_Z


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--distro', default='Ubuntu-24.04')
    ap.add_argument('--min-score', type=float, default=0.0, help='사람 탐지 신뢰도 하한(기본: amr 발행값 전부)')
    ap.add_argument('--out', type=Path, default=ROOT / 'results/depth_rule_person_path_20261028')
    args = ap.parse_args()

    rows = []
    for folder, label_file in SETS:
        d = ROOT / folder
        labels = json.loads((d / label_file).read_text(encoding='utf-8'))['labels']
        frames = {f['file']: f for f in json.loads((d / 'frames.json').read_text(encoding='utf-8'))}
        margins = json.loads((d / 'margins.json').read_text(encoding='utf-8'))
        vlm = {m['file']: m['answer'] for m in margins if m.get('variant') == 'MIXXBO'}
        for name, gt in labels.items():
            if gt not in ('yes', 'no'):
                continue
            f = frames[name]
            scene = json.loads(wsl_path(f['scene'], args.distro).read_text(encoding='utf-8'))
            ppl = [p for p in persons(scene) if p.get('score', 0) >= args.min_score]
            flags = [in_corridor(p.get('position_xyz')) for p in ppl]
            rows.append(dict(file=name, set=folder.split('/')[-1], session=f.get('session') or Path(f['scene']).parent.name,
                             gt=gt, vlm=vlm.get(name), rule='yes' if any(flags) else 'no',
                             persons=len(ppl), no_depth=sum(v is None for v in flags),
                             positions=[[None if v is None else round(v, 2) for v in p['position_xyz']]
                                        if p.get('position_xyz') else None for p in ppl]))

    def score(key):
        ok = sum(r[key] == r['gt'] for r in rows)
        conf = collections.Counter(f"{r['gt']}->{r[key]}" for r in rows)
        return dict(correct=ok, total=len(rows), confusion=dict(conf))

    for r in rows:
        r['or'] = 'yes' if 'yes' in (r['rule'], r['vlm']) else 'no'
        r['and'] = 'yes' if r['rule'] == r['vlm'] == 'yes' else 'no'
    summary = dict(params=dict(half_w=HALF_W, near_z=NEAR_Z, far_z=FAR_Z, min_score=args.min_score),
                   frames=len(rows), gt=dict(collections.Counter(r['gt'] for r in rows)),
                   vlm=score('vlm'), rule=score('rule'), rule_or_vlm=score('or'), rule_and_vlm=score('and'),
                   disagree=sum(r['rule'] != r['vlm'] for r in rows),
                   frames_with_no_depth_person=sum(r['no_depth'] > 0 for r in rows))
    per_set = {}
    for s in sorted({r['set'] for r in rows}):
        rs = [r for r in rows if r['set'] == s]
        per_set[s] = {k: f"{sum(r[k] == r['gt'] for r in rs)}/{len(rs)}" for k in ('vlm', 'rule', 'or', 'and')}
    summary['per_set'] = per_set
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'rows.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    (args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
