"""amr 기록 세션의 장애물 crop을 모아 정답 확인용 HTML을 만든다.

crop 규칙은 amr 실시간 검색과 같다: class obstacle, 가까운 순 최대 4개, 짧은 변 24px 미만 제외, 10% 여백.
HTML에서 crop마다 물체 이름 / unregistered / ignore(박스 불량)를 고르고 labels.json을 내려받는다.
세션 용도(gallery / calibration / test)도 같은 화면에서 정한다. 사용자가 확정한 값만 평가에 쓴다.

실행(WSL): python3 make_review.py --sessions ~/amr_vision_records/<세션>... --names our_amr chair_a --out <폴더>
"""
import argparse
import html
import json
from pathlib import Path

import cv2

import amr_bridge


def crop_entries(session, embedding, padding=0.1, max_crops=4, min_box=24):
    for scene in sorted(Path(session).glob('*_scene.json')):
        data = json.loads(scene.read_text())
        rgb_path = scene.with_name(scene.name.replace('_scene.json', '_rgb.png'))
        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if rgb is None:
            continue
        # 깊이 장애물 박스 = 등록 검색 대상. 등록 비교가 켜진 기록은 이름이 붙은 박스도 포함한다.
        boxes = [d for d in data['detections'] if (d['class_id'] == 'obstacle' or d['class_id'].startswith('registered:'))
                 and min(d['box_xyxy'][2] - d['box_xyxy'][0], d['box_xyxy'][3] - d['box_xyxy'][1]) >= min_box]
        boxes.sort(key=lambda d: d['position_xyz'][2] if d['position_xyz'] and d['position_xyz'][2] == d['position_xyz'][2] else 1e9)
        for d in boxes[:max_crops]:
            yield dict(crop_id=f"{Path(session).name}/{data['stamp_ns']}/{d['id']}", session=Path(session).name,
                       stamp_ns=data['stamp_ns'], det_id=d['id'], box_xyxy=d['box_xyxy'],
                       distance_m=d['position_xyz'][2] if d['position_xyz'] else None,
                       rgb=str(rgb_path)), embedding.crop_box(rgb, d['box_xyxy'], padding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sessions', nargs='+', required=True)
    parser.add_argument('--names', nargs='+', required=True, help='등록 물체 이름(amr 규칙: 소문자·숫자·_·-)')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tracked-only', action='store_true', help='추적 ID(o…/t…)가 있는 박스만 (추적 이전 기록 제외)')
    parser.add_argument('--samples', type=int, default=8, help='묶음마다 보여 줄 crop 수')
    args = parser.parse_args()
    embedding, _, _ = amr_bridge.load()
    (args.out / 'crops').mkdir(parents=True, exist_ok=True)
    entries = []
    for session in args.sessions:
        for entry, crop in crop_entries(Path(session).expanduser(), embedding):
            tracked = entry['det_id'][:1] in ('o', 't')
            if args.tracked_only and not tracked:
                continue
            # amr 추적 ID가 같은 박스는 한 묶음으로 정답을 고른다(묶음 안에 섞이면 ignore).
            entry['group'] = f"{entry['session']}/{entry['det_id']}" if tracked else entry['crop_id']
            file = f"crops/{entry['crop_id'].replace('/', '_')}.jpg"
            cv2.imwrite(str(args.out / file), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            entries.append(dict(entry, file=file))
    (args.out / 'crops.json').write_text(json.dumps(entries, indent=1) + '\n')
    sessions = sorted({e['session'] for e in entries})
    groups = {}
    for e in entries:
        groups.setdefault(e['group'], []).append(e)
    options = ''.join(f'<option>{html.escape(n)}</option>' for n in args.names + ['unregistered', 'ignore'])
    split = ''.join(f'<label>{html.escape(s)} <select data-session="{html.escape(s)}"><option>calibration</option>'
                    f'<option>test</option><option>gallery</option></select></label><br>' for s in sessions)
    cards = []
    for key, items in groups.items():
        step = max(1, len(items) // args.samples)
        shown = items[::step][:args.samples]
        distances = [i['distance_m'] for i in items if i['distance_m'] is not None]
        where = f'{min(distances):.1f}~{max(distances):.1f}m' if distances else ''
        thumbs = ''.join(f'<img src="{html.escape(i["file"])}">' for i in shown)
        cards.append(f'<div class="c"><div class="t">{thumbs}</div><div>{html.escape(key.split("/")[-1])} · {len(items)}장 · {where}</div>'
                     f'<select data-group="{html.escape(key)}"><option value="">?</option>{options}</select></div>')
    members = {k: [i['crop_id'] for i in v] for k, v in groups.items()}
    page = f'''<!doctype html><meta charset="utf-8"><title>Crop Labels</title>
<style>body{{font:14px sans-serif;margin:16px}}.c{{border:1px solid #ccc;margin:8px 0;padding:6px}}
.t img{{width:110px;height:110px;object-fit:contain;background:#eee;margin:2px}}select{{width:200px}}</style>
<h3>세션 용도</h3>{split}<h3>정답 ({len(groups)}묶음, crop {len(entries)}개)</h3>
<p>같은 amr 추적 ID의 crop을 한 묶음으로 보여 줍니다. 묶음마다 물체 이름 / unregistered(등록 안 된 물체) /
ignore(물체 하나가 아니거나 다른 물체가 섞임)를 고르세요.</p>
<button onclick="save()">labels.json 저장</button>{"".join(cards)}
<script>
const members={json.dumps(members)};
function save(){{const l={{}},s={{}};
document.querySelectorAll('select[data-group]').forEach(e=>{{if(e.value)for(const id of members[e.dataset.group])l[id]=e.value}});
document.querySelectorAll('select[data-session]').forEach(e=>s[e.dataset.session]=e.value);
const b=new Blob([JSON.stringify({{schema_version:1,names:{json.dumps(args.names)},sessions:s,labels:l}},null,1)],{{type:'application/json'}});
const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='labels.json';a.click()}}
</script>'''
    (args.out / 'review.html').write_text(page, encoding='utf-8')
    print(f'{len(entries)} crops, {len(sessions)} sessions -> {args.out / "review.html"}')


if __name__ == '__main__':
    main()
