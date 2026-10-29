"""등록용 사진(핸드폰 등)에 물체 박스와 이름을 직접 지정하는 HTML을 만든다.

사진은 화면용으로 줄인 사본을 쓰고, 저장하는 박스는 원본 픽셀 좌표다. 이름 칸에는 --suggest로 받은
제안값을 미리 넣을 수 있지만 사용자가 확인·수정한 값만 쓴다(저장 파일 photo_boxes.json).

실행(WSL): python3 make_photo_boxes.py --photos <폴더> --names our_amr black_chair kiosk --out <폴더>
          [--suggest 0-8,29=kiosk 12-18=black_chair 19-28=our_amr]
"""
import argparse
import base64
import html
import json
from pathlib import Path

import cv2


def parse_suggest(items):
    table = {}
    for item in items:
        ranges, name = item.split('=')
        for part in ranges.split(','):
            a, _, b = part.partition('-')
            for i in range(int(a), int(b or a) + 1):
                table[i] = name
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--photos', type=Path, required=True)
    parser.add_argument('--names', nargs='+', required=True)
    parser.add_argument('--suggest', nargs='*', default=[])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--view', type=int, default=900, help='화면용 사본의 긴 변(px)')
    args = parser.parse_args()
    suggest = parse_suggest(args.suggest)
    (args.out / 'view').mkdir(parents=True, exist_ok=True)
    photos = []
    for i, path in enumerate(sorted(p for p in args.photos.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        scale = args.view / max(h, w)
        view = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        file = f'view/{i:03d}.jpg'
        ok, data = cv2.imencode('.jpg', view, [cv2.IMWRITE_JPEG_QUALITY, 85])
        (args.out / file).write_bytes(data.tobytes())
        photos.append(dict(index=i, source=str(path.resolve()), name=path.name, width=w, height=h,
                           scale=scale, view=file, suggest=suggest.get(i, '')))
        # 파일 위치와 관계없이 열리도록 화면용 사본을 HTML에 넣는다.
        photos[-1]['data'] = 'data:image/jpeg;base64,' + base64.b64encode(data.tobytes()).decode()
    (args.out / 'photos.json').write_text(json.dumps([{k: v for k, v in p.items() if k != 'data'} for p in photos],
                                                     ensure_ascii=False, indent=1) + '\n')
    options = ''.join(f'<option>{html.escape(n)}</option>' for n in args.names + ['skip'])
    page = '''<!doctype html><meta charset="utf-8"><title>Photo Boxes</title>
<style>body{font:14px sans-serif;margin:16px}.p{display:inline-block;margin:6px;vertical-align:top}
canvas{border:1px solid #999;cursor:crosshair;max-width:420px}select{width:200px}</style>
<p>사진마다 이름을 고르고, 물체를 마우스로 끌어 박스를 그립니다(다시 그리면 바뀜). 쓰지 않을 사진은 skip.
<button onclick="save()">photo_boxes.json 저장</button></p><div id="g"></div>
<script>
const photos=PHOTOS, opts=`OPTIONS`, boxes={};
for(const p of photos){
  const d=document.createElement('div');d.className='p';
  d.innerHTML=`<div>#${p.index} ${p.name}</div><select id="n${p.index}"><option value="">?</option>${opts}</select><br><canvas id="c${p.index}"></canvas>`;
  document.getElementById('g').appendChild(d);
  if(p.suggest)document.getElementById('n'+p.index).value=p.suggest;
  const c=document.getElementById('c'+p.index),x=c.getContext('2d'),img=new Image();
  img.onload=()=>{c.width=img.width;c.height=img.height;draw()};img.src=p.data;
  let s=null;
  const pos=e=>{const r=c.getBoundingClientRect();return[(e.clientX-r.left)*c.width/r.width,(e.clientY-r.top)*c.height/r.height]};
  function draw(t){x.drawImage(img,0,0);const b=t||boxes[p.index];if(b){x.strokeStyle='#f00';x.lineWidth=3;x.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1])}}
  c.onmousedown=e=>{s=pos(e)};
  c.onmousemove=e=>{if(s){const q=pos(e);draw([Math.min(s[0],q[0]),Math.min(s[1],q[1]),Math.max(s[0],q[0]),Math.max(s[1],q[1])])}};
  c.onmouseup=e=>{const q=pos(e);boxes[p.index]=[Math.min(s[0],q[0]),Math.min(s[1],q[1]),Math.max(s[0],q[0]),Math.max(s[1],q[1])];s=null;draw()};
}
function save(){const out=[];for(const p of photos){const n=document.getElementById('n'+p.index).value;if(!n||n==='skip')continue;
  const b=boxes[p.index];out.push({index:p.index,source:p.source,name:n,box:b?b.map(v=>Math.round(v/p.scale)):null})}
  const blob=new Blob([JSON.stringify({schema_version:1,photos:out},null,1)],{type:'application/json'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='photo_boxes.json';a.click()}
</script>'''.replace('PHOTOS', json.dumps(photos)).replace('OPTIONS', options)
    (args.out / 'photo_boxes.html').write_text(page, encoding='utf-8')
    print(f'{len(photos)} photos -> {args.out / "photo_boxes.html"}')


if __name__ == '__main__':
    main()
