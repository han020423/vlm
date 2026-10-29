"""검토할 실제 입력 사진을 축소 배치하며 정답 파일은 수정하지 않는다."""
import json
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
freeze=json.loads((ROOT/'data/scene_analysis_en_20261016/freeze.json').read_text(encoding='utf-8'))
canvas=Image.new('RGB',(1280,1040),'#18202b')
draw=ImageDraw.Draw(canvas)
pos=0
for dataset,nums in [('old50',[1,2,9,16,24,29,31,45]),('dev60',[1,12,24,29,38,43,48,56])]:
    path=ROOT/freeze['datasets'][dataset]['annotations']
    refs={r['number']:r for r in json.loads(path.read_text(encoding='utf-8'))['images']}
    for n in nums:
        ref=refs[n]
        with Image.open(path.parent/ref['file']) as src:
            img=ImageOps.contain(src.convert('RGB'),(312,226))
        x=(pos%4)*320;y=(pos//4)*260
        canvas.paste(img,(x+(320-img.width)//2,y+24))
        draw.text((x+8,y+4),dataset+' #'+str(n),fill='white')
        pos+=1
canvas.save(ROOT/'.cache/scene_contact_sheet.jpg')
