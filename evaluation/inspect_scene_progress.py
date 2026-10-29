"""로컬 SSH 로그에서 완성된 영어 원문만 추출해 번역·검토 준비에 사용한다."""
import argparse
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--dataset',default='old50')
parser.add_argument('--start',type=int,default=1)
parser.add_argument('--end',type=int,default=10)
args=parser.parse_args()
rows=[]
for line in (ROOT/'.cache/scene_en_run_20261016.log').read_text(encoding='utf-8').splitlines():
    if line.startswith('SCENE '):
        try:
            rows.append(json.loads(line[line.index('{'):]))
        except json.JSONDecodeError:
            continue
print('Completed rows:',len(rows))
for row in rows:
    if row['dataset']==args.dataset and args.start<=row['image_number']<=args.end:
        print('\n'+row['dataset']+':'+str(row['image_number'])+' '+row.get('finish_reason','ERROR'))
        print(row.get('response',row.get('error')))
