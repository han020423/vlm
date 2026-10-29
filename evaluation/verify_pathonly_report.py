"""최종 경로 보고서의 이미지 수·링크와실측 채택 조건을 검사한다."""
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/pathonly_20261016'
class Check(HTMLParser):
    def __init__(self,p):super().__init__();self.path=p;self.cards=0;self.images=0
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='article':self.cards+=1;assert 'data-tags' in a
        if tag=='img':self.images+=1
        for name in ('href','src'):
            value=a.get(name)
            if value and not urlsplit(value).scheme and not value.startswith('#'):
                assert (self.path.parent/unquote(urlsplit(value).path)).exists(),value
for rel,count in [('report.html',0),('old50/report.html',50),('dev60/report.html',60)]:
    p=OUT/rel;v=Check(p);v.feed(p.read_text(encoding='utf-8'));assert v.cards==count and v.images==count;print(rel,count,'장 검증 완료')
s=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
assert s['confirmed_only'] and set(s['datasets'])=={'old50','dev60'}
for d,g in s['datasets'].items():
    for v in g.values():assert not any(v['repeat_disagreement'].values())
    assert g['selected']['changes']['people']=={'fixed':[],'regressed':[]}
    assert g['selected']['changes']['equipment']=={'fixed':[],'regressed':[]}
print('사람·장비 판정 유지, 반복 판정 일치, 채택 여부:',s['adopt'])
