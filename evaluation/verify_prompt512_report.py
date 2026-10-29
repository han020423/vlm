"""보고서의110개 이미지·링크·비교 행·필터 데이터가 실제 자료와 일치하는지 검사한다."""
from html.parser import HTMLParser
from pathlib import Path
import json
from urllib.parse import unquote,urlsplit
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/prompt512_20261016'

class Inspector(HTMLParser):
    def __init__(self,path):
        super().__init__();self.path=path;self.cards=0;self.images=0;self.ids=set()
    def handle_starttag(self,tag,attributes):
        a=dict(attributes)
        if tag=='article':
            self.cards+=1
            assert a['id'] not in self.ids
            self.ids.add(a['id'])
            assert set(json.loads(a['data-tags']))=={'equipment','path','both'}
        if tag=='img':self.images+=1
        for attr in ('href','src'):
            url=a.get(attr)
            if url and not urlsplit(url).scheme and not url.startswith('#'):
                target=self.path.parent/unquote(urlsplit(url).path)
                assert target.exists(),target

summary=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
assert summary['confirmed_only'] and set(summary['datasets'])=={'old50','dev60'}
for relative,count in [('report.html',0),('old50/report.html',50),('dev60/report.html',60)]:
    path=OUT/relative;inspector=Inspector(path);inspector.feed(path.read_text(encoding='utf-8'))
    assert inspector.cards==count and inspector.images==count
    print(relative,count,'장·링크 검증 완료')
for dataset,group in summary['datasets'].items():
    for profile,v in group.items():
        assert not any(v['repeat_disagreement'].values()),(dataset,profile,'반복 판정 차이 확인 필요')
print('확정110장만 포함. 네 설정의2회 판정 일치 확인.')
