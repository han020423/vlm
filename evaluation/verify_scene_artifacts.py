"""110장 갤러리의 원문·번역 연결과 보존된 속도형 설정을 검산한다."""
from html.parser import HTMLParser
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import unquote,urlsplit
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/scene_analysis_en_20261016'

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

class Gallery(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links=[];self.ids=set();self.cards={};self.card=None;self.pre=None
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.add(a['id'])
        for f in ('href','src'):
            if f in a:self.links.append(a[f])
        if tag=='article':
            self.card=f'{a["data-dataset"]}:{a["data-number"]}'
            assert self.card not in self.cards
            self.cards[self.card]={}
        if tag=='pre' and self.card and a.get('class') in ('raw','translation'):
            self.pre=a['class'];self.cards[self.card][self.pre]=''
    def handle_data(self,data):
        if self.pre:self.cards[self.card][self.pre]+=data
    def handle_endtag(self,tag):
        if tag=='pre':self.pre=None
        if tag=='article':self.card=None

def main():
    report=OUT/'report.html';parser=Gallery();parser.feed(report.read_text(encoding='utf-8'))
    assert len(parser.cards)==110
    for href in parser.links:
        parsed=urlsplit(href)
        if not parsed.path:
            assert parsed.fragment in parser.ids,href
        elif not parsed.scheme:
            assert (OUT/unquote(parsed.path)).is_file(),href
    doc=read(OUT/'results.json');translations=read(OUT/'translations_ko.json')
    lines=[json.loads(line) for line in (OUT/'responses.jsonl').read_text(encoding='utf-8').splitlines()]
    assert lines==doc['predictions']
    for row in lines:
        key=f'{row["dataset"]}:{row["image_number"]}'
        assert parser.cards[key]['raw']==row['response'],key
        assert parser.cards[key]['translation']==translations['items'][key]['text'],key
        assert translations['items'][key]['source_sha256']==hashlib.sha256(row['response'].encode()).hexdigest(),key
    frozen=ROOT/'data/scene_analysis_20261016/saved_best_path512_v2'
    cfg=read(frozen/'config.json')
    for name,digest in cfg['source_sha256'].items():
        assert sha(frozen/name)==digest,name
        assert sha(ROOT/name)==digest,name
    from src.fast_queries import query_settings,query_policy
    assert cfg['queries']==json.loads(json.dumps(query_settings('path512_v2')))
    assert cfg['policy']==query_policy('path512_v2')
    freeze=read(ROOT/'data/scene_analysis_en_20261016/freeze.json')
    for definition in freeze['datasets'].values():
        assert sha(ROOT/definition['annotations'])==definition['sha256']
    notes=ROOT/'results/scene_analysis_20261016/status.json'
    notes.write_text(json.dumps(dict(status='stopped_by_user_request',final_experiment='../scene_analysis_en_20261016/report.html',
        note='한국어 직접 출력 시험은 사용자 요청에 따라 중단. 전달 결과는 영어110장+Codex한국어번역.'),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    verification=dict(verified_cards=110,raw_exact=True,translation_source_bound=True,
        local_links_checked=len(parser.links),best_speed_config_unchanged=True,confirmed_annotations_unchanged=True,
        report_sha256=sha(report),translations_sha256=sha(OUT/'translations_ko.json'))
    (OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(verification,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
