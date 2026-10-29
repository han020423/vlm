"""110장 코드 원문·한국어 매핑·이미지 연결과 이전 속도형 보존을 검산한다."""
import hashlib,json,sys
from pathlib import Path
from urllib.parse import urlsplit,unquote
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.verify_scene_artifacts import Gallery
from evaluation.report_scene_facts import display
OUT=ROOT/'results/scene_facts_20261016'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    doc=read(OUT/'results.json');lines=[json.loads(s) for s in (OUT/'responses.jsonl').read_text(encoding='utf-8').splitlines()]
    assert lines==doc['predictions'] and len(lines)==110
    parser=Gallery();parser.feed((OUT/'report.html').read_text(encoding='utf-8'));assert len(parser.cards)==110
    for r in lines:
        key=f'{r["dataset"]}:{r["image_number"]}'
        assert parser.cards[key]['raw']==display(r)
        assert parser.cards[key]['translation']==display(r,True)
    for href in parser.links:
        p=urlsplit(href)
        if not p.path:assert p.fragment in parser.ids
        elif not p.scheme:assert (OUT/unquote(p.path)).is_file(),href
    freeze=read(ROOT/'data/scene_facts_20261016/freeze.json')
    for f,h in freeze['source_sha256'].items():assert sha(ROOT/f)==h,f
    saved=ROOT/'data/scene_analysis_20261016/saved_best_path512_v2'
    for f,h in read(saved/'config.json')['source_sha256'].items():
        assert sha(saved/f)==h and sha(ROOT/f)==h,f
    summary=read(OUT/'summary.json')
    assert all(not g['state_differences'] for g in summary['datasets'].values())
    result=dict(verified_cards=110,links_checked=len(parser.links),raw_codes_verified=True,
        korean_mapping_verified=True,best_speed_config_unchanged=True,
        base_state_results_identical=True,report_sha256=sha(OUT/'report.html'))
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
