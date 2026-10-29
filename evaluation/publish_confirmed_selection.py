"""확정 데이터의 정확도·평균 지연을 확인한 뒤 실행 기본값과 안내를 반영한다."""
from datetime import datetime,timezone
import hashlib,json,shutil,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    freeze=read(ROOT/'data/state_confirmed_20261016/selection_freeze.json')
    assert freeze['confirmed_only'] and set(freeze['datasets'])=={'old50','dev60'}
    assert read(ROOT/'results/state_resolution_20261016/confirmed/suite.json')['completed']
    for dataset,definition in freeze['datasets'].items():
        assert sha(ROOT/definition['annotations'])==definition['sha256']
        doc=read(ROOT/'results/state_resolution_20261016/confirmed'/dataset/'selected/predictions.json')
        assert doc['score']['each_field_70_pass'] and doc['score']['failed']==0
        assert statistics.mean(r['pipeline_ms'] for r in doc['predictions'])<=700
    manifest=read(ROOT/'.cache/confirmed_release_20261016/manifest.json');records=[]
    for name,digest in manifest['files'].items():
        source=ROOT/'.cache/confirmed_release_20261016'/Path(name).name;target=ROOT/name
        assert sha(source)==digest
        before=sha(target) if target.exists() else None
        if name=='scripts/run_video_fast.sh':assert before==manifest['launcher_expected_before_sha256']
        backup=None
        if before:
            backup=ROOT/'.cache/confirmed_release_20261016/backups'/f'{Path(name).name}.{before}'
            backup.parent.mkdir(parents=True,exist_ok=True)
            if backup.exists():assert sha(backup)==before
            else:shutil.copy2(target,backup)
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        records.append(dict(file=name,previous_sha256=before,current_sha256=sha(target),backup=str(backup) if backup else None))
    for name,digest in freeze['source_sha256'].items():assert sha(ROOT/name)==digest,name
    record=dict(created_at=datetime.now(timezone.utc).isoformat(),default_mode='state_detail_v1',
        query_image_edges=dict(people=512,equipment=640,path=512),confirmed_only=True,files=records)
    (ROOT/'results/state_confirmed_20261016/publication.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('CONFIRMED PROFILE PUBLISHED',flush=True)


if __name__=='__main__':main()
