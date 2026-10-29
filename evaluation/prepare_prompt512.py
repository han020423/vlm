"""프롬프트 비교 범위를 고정하고 원격 설치 파일을 준비한다."""
import hashlib,json,shutil
from pathlib import Path
import sys
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.run_prompt512 import PROFILES
from src.fast_queries import query_settings,query_policy,query_image_edges
from src.prompt512 import EQUIPMENT_ADDITION

files=['src/fast_queries.py','src/prompt512.py','src/fast_state.py','src/refined_state.py',
       'src/path_queries.py','evaluation/run_prompt512.py']
base=query_settings('path_binary_v1')
for name,mode in PROFILES.items():
    q=query_settings(mode)
    assert q[0]==base[0] and [v[2] for v in q]==[v[2] for v in base]
    assert not query_policy(mode)['word_biases']
    assert set(query_image_edges(mode,512).values())=={512}
    if name in ('equipment','both'):
        assert q[1][1].replace(EQUIPMENT_ADDITION+'\n','')==base[1][1]
    else: assert q[1]==base[1]
    if name in ('baseline','equipment'):assert q[2]==base[2]
freeze=dict(created_at=datetime.now(timezone.utc).isoformat(),confirmed_only=True,independent_holdout=False,
            image_edge=512,output_biases={},repeats=2,
            datasets=json.loads((ROOT/'data/state_confirmed_20261016/plan.json').read_text(encoding='utf-8'))['active_datasets'],
            profiles=PROFILES,queries={p:query_settings(m) for p,m in PROFILES.items()},
            source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files})
target=ROOT/'data/prompt512_20261016/freeze.json';target.parent.mkdir(parents=True,exist_ok=True)
target.write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
stage=ROOT/'.cache/prompt512_deploy_20261016'
for file in files+['data/prompt512_20261016/freeze.json']:
    dst=stage/file;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/file,dst)
print('4개 조건: 사람 질문·허용값·512px·무보정 및 장비 최소 변경 검증 완료')
