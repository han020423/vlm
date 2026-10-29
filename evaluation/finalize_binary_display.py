"""성능 시험 후 MOCK 표시 호환성만 수정하고 실제 기본 실행을 재확인한다."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import shutil,subprocess,sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/path_binary_20261015'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    suite=json.loads((OUT/'suite.json').read_text(encoding='utf-8'))
    assert suite['completed']
    target=ROOT/'scripts/run_video_vlm.py'
    original=ROOT/'.cache/binary_deploy_20261015/run_video_vlm.py'
    replacement=ROOT/'.cache/binary_deploy_20261015/run_video_vlm_display.py'
    expected=suite['final_source_sha256']['scripts/run_video_vlm.py']
    assert sha(original)==expected and sha(target)==expected
    old="{\"clear\": \"정상\", \"blocked_suspected\": \"차단\"}[states['path']]"
    new="{\"clear\": \"정상\", \"blocked_suspected\": \"차단\"}.get(states['path'], STATE_KO[states['path']])"
    original_text=original.read_text(encoding='utf-8')
    assert original_text.count(old)==1
    assert replacement.read_text(encoding='utf-8')==original_text.replace(old,new)
    backup=ROOT/'.cache/binary_deploy_20261015/backups'/f'run_video_vlm.py.before_mock_display.{expected}'
    shutil.copy2(target,backup);shutil.copy2(replacement,target)
    output=OUT/'post_validation'
    output.mkdir(exist_ok=False)
    with (output/'mock.log').open('w',encoding='utf-8') as log:
        subprocess.run([sys.executable,'scripts/run_video_vlm.py','--video','data/videos/S_I_050_Video.mp4',
            '--backend','mock','--state-mode','separate','--path-mode','path_binary_v1','--transport','shared_memory',
            '--preprocess','opencv_area','--headless','--duration','2','--mock-delay','.2',
            '--output-dir',str(output/'mock')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    mock=json.loads((output/'mock/session.json').read_text(encoding='utf-8'))
    assert mock['failures']==0 and mock['worker_exit_code']==0 and mock['backend']=='mock'
    with (output/'default_smoke.log').open('w',encoding='utf-8') as log:
        subprocess.run(['bash','scripts/run_video_fast.sh','--video','data/videos/S_I_050_Video.mp4','--headless',
            '--start-seconds','540','--duration','5','--output-dir',str(output/'default_smoke')],
            cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    from evaluation.verify_video_live import verify
    verified=verify(output/'default_smoke')
    session=json.loads((output/'default_smoke/session.json').read_text(encoding='utf-8'))
    assert session['path_mode']=='path_binary_v1' and session['model_calls_per_result']==3
    record=dict(created_at=datetime.now(timezone.utc).isoformat(),file='scripts/run_video_vlm.py',
        source_before_sha256=expected,source_after_sha256=sha(target),exact_text_replacement=dict(old=old,new=new),
        scope='MOCK unknown 상태의 터미널 표시 호환성만 수정. 실제 이진 응답·프롬프트·전처리·측정 pipeline에는 변경 없음.',
        mock_is_not_performance_evidence=True,mock_passed=True,actual_default_verified=verified)
    (OUT/'post_validation_fix.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record,ensure_ascii=False,indent=2),flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
