"""이진 경로 모드를 설치하고 원본 기준선·새 모드를 같은 조건에서 검증한다."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import shutil,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/path_binary_20261015'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,doc):path.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    freeze=json.loads((ROOT/'data/video_binary_holdout_20261015/freeze.json').read_text(encoding='utf-8'))
    deployment=[]
    for name in ('src/fast_queries.py','scripts/run_video_fast.sh','scripts/run_video_vlm.py',
                 'scripts/launch_video_desktop.py','evaluation/test_fast_state.py'):
        source=ROOT/'.cache/binary_deploy_20261015'/Path(name).name;target=ROOT/name
        before=sha(target)
        backup=ROOT/'.cache/binary_deploy_20261015/backups'/f'{Path(name).name}.{before}'
        backup.parent.mkdir(parents=True,exist_ok=True)
        if backup.exists():assert sha(backup)==before
        else:shutil.copy2(target,backup)
        if name in freeze['frozen_source_sha256']:assert sha(source)==freeze['frozen_source_sha256'][name]
        shutil.copy2(source,target)
        deployment.append(dict(file=name,previous_sha256=before,current_sha256=sha(target),backup=str(backup)))
    for name,digest in freeze['frozen_source_sha256'].items():assert sha(ROOT/name)==digest
    write(OUT/'deployment.json',deployment)
    with (OUT/'tests.log').open('w',encoding='utf-8') as log:
        subprocess.run([sys.executable,'-m','unittest','evaluation.test_fast_state','evaluation.test_path_improvement',
                        'evaluation.test_video_live'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    record=dict(started_at=datetime.now(timezone.utc).isoformat(),freeze=freeze,runs=[],live_runs=[],completed=False,
                tests_passed=True,all_new_inference=True)
    write(OUT/'suite.json',record)
    for repetition in range(1,4):
        modes=['simple','path_binary_v1'] if repetition%2 else ['path_binary_v1','simple']
        for dataset in ('old50','new60'):
            for mode in modes:
                output=OUT/dataset/mode/f'pass{repetition}'
                print(f'START {dataset} {mode} pass{repetition}',flush=True)
                subprocess.run([sys.executable,'evaluation/run_binary_state.py','--dataset',dataset,
                    '--path-mode',mode,'--output-dir',str(output)],cwd=ROOT,check=True)
                record['runs'].append(str(output.relative_to(ROOT)));write(OUT/'suite.json',record)
    from evaluation.verify_video_live import verify
    for index,start in enumerate((540,960)):
        modes=['simple','path_binary_v1'] if index%2==0 else ['path_binary_v1','simple']
        for mode in modes:
            output=OUT/'live'/f'{mode}_t{start}'
            print(f'START GUI {mode} {start}',flush=True)
            subprocess.run([sys.executable,'scripts/launch_video_desktop.py','--fast-state','--path-mode',mode,
                '--video','data/videos/S_I_050_Video.mp4','--start-seconds',str(start),'--duration','30',
                '--output-dir',str(output)],cwd=ROOT,check=True)
            deadline=time.monotonic()+150
            while time.monotonic()<deadline:
                try:
                    session=json.loads((output/'session.json').read_text(encoding='utf-8'))
                    if 'playback_wall_seconds' in session:
                        assert session['worker_exit_code']==0 and session['failures']==0
                        record['live_runs'].append(verify(output));write(OUT/'suite.json',record);break
                except (FileNotFoundError,json.JSONDecodeError):pass
                time.sleep(1)
            else:raise TimeoutError('영상 검증 종료를 확인하지 못했습니다: '+str(output))
    final={name:sha(ROOT/name) for name in freeze['frozen_source_sha256']}
    assert final==freeze['frozen_source_sha256']
    digest=hashlib.sha256()
    with (ROOT/'data/videos/S_I_050_Video.mp4').open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
    assert digest.hexdigest()==freeze['video_sha256']
    record.update(completed=True,completed_at=datetime.now(timezone.utc).isoformat(),final_source_sha256=final,
                  source_video_sha256=digest.hexdigest())
    write(OUT/'suite.json',record)
    print('BINARY SUITE COMPLETE',flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
