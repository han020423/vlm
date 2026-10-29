"""고정한 설정을 독립 프로세스와 실제 Jetson 영상 화면에서 검증한다."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/state_refine_20261016/final'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,doc):path.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    if (ROOT/'data/state_confirmed_20261016/plan.json').exists():
        raise RuntimeError('사용자 지시로 미확정 영상 평가를 중단했습니다. evaluation/run_confirmed_selection.py를 사용하세요.')
    OUT.mkdir(parents=True,exist_ok=False)
    freeze_path=ROOT/'data/state_refine_holdout_20261016/selection_freeze.json'
    freeze=json.loads(freeze_path.read_text(encoding='utf-8'))
    for file,digest in freeze['source_sha256'].items():assert sha(ROOT/file)==digest,file
    with (OUT/'tests.log').open('w',encoding='utf-8') as stream:
        subprocess.run([sys.executable,'-m','unittest','evaluation.test_fast_state','evaluation.test_state_refinement',
                        'evaluation.test_path_improvement','evaluation.test_video_live'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    record=dict(started_at=datetime.now(timezone.utc).isoformat(),freeze=freeze,tests_passed=True,runs=[],live_runs=[],completed=False)
    write(OUT/'suite.json',record)
    for repetition in range(1,4):
        modes=['path_binary_v1','state_refined_v1'] if repetition%2 else ['state_refined_v1','path_binary_v1']
        for dataset in ('old50','dev60','holdout40'):
            for mode in modes:
                output=OUT/dataset/mode/f'pass{repetition}'
                print(f'START FINAL {dataset} {mode} pass{repetition}',flush=True)
                subprocess.run([sys.executable,'evaluation/run_refined_state.py','--dataset',dataset,'--path-mode',mode,
                                '--output-dir',str(output)],cwd=ROOT,check=True)
                record['runs'].append(str(output.relative_to(ROOT)));write(OUT/'suite.json',record)
    from evaluation.verify_video_live import verify
    # 개발 집합을 포함한 별도 원본 시퀀스의 실제 GUI 재생이다. 이 결과로 프롬프트를 재조정하지 않는다.
    for index,start in enumerate((300,1400)):
        modes=['path_binary_v1','state_refined_v1'] if not index else ['state_refined_v1','path_binary_v1']
        for mode in modes:
            output=OUT/'live'/f'{mode}_t{start}'
            print(f'START GUI {mode} t{start}',flush=True)
            subprocess.run([sys.executable,'scripts/launch_video_desktop.py','--fast-state','--path-mode',mode,
                '--video','data/videos/S_I_053_Video.mp4','--start-seconds',str(start),'--duration','30',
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
            else:raise TimeoutError('실제 영상 종료를 확인하지 못했습니다: '+str(output))
    final={file:sha(ROOT/file) for file in freeze['source_sha256']}
    assert final==freeze['source_sha256']
    digest=hashlib.sha256()
    with (ROOT/'data/videos/S_I_053_Video.mp4').open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
    assert digest.hexdigest()==freeze['video_sha256']
    record.update(completed=True,completed_at=datetime.now(timezone.utc).isoformat(),final_source_sha256=final,
                  source_video_sha256=digest.hexdigest())
    write(OUT/'suite.json',record);print('REFINEMENT SUITE COMPLETE',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
