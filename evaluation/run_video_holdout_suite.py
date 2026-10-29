"""새 이미지 반복 비교와 새 영상 구간의 실제 GUI 속도 측정을 순서대로 실행한다."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/video_holdout_20261015'

def write(path, doc):
    path.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    record = dict(started_at=datetime.now(timezone.utc).isoformat(), runs=[], completed=False)
    write(OUT/'suite.json',record)
    for repetition in range(1,4):
        modes = ['simple','path_ensemble_v1'] if repetition % 2 else ['path_ensemble_v1','simple']
        for mode in modes:
            output = OUT/mode/f'pass{repetition}'
            print(f'START {mode} pass{repetition}',flush=True)
            subprocess.run([sys.executable,'evaluation/run_video_holdout.py','--path-mode',mode,
                            '--output-dir',str(output)],cwd=ROOT,check=True)
            record['runs'].append(str(output.relative_to(ROOT)))
            write(OUT/'suite.json',record)
    from evaluation.verify_video_live import verify
    record['live_runs'] = []
    for index, start in enumerate((603,1023)):
        modes = ['simple','path_ensemble_v1'] if index % 2 == 0 else ['path_ensemble_v1','simple']
        for mode in modes:
            output = OUT/'live'/f'{mode}_t{start}'
            print(f'START GUI {mode} {start}',flush=True)
            subprocess.run([sys.executable,'scripts/launch_video_desktop.py','--fast-state',
                '--path-mode',mode,'--start-seconds',str(start),'--duration','30',
                '--output-dir',str(output)],cwd=ROOT,check=True)
            deadline = time.monotonic()+150
            while time.monotonic() < deadline:
                session_path = output/'session.json'
                try:
                    session = json.loads(session_path.read_text(encoding='utf-8'))
                    if 'playback_wall_seconds' in session:
                        assert session['worker_exit_code'] == 0
                        assert session['failures'] == 0
                        result = verify(output)
                        record['live_runs'].append(result)
                        write(OUT/'suite.json',record)
                        break
                except (FileNotFoundError,json.JSONDecodeError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError('GUI 영상 실행 종료를 확인하지 못했습니다: '+str(output))
    freeze = json.loads((ROOT/'data/video_holdout_20261015/freeze.json').read_text(encoding='utf-8'))
    hashes = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in freeze['frozen_source_sha256']}
    assert hashes == freeze['frozen_source_sha256']
    record.update(completed=True, completed_at=datetime.now(timezone.utc).isoformat(),
                  final_source_sha256=hashes)
    write(OUT/'suite.json',record)
    print('HOLDOUT SUITE COMPLETE',flush=True)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
