"""실제 모델 로드 후 Ctrl+C가 ROS 노드와 GPU 작업자까지 정리하는지 검증한다."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ros2_launch/jetson_shutdown'


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    OUT=parser.parse_args().output_dir.resolve()
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/'launch.log').open('w') as log:
        proc=subprocess.Popen(['ros2','launch','vlm_bridge','jetson.launch.py','duration:=90',
                               'output_dir:='+str(OUT/'run')],stdout=log,stderr=subprocess.STDOUT,
                              start_new_session=True,
                              preexec_fn=lambda:signal.signal(signal.SIGINT,signal.SIG_DFL))
        try:
            until=time.monotonic()+60
            while time.monotonic()<until:
                output=(OUT/'launch.log').read_text()
                assert proc.poll() is None,output
                if 'MODEL_READY' in output:
                    break
                time.sleep(.2)
            assert 'MODEL_READY' in output,output
            node_pid=int(re.search(r'process started with pid \[(\d+)\]',output).group(1))
            # Jetson 커널에는 /proc/.../children이 없을 수 있어 PPid를 조회한다.
            children=[]
            for entry in Path('/proc').iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    fields=dict(line.split(':',1) for line in (entry/'status').read_text().splitlines() if ':' in line)
                    if int(fields['PPid'])==node_pid:
                        children.append(int(entry.name))
                except (OSError,KeyError,ValueError):
                    continue
            assert children,'VLM worker가 없습니다.'
            proc.send_signal(signal.SIGINT)
            assert proc.wait(timeout=25)==0,(OUT/'launch.log').read_text()
            session=json.loads((OUT/'run/session.json').read_text())
            assert session['error'] is None and session['worker_exit_code']==0,session
            assert all(not Path('/proc',str(p)).exists() for p in [node_pid]+children)
            summary={'success':True,'model_loaded':True,'launch_exit_code':proc.returncode,
                     'worker_exit_code':session['worker_exit_code'],'node_and_children_reaped':True}
            (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
            print(json.dumps(summary))
        finally:
            if proc.poll() is None:
                # SSH의 비대화형 셸이 무시하도록 둔 SIGINT를 위에서 복구한다.
                # 시험 도중 오류가 나도 터미널 Ctrl+C와 같은 그룹 종료로 정리한다.
                os.killpg(proc.pid,signal.SIGINT)
                proc.wait(timeout=25)


if __name__=='__main__':
    main()
