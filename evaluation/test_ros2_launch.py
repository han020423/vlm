"""실제 launch 프로세스로 인자 오류·중복 실행·Ctrl+C 정리를 검증한다."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ros2_launch/lifecycle'


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    base=['ros2','launch','vlm_bridge','ipc.launch.py']
    bad=subprocess.run(base+['peer:=not-an-ip'],capture_output=True,text=True,timeout=15)
    (OUT/'invalid_peer.log').write_text(bad.stdout+bad.stderr)
    assert bad.returncode!=0,'잘못된 IP가 허용됨'
    with (OUT/'owner.log').open('w') as log:
        proc=subprocess.Popen(base+['headless:=true','duration:=60',
            'topic_prefix:=/vlm_launch_lifecycle','output_dir:='+str(OUT/'owner')],stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+15
            while time.monotonic()<deadline and 'IPC RGB / ROS' not in (OUT/'owner.log').read_text():
                assert proc.poll() is None,(OUT/'owner.log').read_text()
                time.sleep(.1)
            assert 'IPC RGB / ROS' in (OUT/'owner.log').read_text()
            duplicate=subprocess.run(base+['headless:=true','duration:=1','output_dir:='+str(OUT/'duplicate')],
                                     capture_output=True,text=True,timeout=15)
            (OUT/'duplicate.log').write_text(duplicate.stdout+duplicate.stderr)
            assert duplicate.returncode!=0 and '이미 실행 중' in duplicate.stdout
            assert not (OUT/'duplicate').exists()
            proc.send_signal(signal.SIGINT)
            assert proc.wait(timeout=20)==0,(OUT/'owner.log').read_text()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    session=json.loads((OUT/'owner/session.json').read_text())
    assert session['error'] is None,session
    assert session['settings']['network']['topic_prefix']=='/vlm_launch_lifecycle'
    pid=int(re.search(r'process started with pid \[(\d+)\]',(OUT/'owner.log').read_text()).group(1))
    assert not Path('/proc',str(pid)).exists(),'노드 프로세스가 종료되지 않음'
    summary={'success':True,'checks':['invalid peer returns nonzero','duplicate launch returns nonzero',
        'topic prefix argument applied','SIGINT exits cleanly','node process reaped'],'session':session}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps({'success':True,'checks':summary['checks']},ensure_ascii=False))


if __name__=='__main__':
    main()
