"""사용자 요청으로 이번 한국어 설명 시험 프로세스만 정상 중단한다."""
import base64
import getpass
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.cache/ssh_client'))
sys.path.insert(0,str(ROOT))
import paramiko
from tools.jetson_ssh import HOST_KEY,execute
client=paramiko.SSHClient()
key=paramiko.Ed25519Key(data=base64.b64decode(HOST_KEY))
client.get_host_keys().add('192.168.0.26',key.get_name(),key)
password=getpass.getpass('Jetson SSH password (hidden): ')
try:
    client.connect('192.168.0.26',username='hana',password=password,timeout=15,look_for_keys=False,allow_agent=False)
    del password
    execute(client,"pkill -INT -f '^.venv-edgellm/bin/python evaluation/run_scene_analysis.py$'")
finally:
    client.close()
