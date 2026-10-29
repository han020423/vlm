"""숨김 비밀번호 입력 후 영상 데모 설치·점검용 SSH 연결을 유지한다.

명령 파일에는 비밀번호를 넣지 않는다. 접속 후 인증 정보는 버리고 연결만 유지해
환경 점검 실패를 수정할 때마다 비밀번호를 다시 받는 일을 피한다.
"""

import base64
import argparse
import getpass
import ipaddress
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/".cache/ssh_client"))
sys.path.insert(0, str(ROOT))
import paramiko
from tools.jetson_ssh import HOST_KEY, REMOTE, execute, ensure_directory
from scripts.deploy_video_jetson import upload

REQUEST = ROOT/".cache/video_ssh_request.json"
RESULT = ROOT/".cache/video_ssh_result.json"
STATUS = ROOT/".cache/video_ssh_status.json"


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def project_path(relative):
    path = (ROOT/relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("프로젝트 밖의 로컬 파일은 전송하지 않습니다.")
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',default='192.168.0.26',help='사용자가 확인한 Jetson IPv4 주소. 기존 공개 키 고정은 유지한다.')
    args=parser.parse_args()
    host=str(ipaddress.IPv4Address(args.host))
    write_json(STATUS, {"phase": "waiting_for_password"})
    password = getpass.getpass("Jetson hana SSH password (hidden): ")
    client = paramiko.SSHClient()
    key = paramiko.Ed25519Key(data=base64.b64decode(HOST_KEY))
    client.get_host_keys().add(host, key.get_name(), key)
    try:
        client.connect(host, username="hana", password=password, timeout=15,
                       look_for_keys=False, allow_agent=False)
        del password
        client.get_transport().set_keepalive(30)
        write_json(STATUS, {"phase": "ready"})
        print("SSH 연결 완료. 설치·검증이 끝날 때까지 이 창을 열어 두세요.", flush=True)
        previous_id = None
        while True:
            if not REQUEST.exists():
                time.sleep(.3)
                continue
            try:
                request = json.loads(REQUEST.read_text(encoding="utf-8-sig"))
            except json.JSONDecodeError:
                time.sleep(.3)
                continue
            if request["id"] == previous_id:
                time.sleep(.3)
                continue
            previous_id = request["id"]
            result = {"id": previous_id, "action": request["action"]}
            write_json(STATUS, {"phase": "running", **result})
            try:
                if request["action"] == "exit":
                    write_json(RESULT, {**result, "success": True})
                    break
                if request["action"] == "exec":
                    code = execute(client, request["command"], log_path=project_path(request["log"]))
                    result.update(success=code == 0, exit_code=code)
                elif request["action"] == "upload":
                    with client.open_sftp() as sftp:
                        for relative in request["files"]:
                            upload(sftp, project_path(relative), REMOTE+"/"+relative)
                    result["success"] = True
                elif request["action"] == "download":
                    with client.open_sftp() as sftp:
                        for relative in request["files"]:
                            local = project_path(relative)
                            local.parent.mkdir(parents=True, exist_ok=True)
                            sftp.get(REMOTE+"/"+relative, str(local))
                    result["success"] = True
                else:
                    raise ValueError("지원하지 않는 작업입니다.")
            except Exception as error:
                result.update(success=False, error=f"{type(error).__name__}: {error}")
                traceback.print_exc()
            write_json(RESULT, result)
            write_json(STATUS, {"phase": "ready", "last_id": previous_id})
    except Exception as error:
        write_json(STATUS, {"phase": "failed", "error": f"{type(error).__name__}: {error}"})
        traceback.print_exc()
        input("Enter로 닫으세요.")
        return 1
    finally:
        client.close()
    write_json(STATUS, {"phase": "closed"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
