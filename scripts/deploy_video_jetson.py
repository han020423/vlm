"""Windows 비밀번호 입력 터미널에서 Jetson 영상 데모를 설치·검증·실행한다.

비밀번호는 숨김 입력으로 한 번 받고 메모리에만 둔다. 접속 키는 프로젝트에서
기록한 키로 고정하며, 새 스크립트와 영상 복사본만 원격 프로젝트에 보낸다.
"""

import base64
import getpass
import hashlib
import json
import os
from pathlib import Path
import posixpath
import shlex
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/".cache/ssh_client"))
sys.path.insert(0, str(ROOT))
import paramiko
from tools.jetson_ssh import HOST_KEY, REMOTE, ensure_directory, execute

STATUS = ROOT/".cache/video_deploy_status.json"


def status(phase, **details):
    STATUS.write_text(json.dumps({"phase": phase, **details}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(phase, flush=True)


def upload(sftp, local, remote):
    """원격 복사가 중단되면 완성본으로 오인하지 않게 .upload 파일에 먼저 쓴다."""
    ensure_directory(sftp, posixpath.dirname(remote))
    digest = hashlib.sha256(local.read_bytes()).hexdigest() if local.stat().st_size < 100_000_000 else None
    try:
        info = sftp.stat(remote)
        if info.st_size == local.stat().st_size:
            if digest:
                with sftp.open(remote, "rb") as source:
                    if hashlib.sha256(source.read()).hexdigest() == digest:
                        return
            else:
                return
        raise RuntimeError("이미 다른 원격 파일이 있습니다: " + remote)
    except FileNotFoundError:
        pass
    temporary = remote+".upload"
    updated = 0

    def progress(sent, total):
        nonlocal updated
        now = time.monotonic()
        if now-updated >= 3:
            status("uploading", file=local.name, sent=sent, total=total)
            updated = now

    sftp.put(str(local), temporary, callback=progress)
    sftp.rename(temporary, remote)
    sftp.chmod(remote, 0o755 if local.suffix == ".sh" else 0o644)


def main():
    status("waiting_for_password")
    print("Jetson hana@192.168.0.26 SSH password (입력 문자는 표시되지 않습니다).", flush=True)
    password = getpass.getpass("Password: ")
    client = paramiko.SSHClient()
    key = paramiko.Ed25519Key(data=base64.b64decode(HOST_KEY))
    client.get_host_keys().add("192.168.0.26", key.get_name(), key)
    try:
        status("connecting")
        client.connect("192.168.0.26", username="hana", password=password, timeout=15,
                       look_for_keys=False, allow_agent=False)
        password = None
        status("preflight")
        environment = 'PYTHONPATH="$PWD/.cache/video/python" '
        dependency = environment+".venv-edgellm/bin/python -c 'import cv2; assert cv2.__version__ == \"4.11.0\"'"
        if execute(client, dependency, log_path=ROOT/".cache/video_dependency_check.log"):
            install = ".venv-edgellm/bin/python -m pip install --only-binary=:all: --no-deps --target .cache/video/python opencv-python==4.11.0.86"
            if execute(client, install, log_path=ROOT/".cache/video_dependency_install.log"):
                raise RuntimeError("영상 전용 OpenCV 설치 실패")
        preflight = environment+".venv-edgellm/bin/python -c " + shlex.quote(
            "import cv2, PIL; from experimental.server import LLM; "
            "print('OpenCV',cv2.__version__); print('GStreamer', 'GStreamer:                   YES' in cv2.getBuildInformation()); "
            "from pathlib import Path; print('AWQ',Path('models/qwen3vl2b_int4_awq_128').is_dir())")
        if execute(client, preflight, log_path=ROOT/".cache/video_preflight.log"):
            raise RuntimeError("Jetson 실행환경 점검 실패. .cache/video_preflight.log를 확인하세요.")
        with client.open_sftp() as sftp:
            # 기존 상태 파서·프롬프트를 바꾸지 않고 호스트와 같다는 것을 먼저 확인한다.
            for relative in ("scripts/test_edgellm.py", "src/semantic.py"):
                with sftp.open(REMOTE+"/"+relative, "rb") as source:
                    if hashlib.sha256(source.read()).digest() != hashlib.sha256((ROOT/relative).read_bytes()).digest():
                        raise RuntimeError("기존 원격 코드와 호스트가 다릅니다: " + relative)
            for relative in ("scripts/run_video_vlm.py", "scripts/run_video_vlm.sh", "scripts/launch_video_desktop.py", "data/videos/S_I_051_Video.mp4", "data/videos/source.json"):
                upload(sftp, ROOT/relative, REMOTE+"/"+relative)
        # 같은 크기의 파일이 이미 있을 때도 영상 원본 해시가 다르면 실행하지 않는다.
        expected = json.loads((ROOT/"data/videos/source.json").read_text(encoding="utf-8"))["sha256"]
        check = ".venv-edgellm/bin/python -c " + shlex.quote(
            "import hashlib; from pathlib import Path; "
            f"assert hashlib.file_digest(Path('data/videos/S_I_051_Video.mp4').open('rb'),'sha256').hexdigest()=={expected!r}; print('Video SHA256 OK')")
        if execute(client, check):
            raise RuntimeError("원격 영상 해시 불일치")
        status("testing_real_awq")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        test_dir = "results/video_live/remote_smoke_"+stamp
        if execute(client, f"bash scripts/run_video_vlm.sh --headless --duration 8 --output-dir {test_dir}",
                   log_path=ROOT/".cache/video_jetson_smoke.log"):
            raise RuntimeError("실제 AWQ 영상 추론 실패. .cache/video_jetson_smoke.log를 확인하세요.")
        local_result = ROOT/"results/video_live"/("jetson_smoke_"+stamp)
        local_result.mkdir(parents=True, exist_ok=False)
        with client.open_sftp() as sftp:
            for name in ("session.json", "responses.jsonl", "model.log"):
                sftp.get(REMOTE+"/"+test_dir+"/"+name, str(local_result/name))
        status("launching_desktop", smoke_result=str(local_result))
        # 실제 로그인한 사용자 데스크톱에만 창을 띄우며 SSH 화면 전송은 사용하지 않는다.
        launch = ".venv-edgellm/bin/python scripts/launch_video_desktop.py"
        if execute(client, launch, log_path=ROOT/".cache/video_desktop_launch.log"):
            raise RuntimeError("데스크톱 터미널 열기 실패. Jetson 데스크톱에서 bash scripts/run_video_vlm.sh를 실행하세요.")
        status("complete", smoke_result=str(local_result), desktop_launch="requested")
    except Exception as error:
        status("failed", error=f"{type(error).__name__}: {error}")
        traceback.print_exc()
        return 1
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    code = main()
    input("Enter로 이 입력 터미널을 닫으세요.")
    raise SystemExit(code)
