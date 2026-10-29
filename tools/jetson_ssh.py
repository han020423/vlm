"""재설치한 젯슨에 기존 소스를 복원하고 고정된 SSH 키로 작업을 실행한다."""

import argparse
import base64
import hashlib
import getpass
import os
import posixpath
import shlex
import sys
import time
from pathlib import Path

import paramiko

PROJECT = Path(__file__).resolve().parents[1]
REMOTE = "/home/hana/Desktop/vlm"
# 재설치 후 같은 USB 일련번호의 직접 연결과 LAN 연결에서 대조한 공개 키다.
# 예전 실험의 연결 기록은 수정하지 않으며, 키가 다시 바뀌면 연결을 거부한다.
HOST_KEY = "AAAAC3NzaC1lZDI1NTE5AAAAID3KMCcsmNq3/Tevui5vu6mKu2Vm6n5IJZlWgSzgt6bu"


def ensure_directory(sftp, path):
    """복원 대상의 상위 폴더만 만들며 기존 파일은 삭제하지 않는다."""
    try:
        sftp.stat(path)
    except FileNotFoundError:
        ensure_directory(sftp, posixpath.dirname(path))
        sftp.mkdir(path)


def restore(client):
    """과거 실행환경과 대용량 결과는 제외하고 기존 코드와 평가 자료를 복원한다."""
    files = [PROJECT / name for name in (
        "README.md", "requirements.txt", "requirements-edgellm.txt",
        "정수ENC_AMR_VLM_개발작업지시서_주석규칙반영.md",
    )]
    for folder in ("src", "evaluation", "scripts", "tools", "data"):
        files.extend(path for path in (PROJECT / folder).rglob("*")
                     if path.is_file() and not path.is_symlink()
                     and "__pycache__" not in path.parts
                     # 호스트 전용 SDK 소스는 젯슨의 애플리케이션 코드가 아니다.
                     and path.relative_to(PROJECT).parts[:2] != ("tools", "TensorRT-Edge-LLM"))
    with client.open_sftp() as sftp:
        ensure_directory(sftp, REMOTE)
        count = 0
        for path in sorted(files):
            relative = path.relative_to(PROJECT).as_posix()
            destination = REMOTE + "/" + relative
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            ensure_directory(sftp, posixpath.dirname(destination))
            try:
                with sftp.open(destination, "rb") as stream:
                    existing = hashlib.sha256(stream.read()).hexdigest()
            except FileNotFoundError:
                existing = None
            if existing is not None and existing != digest:
                raise RuntimeError(f"원격 파일이 달라 덮어쓰지 않습니다: {relative}")
            if existing is None:
                sftp.put(str(path), destination)
                sftp.chmod(destination, 0o755 if path.suffix == ".sh" else 0o644)
            with sftp.open(destination, "rb") as stream:
                if hashlib.sha256(stream.read()).hexdigest() != digest:
                    raise RuntimeError(f"전송 해시 불일치: {relative}")
            count += 1
        print(f"기존 코드·자료 복원 및 해시 확인: {count}개", flush=True)


def execute(client, command, sudo=False, log_path=None):
    """원격 명령의 종료값을 보존하고 비밀번호는 명령 문자열 대신 표준입력으로 전달한다."""
    if sudo:
        command = "sudo -S -p '' bash -c " + shlex.quote(command)
    command = "cd " + shlex.quote(REMOTE) + " && " + command
    stdin, stdout, _ = client.exec_command(command)
    if sudo:
        stdin.write(os.environ["VLM_SSH_PASSWORD"] + "\n")
        stdin.flush()
    stdin.channel.shutdown_write()
    log = None
    try:
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log = log_path.open("w", encoding="utf-8")
        channel = stdout.channel
        while not channel.exit_status_ready() or channel.recv_ready() or channel.recv_stderr_ready():
            for ready, receive, output in (
                (channel.recv_ready, channel.recv, sys.stdout),
                (channel.recv_stderr_ready, channel.recv_stderr, sys.stderr),
            ):
                if ready():
                    text = receive(65536).decode("utf-8", errors="replace")
                    output.write(text)
                    output.flush()
                    if log:
                        log.write(text)
                        log.flush()
            time.sleep(0.1)
        return channel.recv_exit_status()
    finally:
        if log:
            log.close()


def main():
    """복원과 명령 실행만 제공하며 시스템 설정이나 모델을 임의로 바꾸지 않는다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("restore", "exec"))
    parser.add_argument("command", nargs="?")
    parser.add_argument("--sudo", action="store_true")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.action == "exec" and not args.command:
        parser.error("exec에는 실행할 명령이 필요합니다.")
    client = paramiko.SSHClient()
    key = paramiko.Ed25519Key(data=base64.b64decode(HOST_KEY))
    client.get_host_keys().add("192.168.0.26", key.get_name(), key)
    # 비밀번호를 명령 인자·파일에 남기지 않고 필요할 때만 숨김 입력으로 받는다.
    password = os.environ.get("VLM_SSH_PASSWORD") or getpass.getpass("Jetson SSH password: ")
    os.environ["VLM_SSH_PASSWORD"] = password
    client.connect("192.168.0.26", username="hana", password=password,
                   timeout=15, look_for_keys=False, allow_agent=False)
    try:
        if args.action == "restore":
            restore(client)
            return 0
        return execute(client, args.command, args.sudo, args.log)
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
