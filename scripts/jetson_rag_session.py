"""비밀번호를 저장하지 않는 단일 SSH 세션에서 RAG 자료 전송과 실험 명령을 실행한다."""
import base64
import getpass
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys

import paramiko

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from tools.jetson_ssh import HOST_KEY, REMOTE, ensure_directory, execute


def local_path(relative):
    path = (PROJECT / relative).resolve()
    if not path.is_relative_to(PROJECT):
        raise ValueError('Local path must remain in this project')
    return path


def main():
    password = os.environ.get('VLM_SSH_PASSWORD') or getpass.getpass('Jetson SSH password: ')
    client = paramiko.SSHClient()
    key = paramiko.Ed25519Key(data=base64.b64decode(HOST_KEY))
    client.get_host_keys().add('192.168.0.26', key.get_name(), key)
    client.connect('192.168.0.26', username='hana', password=password, timeout=15,
                   look_for_keys=False, allow_agent=False)
    del password
    print('SSH_READY', flush=True)
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                action = request['action']
                if action == 'exit':
                    break
                if action == 'exec':
                    code = execute(client, request['command'], log_path=local_path(request['log']) if request.get('log') else None)
                    print(json.dumps({'action': action, 'exit_code': code}), flush=True)
                elif action == 'upload':
                    with client.open_sftp() as sftp:
                        count = 0
                        for relative in request['files']:
                            path = local_path(relative)
                            destination = REMOTE + '/' + path.relative_to(PROJECT).as_posix()
                            ensure_directory(sftp, str(Path(destination).parent).replace('\\', '/'))
                            digest = hashlib.sha256(path.read_bytes()).hexdigest()
                            try:
                                with sftp.open(destination, 'rb') as stream:
                                    existing = hashlib.sha256(stream.read()).hexdigest()
                            except FileNotFoundError:
                                existing = None
                            if existing is not None and existing != digest:
                                raise ValueError(f'Remote file differs: {relative}; use a new artifact path')
                            if existing is None:
                                sftp.put(str(path), destination)
                            with sftp.open(destination, 'rb') as stream:
                                if hashlib.sha256(stream.read()).hexdigest() != digest:
                                    raise ValueError(f'Transfer hash mismatch: {relative}')
                            count += 1
                    print(json.dumps({'action': action, 'files_verified': count}), flush=True)
                elif action == 'download':
                    with client.open_sftp() as sftp:
                        count = 0
                        for relative in request['files']:
                            path = local_path(relative)
                            path.parent.mkdir(parents=True, exist_ok=True)
                            remote = REMOTE + '/' + path.relative_to(PROJECT).as_posix()
                            with sftp.open(remote, 'rb') as stream:
                                data = stream.read()
                            if path.exists() and path.read_bytes() != data:
                                raise ValueError(f'Local artifact differs: {relative}')
                            path.write_bytes(data)
                            count += 1
                    print(json.dumps({'action': action, 'files_downloaded': count}), flush=True)
                else:
                    raise ValueError('Unknown action')
            except Exception as error:
                print(json.dumps({'error_type': type(error).__name__, 'error': str(error)}, ensure_ascii=False), flush=True)
            print('SSH_READY', flush=True)
    finally:
        client.close()


if __name__ == '__main__':
    main()
