"""Keep one pinned Jetson connection; credentials stay in process memory only."""
import base64
import getpass
import json
from pathlib import Path
import shlex
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / '.cache/ssh_client'), str(ROOT)]
import paramiko
from tools.jetson_ssh import HOST_KEY, REMOTE, execute, ensure_directory

WORK = ROOT / '.cache/ros2_link'


def save(name, data):
    target = WORK / (name + '.json')
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(target)


def local(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Path outside workspace')
    return path


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    save('status', {'phase': 'waiting_for_password'})
    client = paramiko.SSHClient()
    key = paramiko.Ed25519Key(data=base64.b64decode(HOST_KEY))
    client.get_host_keys().add('192.168.0.26', key.get_name(), key)
    try:
        for attempt in range(3):
            password = getpass.getpass('Jetson hana SSH / sudo password (hidden): ')
            try:
                client.connect('192.168.0.26', username='hana', password=password,
                               look_for_keys=False, allow_agent=False, timeout=15)
                break
            except paramiko.AuthenticationException:
                client.close()
                if attempt == 2:
                    raise
                save('status', {'phase': 'waiting_for_password', 'last_error': 'Authentication rejected; retry in terminal'})
                print('Authentication rejected. Please try again.', flush=True)
        client.get_transport().set_keepalive(30)
        save('status', {'phase': 'ready'})
        print('Connected. Keep this terminal open until installation and checks finish.', flush=True)
        # A new authenticated session must not replay the previous session's command.
        request_path = WORK / 'request.json'
        previous = json.loads(request_path.read_text(encoding='utf-8-sig'))['id'] if request_path.exists() else None
        while True:
            request_path = WORK / 'request.json'
            if not request_path.exists():
                time.sleep(.3)
                continue
            try:
                request = json.loads(request_path.read_text(encoding='utf-8-sig'))
            except (json.JSONDecodeError, PermissionError):
                time.sleep(.3)
                continue
            if request['id'] == previous:
                time.sleep(.3)
                continue
            previous = request['id']
            result = {'id': previous}
            save('status', {'phase': 'running', **result})
            try:
                if request['action'] == 'exit':
                    save('result', {**result, 'success': True})
                    break
                if request['action'] == 'upload':
                    with client.open_sftp() as sftp:
                        for relative in request['files']:
                            destination = REMOTE + '/' + relative
                            ensure_directory(sftp, str(Path(destination).parent).replace('\\', '/'))
                            sftp.put(str(local(relative)), destination)
                    result['success'] = True
                elif request['action'] == 'download':
                    with client.open_sftp() as sftp:
                        for relative in request['files']:
                            target = local(relative)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            sftp.get(REMOTE + '/' + relative, str(target))
                    result['success'] = True
                elif request['action'] == 'exec':
                    command = request['command']
                    # Password goes through stdin, never the command, environment, or disk.
                    if request.get('sudo'):
                        command = 'cd ' + shlex.quote(REMOTE) + ' && sudo -S -p "" bash -c ' + shlex.quote(command)
                        stdin, stdout, stderr = client.exec_command(command)
                        stdin.write(password + '\n')
                        stdin.flush()
                        stdin.channel.shutdown_write()
                        channel = stdout.channel
                        target = local(request['log'])
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with target.open('w', encoding='utf-8') as log:
                            while not channel.exit_status_ready() or channel.recv_ready() or channel.recv_stderr_ready():
                                for ready, receive in ((channel.recv_ready, channel.recv), (channel.recv_stderr_ready, channel.recv_stderr)):
                                    if ready():
                                        output = receive(65536).decode('utf-8', errors='replace')
                                        print(output, end='', flush=True)
                                        log.write(output)
                                        log.flush()
                                time.sleep(.1)
                        code = channel.recv_exit_status()
                    else:
                        code = execute(client, command, log_path=local(request['log']))
                    result.update(success=code == 0, exit_code=code)
                else:
                    raise ValueError('Unsupported action')
            except Exception as error:
                result.update(success=False, error=f'{type(error).__name__}: {error}')
            save('result', result)
            save('status', {'phase': 'ready', 'last_id': previous})
        del password
        save('status', {'phase': 'closed'})
    except Exception as error:
        save('status', {'phase': 'failed', 'error': f'{type(error).__name__}: {error}'})
        print(f'{type(error).__name__}: {error}', flush=True)
        input('Press Enter to close.')
    finally:
        client.close()


if __name__ == '__main__':
    main()
