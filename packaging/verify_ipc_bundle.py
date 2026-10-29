"""묶음을 별도 폴더에 풀어 설치 스크립트·빌드·headless 실행을 검사한다."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile

root = Path(__file__).resolve().parents[1]
archive_path = root / 'dist/ipc_vlm_ubuntu24.04.tar.gz'
target = Path(tempfile.mkdtemp(prefix='vlm_ipc_bundle_'))
with tarfile.open(archive_path) as archive:
    assert all(x.name.startswith('vlm/') and not x.issym() and not x.islnk() for x in archive.getmembers())
    archive.extractall(target, filter='data')
package = target / 'vlm'
manifest = json.loads((package / 'MANIFEST.json').read_text())
for name, digest in manifest['sha256'].items():
    assert hashlib.sha256((package / name).read_bytes()).hexdigest() == digest, name
for name in manifest['runtime_files']:
    assert (package / name).read_bytes() == (Path.home() / 'vlm' / name).read_bytes(), name
for script in ['setup_ipc.sh', 'scripts/ipc_env.bash', 'scripts/ros2_link_env.sh']:
    subprocess.run(['bash', '-n', str(package / script)], check=True)

# 실제 apt 설치와 사용자 환경 변경은 하지 않고, 그대로 빌드하는 경로를 검증한다.
before = (Path.home() / '.bashrc').read_bytes()
environment = dict(os.environ)
for name in ['VLM_PROJECT_ROOT', 'AMENT_PREFIX_PATH', 'COLCON_PREFIX_PATH', 'CMAKE_PREFIX_PATH']:
    environment.pop(name, None)
build = subprocess.run(['bash', 'setup_ipc.sh', '192.168.0.26',
                        '--skip-packages', '--no-shell-setup'],
                       cwd=package, env=environment, capture_output=True, text=True, timeout=90)
logs = root / 'results/ipc_bundle'
logs.mkdir(parents=True, exist_ok=True)
(logs / 'build.log').write_text(build.stdout + build.stderr)
assert build.returncode == 0, build.stdout + build.stderr
assert (Path.home() / '.bashrc').read_bytes() == before
installed = package / 'ros2_install/vlm_bridge'
assert (installed / 'share/vlm_bridge/project_root.txt').read_text().strip() == str(package)
for name in ['ipc_vlm.py', 'jetson_vlm.py']:
    assert (installed / 'lib/vlm_bridge' / name).read_bytes() == (package / 'scripts' / name).read_bytes()
for name in ['ipc.launch.py', 'jetson.launch.py', 'vlm.launch.py', 'camera.launch.py']:
    assert (installed / 'share/vlm_bridge/launch' / name).read_bytes() == (package / 'launch' / name).read_bytes(), name

command = (
    'source /opt/ros/jazzy/setup.bash && source '
    + shlex.quote(str(package / 'ros2_install/setup.bash'))
    + ' && ros2 launch vlm_bridge ipc.launch.py headless:=true duration:=2'
    + ' device:=/dev/vlm_bundle_test_no_camera peer:=127.0.0.1 domain_id:=62'
    + ' topic_prefix:=/vlm_bundle_check output_dir:=' + shlex.quote(str(package / 'results/check'))
)
run = subprocess.run(['bash', '-c', command], cwd='/tmp', env=environment,
                     capture_output=True, text=True, timeout=25)
(logs / 'launch.log').write_text(run.stdout + run.stderr)
assert run.returncode == 0, run.stdout + run.stderr
session = json.loads((package / 'results/check/session.json').read_text())
assert session['error'] is None and session['sent'] == 0, session
assert session['camera_error'] is not None, session
result = {
    'success': True,
    'archive_sha256': hashlib.sha256(archive_path.read_bytes()).hexdigest(),
    'checks': ['archive hash manifest', 'runtime source equals current WSL source',
               'shell syntax', 'setup build without apt/shell changes', 'native install path',
               'installed scripts and launch files match source', 'headless launch from /tmp', 'clean exit'],
    'package_root': str(package),
    'not_tested': ['fresh IPC apt installation', 'physical IPC camera/permissions/network'],
    'camera_note': '검증에는 없는 장치를 지정해 실행 중인 사용자의 카메라를 점유하지 않았다.',
}
(logs / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps(result, ensure_ascii=False, indent=2))
