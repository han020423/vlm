"""현재 WSL 실행 소스로 실제 Ubuntu IPC 이식 파일 묶음을 만든다."""
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile

root = Path(__file__).resolve().parents[1]
runtime = Path.home() / 'vlm'
assets = root / 'packaging/ipc'
output = root / 'dist'
output.mkdir(exist_ok=True)
runtime_files = [
    'package.xml', 'CMakeLists.txt',
    'launch/ipc.launch.py', 'launch/jetson.launch.py', 'launch/vlm.launch.py', 'launch/camera.launch.py',
    # jetson_objects.py·jetson_situation.py는 IPC에서 실행하지 않지만 CMakeLists가 설치하므로 빌드에 필요하다.
    'scripts/ipc_vlm.py', 'scripts/jetson_vlm.py', 'scripts/jetson_objects.py', 'scripts/jetson_situation.py', 'scripts/ros2_link_env.sh', 'scripts/cyclonedds_config.py',
    'config/ipc_vlm.json',
    'src/corridor.py', 'src/ipc_view.py', 'src/situation.py',
]
files = {name: runtime / name for name in runtime_files}
files.update({name: assets / name for name in ['setup_ipc.sh', 'scripts/ipc_env.bash', 'README.txt']})
manifest = {
    'created_utc': datetime.now(timezone.utc).isoformat(),
    'runtime_source': 'Ubuntu-24.04 WSL ~/vlm',
    'target': 'native Ubuntu 24.04 IPC, amd64/arm64',
    'runtime_files': runtime_files,
    'sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()},
    'excluded': ['models', 'virtual environments', 'build/install caches', 'credentials', 'WSL daemon workaround'],
}
target = output / 'ipc_vlm_ubuntu24.04.tar.gz'
temporary = target.with_suffix('.tmp')
with tarfile.open(temporary, 'w:gz') as archive:
    for name, path in files.items():
        entry = archive.gettarinfo(str(path), arcname='vlm/' + name)
        entry.uid = entry.gid = 0
        entry.uname = entry.gname = ''
        entry.mode = 0o755 if name.endswith(('.sh', '.py')) else 0o644
        with path.open('rb') as stream:
            archive.addfile(entry, stream)
    data = json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8')
    entry = tarfile.TarInfo('vlm/MANIFEST.json')
    entry.size, entry.mode = len(data), 0o644
    archive.addfile(entry, io.BytesIO(data))
temporary.replace(target)
digest = hashlib.sha256(target.read_bytes()).hexdigest()
(output / 'ipc_vlm_ubuntu24.04.sha256').write_text(digest + '  ' + target.name + '\n')
shutil.copyfile(assets / 'README.txt', output / 'IPC_이식_가이드.txt')
print(json.dumps({'bundle': str(target), 'bytes': target.stat().st_size, 'sha256': digest,
                  'runtime_files': len(runtime_files), 'total_files': len(files) + 1}))
