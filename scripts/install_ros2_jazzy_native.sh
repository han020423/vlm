#!/usr/bin/env bash
# Install Jazzy on Ubuntu Noble without upgrading the GPU stack or VLM environment.
set -euo pipefail
if [[ $(id -u) -ne 0 ]]; then
    echo 'Run with sudo.' >&2
    exit 1
fi
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$task_root"
mkdir -p .cache/ros2_native
export DEBIAN_FRONTEND=noninteractive
export NEEDRESTART_MODE=l
dpkg-query -W '-f=${binary:Package}\t${Version}\n' > .cache/ros2_native/system_before.tsv
dpkg-deb --field .cache/ros2_link/ros2-apt-source.deb Package | /usr/bin/python3 -c 'import sys; assert sys.stdin.read().strip()=="ros2-apt-source"'
dpkg --install .cache/ros2_link/ros2-apt-source.deb
apt-get update
apt-get -s --no-remove --no-install-recommends install ros-jazzy-ros-base ros-jazzy-rmw-fastrtps-cpp > .cache/ros2_native/apt_plan.txt
/usr/bin/python3 - <<'PY'
import json, pathlib, re, subprocess
root=pathlib.Path('.cache/ros2_native')
text=(root/'apt_plan.txt').read_text()
allowed={'libxml2-dev','libxml2','libssl3t64','libsqlite3-0','openssl'}
changes=[]
for line in text.splitlines():
    if line.startswith('Remv '):
        raise SystemExit('Refusing package removal: '+line)
    match=re.match(r'^Inst (\S+) \[([^\]]+)\] \((\S+)',line)
    if match:
        package,old,new=match.groups()
        if package.split(':')[0] not in allowed or old.split('-')[0]!=new.split('-')[0]:
            raise SystemExit('Unexpected existing-package change: '+line)
        subprocess.run(['dpkg','--compare-versions',new,'ge',old],check=True)
        changes.append({'package':package,'before':old,'after':new})
(root/'planned_existing_changes.json').write_text(json.dumps(changes,indent=2))
print('Existing packages: same-upstream-version Ubuntu patches only.')
print(json.dumps(changes,indent=2))
PY
apt-get -y --no-remove --no-install-recommends -o Dpkg::Options::=--force-confold install ros-jazzy-ros-base ros-jazzy-rmw-fastrtps-cpp
dpkg-query -W '-f=${binary:Package}\t${Version}\n' > .cache/ros2_native/system_after.tsv
dpkg-query -W ros-jazzy-ros-base ros-jazzy-rclpy ros-jazzy-rmw-fastrtps-cpp
test -f /opt/ros/jazzy/setup.bash
