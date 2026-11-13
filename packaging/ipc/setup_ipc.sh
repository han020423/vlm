#!/usr/bin/env bash
# Ubuntu IPC의 의존성 설치, IP 설정, ROS 빌드와 터미널 환경을 준비한다.
# 프로그램 실행은 설치 후 ros2 launch로 한다.
set -eo pipefail
ipc_setup_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ipc_env_script="$ipc_setup_root/scripts/ipc_env.bash"
# Git 저장소에서 실행하면(packaging/ipc/setup_ipc.sh) 저장소 루트를 패키지 루트로 쓴다.
if [[ ! -f "$ipc_setup_root/package.xml" && -f "$ipc_setup_root/../../package.xml" ]]; then
    ipc_setup_root="$(cd -- "$ipc_setup_root/../.." && pwd)"
fi
ipc_peer="${1:-}"
if [[ -z "$ipc_peer" || "$ipc_peer" == --help ]]; then
    echo "사용법: bash setup_ipc.sh JETSON_IP"
    echo "검증용 옵션: --skip-packages --no-shell-setup"
    exit 0
fi
shift
ipc_install_packages=true
ipc_register_shell=true
for ipc_option in "$@"; do
    case "$ipc_option" in
        --skip-packages) ipc_install_packages=false ;;
        --no-shell-setup) ipc_register_shell=false ;;
        *) echo "알 수 없는 옵션: $ipc_option" >&2; exit 2 ;;
    esac
done
if [[ "$EUID" == 0 ]]; then
    echo "일반 사용자로 실행하세요. 필요한 단계에서만 sudo를 사용합니다." >&2
    exit 2
fi
source /etc/os-release
if [[ "$ID" != ubuntu || "$VERSION_ID" != 24.04 ]]; then
    echo "이 설치 파일은 Ubuntu 24.04 IPC용입니다." >&2
    exit 2
fi
if [[ -f /etc/nv_tegra_release ]]; then
    echo "이 설치 파일은 IPC용입니다. 기존 Jetson에는 실행하지 마세요." >&2
    exit 2
fi
/usr/bin/python3 - "$ipc_peer" <<'PY'
import ipaddress, sys
ipaddress.IPv4Address(sys.argv[1])
PY
export LANG=C.UTF-8
cd "$ipc_setup_root"
mkdir -p .cache/ipc_setup
if "$ipc_install_packages"; then
    sudo apt-get update
    sudo apt-get --no-remove install -y curl ca-certificates software-properties-common
    sudo add-apt-repository -y universe
    if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
        # ROS 공식 ros2-apt-source 패키지로 저장소와 서명키를 등록한다.
        curl -fL --retry 2 https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
            -o .cache/ipc_setup/ros_apt_release.json
        ipc_apt_version="$(/usr/bin/python3 - <<'PY'
import json, re
tag = json.load(open('.cache/ipc_setup/ros_apt_release.json'))['tag_name']
if not re.fullmatch(r'[0-9]+(?:\.[0-9]+)*', tag):
    raise SystemExit('ROS 저장소 패키지 버전을 확인할 수 없습니다.')
print(tag)
PY
)"
        curl -fL --retry 2 \
            "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ipc_apt_version}/ros2-apt-source_${ipc_apt_version}.noble_all.deb" \
            -o .cache/ipc_setup/ros2-apt-source.deb
        sudo dpkg -i .cache/ipc_setup/ros2-apt-source.deb
    fi
    sudo apt-get update
    sudo apt-get --no-remove install -y \
        ros-jazzy-ros-base ros-jazzy-launch-ros ros-jazzy-ament-cmake \
        ros-jazzy-rmw-fastrtps-cpp ros-jazzy-sensor-msgs ros-jazzy-std-msgs \
        ros-jazzy-orbbec-camera ros-jazzy-vision-msgs \
        python3-colcon-common-extensions cmake \
        python3-opencv python3-numpy python3-pil python3-pil.imagetk \
        python3-tk python3-xlib fonts-noto-cjk usbutils v4l-utils iproute2
    # camera.launch.py의 Orbbec 드라이버(libuvc)가 일반 사용자로 USB 장치를 열 수 있게 한다.
    ipc_orbbec_rule=/opt/ros/jazzy/share/orbbec_camera/udev/99-obsensor-libusb.rules
    if [[ -f "$ipc_orbbec_rule" ]] && ! cmp -s "$ipc_orbbec_rule" /etc/udev/rules.d/99-obsensor-libusb.rules; then
        sudo cp "$ipc_orbbec_rule" /etc/udev/rules.d/
        sudo udevadm control --reload-rules && sudo udevadm trigger
        echo "Orbbec 카메라 USB 권한을 등록했습니다. 카메라를 다시 꽂으세요."
    fi
    if ! id -nG | tr ' ' '\n' | grep -qx video; then
        sudo usermod -aG video "$(id -un)"
        echo "카메라 권한을 추가했습니다. 설치 후 로그아웃하고 다시 로그인하세요."
    fi
fi

# 기존 설정은 보관하고 IPC가 연결할 Jetson 주소만 변경한다.
/usr/bin/python3 - "$ipc_peer" <<'PY'
from datetime import datetime
import json, shutil, sys
from pathlib import Path
path = Path('config/ipc_vlm.json')
settings = json.loads(path.read_text())
if settings['network']['ipc_peer'] != sys.argv[1]:
    backup = Path('.cache/ipc_setup') / ('config_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.json')
    shutil.copyfile(path, backup)
    settings['network']['ipc_peer'] = sys.argv[1]
    path.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + '\n')
PY
source /opt/ros/jazzy/setup.bash
colcon --log-base .cache/ros2_build_log build \
    --base-paths . --packages-select vlm_bridge \
    --build-base .cache/ros2_build --install-base ros2_install \
    --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3

if "$ipc_register_shell"; then
    /usr/bin/python3 - "$ipc_setup_root" "$ipc_env_script" <<'PY'
from datetime import datetime
from pathlib import Path
import shlex, shutil, sys
root = Path(sys.argv[1])
env_script = Path(sys.argv[2])
rc = Path.home() / '.bashrc'
text = rc.read_text() if rc.exists() else ''
start, end = '# BEGIN VLM IPC ENV', '# END VLM IPC ENV'
block = start + '\nsource ' + shlex.quote(str(env_script)) + '\n' + end
if start in text:
    a, b = text.index(start), text.index(end) + len(end)
    updated = text[:a] + block + text[b:]
else:
    updated = text.rstrip() + '\n\n' + block + '\n'
if updated != text:
    if rc.exists():
        backup = root / '.cache/ipc_setup' / ('bashrc_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        shutil.copyfile(rc, backup)
    rc.write_text(updated)
PY
fi
echo
echo "IPC 준비 완료: $ipc_setup_root"
echo "Jetson의 config/ipc_vlm.json에서 network.jetson_peer를 이 IPC의 IP로 변경하세요."
echo "amr_detection과 함께(기본): camera.launch.py → amr_vision → ros2 launch vlm_bridge ipc.launch.py (IPC_이식_가이드.txt 참고)"
echo "화면 없이 실행:              ros2 launch vlm_bridge ipc.launch.py headless:=true"
echo "VLM만(카메라 직접 열기):     ros2 launch vlm_bridge ipc.launch.py camera_source:=v4l2 depth_enable:=false detections_enable:=false"
