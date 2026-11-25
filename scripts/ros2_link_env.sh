#!/usr/bin/env bash
# Source only in a ROS terminal. The VLM virtual environment is not modified.
if [[ -z "${VLM_ROS_PEER:-}" ]]; then
    echo 'Set VLM_ROS_PEER to the other device IPv4 address before sourcing.' >&2
    return 1
fi
# VLM_RMW selects the DDS: fastrtps (default) or cyclonedds. Every node on the link must use the same one.
case "${VLM_RMW:-fastrtps}" in
    fastrtps|cyclonedds) ;;
    *) echo "VLM_RMW must be fastrtps or cyclonedds: $VLM_RMW" >&2; return 1 ;;
esac
# Fast DDS address limit (interfaceWhiteList): off by default on the IPC, because it blocked both directions with CycloneDDS nodes
# on the same PC. VLM_DDS_WHITELIST=true restores it. A Jetson always keeps it.
case "${VLM_DDS_WHITELIST:-false}" in
    true|false) ;;
    *) echo "VLM_DDS_WHITELIST must be true or false: $VLM_DDS_WHITELIST" >&2; return 1 ;;
esac
source /opt/ros/jazzy/setup.bash
if [[ "${VLM_RMW:-fastrtps}" == cyclonedds ]]; then
    if ! /usr/bin/python3 -c "from ament_index_python.packages import get_package_prefix as g; g('rmw_cyclonedds_cpp')" 2>/dev/null; then
        echo 'VLM_RMW=cyclonedds needs: sudo apt install ros-jazzy-rmw-cyclonedds-cpp' >&2
        return 1
    fi
fi
export ROS_DOMAIN_ID="${VLM_ROS_DOMAIN_ID:-61}"
export RMW_IMPLEMENTATION="rmw_${VLM_RMW:-fastrtps}_cpp"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_STATIC_PEERS="$VLM_ROS_PEER"
unset ROS_LOCALHOST_ONLY
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$task_root/.cache/ros2_link"
if [[ "$RMW_IMPLEMENTATION" == rmw_cyclonedds_cpp ]]; then
    /usr/bin/python3 "$task_root/scripts/cyclonedds_config.py" "$VLM_ROS_PEER" "$task_root/.cache/ros2_link/cyclonedds_ethernet.xml" \
        ${VLM_ROS_LOCAL_IP:+"$VLM_ROS_LOCAL_IP"} || { unset task_root; return 1; }
    export CYCLONEDDS_URI="file://$task_root/.cache/ros2_link/cyclonedds_ethernet.xml"
    unset task_root
    return 0
fi
export FASTRTPS_DEFAULT_PROFILES_FILE="$task_root/.cache/ros2_link/fastdds_ethernet.xml"
export FASTDDS_DEFAULT_PROFILES_FILE="$FASTRTPS_DEFAULT_PROFILES_FILE"
task_whitelist="${VLM_DDS_WHITELIST:-false}"
if [[ -f /etc/nv_tegra_release ]] || compgen -G '/var/lib/dpkg/info/nvidia-l4t-core*.list' >/dev/null \
        || grep -qai jetson /proc/device-tree/model 2>/dev/null; then
    task_whitelist=true
fi
/usr/bin/python3 - "$VLM_ROS_PEER" "$FASTRTPS_DEFAULT_PROFILES_FILE" "${VLM_ROS_LOCAL_IP:-}" "$task_whitelist" <<'PY'
import ipaddress, os, pathlib, subprocess, sys, xml.etree.ElementTree as E
peer = str(ipaddress.IPv4Address(sys.argv[1]))
if sys.argv[3]:
    address = str(ipaddress.IPv4Address(sys.argv[3]))
else:
    route = subprocess.check_output(['ip', '-4', 'route', 'get', peer], text=True).split()
    address = str(ipaddress.IPv4Address(route[route.index('src') + 1]))
ns = 'http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles'
E.register_namespace('', ns)
root = E.Element('{'+ns+'}profiles')
def child(parent, name, text=None, **attrs):
    item = E.SubElement(parent, '{'+ns+'}'+name, attrs)
    item.text = text
    return item
transports = child(root, 'transport_descriptors')
transport = child(transports, 'transport_descriptor')
child(transport, 'transport_id', 'vlm_ethernet_udp')
child(transport, 'type', 'UDPv4')
if sys.argv[4] == 'true':
    white = child(transport, 'interfaceWhiteList')
    child(white, 'address', address)
    # Same-host camera/detection nodes use localhost discovery and shared memory, as in vlm.launch.py.
    child(white, 'address', '127.0.0.1')
shm = child(transports, 'transport_descriptor')
child(shm, 'transport_id', 'vlm_local_shm')
child(shm, 'type', 'SHM')
# The default 512KB segment cannot carry one 640x480 RGB frame (about 0.9MB).
child(shm, 'segment_size', '16777216')
participant = child(root, 'participant', profile_name='vlm_ethernet', is_default_profile='true')
rtps = child(participant, 'rtps')
users = child(rtps, 'userTransports')
child(users, 'transport_id', 'vlm_local_shm')
child(users, 'transport_id', 'vlm_ethernet_udp')
child(rtps, 'useBuiltinTransports', 'false')
E.indent(root)
E.ElementTree(root).write(sys.argv[2], encoding='utf-8', xml_declaration=True)
print(f'ROS Jazzy domain={os.environ["ROS_DOMAIN_ID"]} Fast DDS UDPv4 interface={address if sys.argv[4] == "true" else "all"} peer={peer}')
PY
unset task_root task_whitelist
