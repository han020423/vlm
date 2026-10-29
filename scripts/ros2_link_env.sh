#!/usr/bin/env bash
# Source only in a ROS terminal. The VLM virtual environment is not modified.
if [[ -z "${VLM_ROS_PEER:-}" ]]; then
    echo 'Set VLM_ROS_PEER to the other device IPv4 address before sourcing.' >&2
    return 1
fi
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID="${VLM_ROS_DOMAIN_ID:-61}"
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_STATIC_PEERS="$VLM_ROS_PEER"
unset ROS_LOCALHOST_ONLY
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$task_root/.cache/ros2_link"
export FASTRTPS_DEFAULT_PROFILES_FILE="$task_root/.cache/ros2_link/fastdds_ethernet.xml"
export FASTDDS_DEFAULT_PROFILES_FILE="$FASTRTPS_DEFAULT_PROFILES_FILE"
/usr/bin/python3 - "$VLM_ROS_PEER" "$FASTRTPS_DEFAULT_PROFILES_FILE" "${VLM_ROS_LOCAL_IP:-}" <<'PY'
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
print(f'ROS Jazzy domain={os.environ["ROS_DOMAIN_ID"]} Fast DDS UDPv4 interface={address} peer={peer}')
PY
unset task_root
