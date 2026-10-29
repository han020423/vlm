#!/usr/bin/env bash
# 실제 Ubuntu IPC의 일반 터미널에 앱과 같은 ROS 통신 설정을 적용한다.
vlm_ipc_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
read -r VLM_ROS_PEER VLM_ROS_DOMAIN_ID < <(
    /usr/bin/python3 - "$vlm_ipc_root/config/ipc_vlm.json" <<'PY'
import json, sys
network = json.load(open(sys.argv[1]))['network']
print(network['ipc_peer'], network['domain_id'])
PY
)
export VLM_ROS_PEER VLM_ROS_DOMAIN_ID
source "$vlm_ipc_root/scripts/ros2_link_env.sh" >/dev/null || return
source "$vlm_ipc_root/ros2_install/setup.bash"
unset vlm_ipc_root
