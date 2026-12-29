#!/usr/bin/env bash
# 실제 Ubuntu IPC의 일반 터미널에 앱과 같은 ROS 통신 설정을 적용한다.
vlm_ipc_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Git 저장소에서는 이 파일이 packaging/ipc/scripts에 있으므로 저장소 루트를 쓴다.
[[ -f "$vlm_ipc_root/config/ipc_vlm.json" ]] || vlm_ipc_root="$(cd -- "$vlm_ipc_root/../.." && pwd)"
# 도메인(12/29): 이미 VLM_ROS_DOMAIN_ID가 있으면 그것(AI 묶음 실행이 AMR-01 31 등으로 넘김), 없으면 설정 network.domain_id(61)
read -r VLM_ROS_PEER vlm_config_domain < <(
    /usr/bin/python3 - "$vlm_ipc_root/config/ipc_vlm.json" <<'PY'
import json, sys
network = json.load(open(sys.argv[1]))['network']
print(network['ipc_peer'], network['domain_id'])
PY
)
VLM_ROS_DOMAIN_ID="${VLM_ROS_DOMAIN_ID:-$vlm_config_domain}"
unset vlm_config_domain
export VLM_ROS_PEER VLM_ROS_DOMAIN_ID
source "$vlm_ipc_root/scripts/ros2_link_env.sh" >/dev/null || return
source "$vlm_ipc_root/ros2_install/setup.bash"
unset vlm_ipc_root
