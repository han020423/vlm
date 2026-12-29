#!/usr/bin/env bash
# WSL 터미널에서도 실행 프로그램과 같은 ROS domain/DDS 설정을 사용한다.
vlm_terminal_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# 도메인(12/29): 이미 VLM_ROS_DOMAIN_ID가 있으면 그것(AI 묶음 실행이 AMR-01 31 등으로 넘김), 없으면 설정 network.domain_id(61)
read -r VLM_ROS_PEER vlm_config_domain < <(
    /usr/bin/python3 - "$vlm_terminal_root/config/ipc_vlm.json" <<'PY'
import json, sys
network = json.load(open(sys.argv[1]))['network']
print(network['ipc_peer'], network['domain_id'])
PY
)
VLM_ROS_DOMAIN_ID="${VLM_ROS_DOMAIN_ID:-$vlm_config_domain}"
unset vlm_config_domain
export VLM_ROS_PEER VLM_ROS_DOMAIN_ID
source "$vlm_terminal_root/scripts/ros2_link_env.sh" >/dev/null || return
if [[ -f "$vlm_terminal_root/ros2_install/setup.bash" ]]; then
    source "$vlm_terminal_root/ros2_install/setup.bash"
fi

# WSL mirrored 환경에서는 비어 있는 localhost 포트 연결이 즉시 거부되지
# 않아 CLI의 자동 시작 전 확인이 멈춘다. 기본 ROS 데몬을 먼저 준비한다.
# 명령을 alias/function으로 바꾸거나 ROS 설치 파일을 수정하지 않는다.
vlm_cli_port=$((11511 + ROS_DOMAIN_ID))
if ! ss -H -ltn "sport = :$vlm_cli_port" | grep -q .; then
    (nohup /opt/ros/jazzy/bin/_ros2_daemon \
        --rmw-implementation "$RMW_IMPLEMENTATION" \
        --ros-domain-id "$ROS_DOMAIN_ID" --timeout 2147483647 \
        >"$vlm_terminal_root/.cache/ros2_link/cli_daemon.log" 2>&1 </dev/null &)
    # 새 터미널의 첫 명령보다 서버 소켓이 먼저 준비되도록 잠깐 확인한다.
    for vlm_cli_attempt in {1..40}; do
        ss -H -ltn "sport = :$vlm_cli_port" | grep -q . && break
        sleep 0.05
    done
fi
unset vlm_terminal_root vlm_cli_port vlm_cli_attempt
