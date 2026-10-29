#!/usr/bin/env bash
# 같은 진입점과 설정을 WSL Ubuntu와 실제 Ubuntu IPC에서 사용한다.
set -eo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
role="${1:-}"
if [[ "$role" != ipc && "$role" != jetson ]]; then
    echo '사용법: bash scripts/run_ipc_vlm.sh ipc|jetson [--peer IP] [--config FILE] [기타 옵션]' >&2
    exit 2
fi
shift
args=("$@")
config="$TASK_ROOT/config/ipc_vlm.json"
peer="${VLM_ROS_PEER:-}"
for ((i=0; i<${#args[@]}; i++)); do
    if [[ "${args[i]}" == --config ]]; then config="${args[i+1]:-}"; fi
    if [[ "${args[i]}" == --peer ]]; then peer="${args[i+1]:-}"; fi
done
read -r default_peer default_domain < <(/usr/bin/python3 - "$config" "$role" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))['network']
print(c[sys.argv[2] + '_peer'], c['domain_id'])
PY
)
export VLM_ROS_PEER="${peer:-$default_peer}"
export VLM_ROS_DOMAIN_ID="${VLM_ROS_DOMAIN_ID:-$default_domain}"
source "$TASK_ROOT/scripts/ros2_link_env.sh"
export PYTHONUNBUFFERED=1
# 중복 실행 잠금은 Python 진입점에서 처리해 ros2 launch와 공유한다.
exec /usr/bin/python3 "$TASK_ROOT/scripts/${role}_vlm.py" "${args[@]}"
