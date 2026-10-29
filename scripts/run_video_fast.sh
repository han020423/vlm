#!/usr/bin/env bash
# 전체 프레임의 긴 변512px를 사람·장비·경로가 공유한다. 경로에만 검증한 작은 출력 보정을 적용한다.
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$TASK_ROOT/scripts/run_video_vlm.sh" --state-mode separate --path-mode path512_v2 \
    --preprocess opencv_area --transport shared_memory --image-edge 512 "$@"
