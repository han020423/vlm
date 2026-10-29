#!/usr/bin/env bash
# Jetson 데스크톱에서 실행해 영상 창과 현재 터미널의 출력이 함께 보이게 한다.
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
export PYTHONUNBUFFERED=1
# 시스템 OpenCV의 NumPy 1 ABI 충돌을 피하는 영상 전용 패키지를 우선한다.
if [[ -d "$TASK_ROOT/.cache/video/python" ]]; then
    export PYTHONPATH="$TASK_ROOT/.cache/video/python${PYTHONPATH:+:$PYTHONPATH}"
fi
export HF_HOME="${HF_HOME:-$TASK_ROOT/models/huggingface_speed14}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$TASK_ROOT/.cache/cuda_speed14}"
if [[ ! -x "$TASK_ROOT/.venv-edgellm/bin/python" ]]; then
    echo "Edge-LLM 가상환경이 없습니다: $TASK_ROOT/.venv-edgellm" >&2
    exit 1
fi
exec "$TASK_ROOT/.venv-edgellm/bin/python" scripts/run_video_vlm.py "$@"
