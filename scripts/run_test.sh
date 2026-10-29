#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"
export HF_HOME="${PROJECT_DIR}/models/huggingface"

exec .venv/bin/python src/inference.py \
  --image samples/demo.jpeg \
  "$@"
