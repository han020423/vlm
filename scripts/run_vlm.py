"""Qwen 또는 SmolVLM으로 단일 이미지를 추론하는 실행 파일."""

import sys
from pathlib import Path


# scripts 폴더에서 직접 실행해도 기존 src 모듈을 찾을 수 있도록 프로젝트 루트를 추가한다.
PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.inference import main  # noqa: E402


if __name__ == "__main__":
    main()
