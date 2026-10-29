import json
import platform

import torch
import transformers
from PIL import Image


def main() -> None:
    cuda_available = torch.cuda.is_available()
    result = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "pillow": Image.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if cuda_available else None,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not cuda_available:
        raise SystemExit("CUDA GPU를 찾지 못했습니다.")


if __name__ == "__main__":
    main()

