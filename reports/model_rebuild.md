# 모델 재생성 (Git 제외 폴더)

`models/`(약 9.7GB)와 `tools/TensorRT-Edge-LLM/`은 Git에 올리지 않는다. 새 PC·젯슨에서는 아래 순서로 다시 만든다.
각 폴더의 `source_record.json`·`quantization_record.json`·`model_lock.json`에 원본 리비전과 SHA-256이 있으므로, 기존 PC 폴더가 남아 있으면 그 기록과 대조한다.
**AWQ 재양자화 결과는 원본과 바이트 단위로 같다고 보장하지 않는다.** 해시가 다르면 기존 결과와 같은 조건으로 재검증한 뒤 사용한다. 가능하면 기존 AWQ 폴더를 별도 백업에서 복원하는 것을 우선한다.

| 폴더 | 원본·리비전 | 만드는 곳 | 용도 |
| --- | --- | --- | --- |
| `tools/TensorRT-Edge-LLM/` | NVIDIA/TensorRT-Edge-LLM `v0.11.0` / `95515c2f87fba8982db5a519f9022277667b3cc9` | PC WSL | AWQ 변환 SDK |
| `models/qwen3vl2b_source_89644892/` | `Qwen/Qwen3-VL-2B-Instruct` / `89644892e4d85e24eaac8bacfd4f463576704203` | PC WSL | AWQ 변환 원본 |
| `models/qwen3vl2b_int4_awq_128/` | 위 원본 → W4A16 AWQ, MMMU validation 128장 보정 | PC WSL → 젯슨 복사 | **현재 기본 VLM** (`config/ipc_vlm.json`) |
| `models/edgellm/` | 위 체크포인트로 자동 빌드 | 젯슨 첫 실행 | TensorRT Edge-LLM 엔진 캐시 |
| `models/huggingface/` | FP16 원본 자동 다운로드 | 젯슨 첫 실행 | `--checkpoint` 없이 FP16 실행 시 |
| `models/qwen35_08b_source_2fc06364/` | `Qwen/Qwen3.5-0.8B` / `2fc06364715b967f1860aea9cf38778875588b17` | PC WSL | 소형 모델 시험 원본 |
| `models/qwen35_08b_int4_awq_128_512/` | 위 원본 → W4A16 AWQ, 보정 이미지 긴 변 512px | PC WSL → 젯슨 복사 | 소형 모델 시험 |
| `models/mobileclip2_s0/` | `apple/MobileCLIP2-S0` / `3136ea51c8ed56b9f9abfab04cb816735aaad6cb` | PC WSL | RAG 이미지 임베딩 |
| `models/mobileclip2_s0_onnx_20261013_v3/` | 위 가중치 → ONNX opset 17, 1×3×256×256 | PC WSL | 젯슨 TensorRT 입력 |
| `models/mobileclip2_s0_trt_20261013/` | 위 ONNX → TensorRT | 젯슨 | RAG 임베딩 엔진 (PC에는 검증 기록만) |
| `models/dinov2_small/` | `facebook/dinov2-small` / `ed25f3a31f01632728cabb09d1542f84ab7b0056` | PC WSL | 등록 물체 임베딩 PoC |
| `models/embedding_poc/` | 위 두 임베딩 모델 → OpenVINO IR | PC WSL | 등록 물체 PoC (`evaluation/registry_poc/`) |

`models/mobileclip2_s0_onnx_20261013/`·`_v2/`는 실패한 초기 내보내기 빈 폴더이고, `models/edgellm_rag_20261013/`은 RAG 다중 이미지 비교용으로 분리한 젯슨 엔진 캐시다. 재생성하지 않아도 된다.

## 1. PC 변환 환경 (WSL Ubuntu-22.04, 처음 한 번)

```bash
cd /mnt/c/Users/RND-001/prj/vlm
sudo apt update
sudo apt install -y python3-venv build-essential python3-dev
git clone --depth 1 --branch v0.11.0 https://github.com/NVIDIA/TensorRT-Edge-LLM.git tools/TensorRT-Edge-LLM
git -C tools/TensorRT-Edge-LLM rev-parse HEAD   # 95515c2f87fba8982db5a519f9022277667b3cc9 확인
python3 -m venv .venv-awq-host
.venv-awq-host/bin/python -m pip install --upgrade pip
.venv-awq-host/bin/python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
.venv-awq-host/bin/python -m pip install -e 'tools/TensorRT-Edge-LLM[tools]'
.venv-awq-host/bin/python -m pip check
```

기록된 변환 환경은 RTX 5070 Ti 16GB, PyTorch 2.13.0+cu130, ModelOpt 0.45.0, Transformers 5.14.1이다.
첫 변환에서 Triton C 컴파일러 누락으로 실패하면 `build-essential` 설치 여부를 확인한다.

## 2. Qwen3-VL-2B INT4 AWQ (현재 기본)

```bash
cd /mnt/c/Users/RND-001/prj/vlm
export HF_HOME="$PWD/.cache/hf_awq"
export XDG_CACHE_HOME="$PWD/.cache/awq_host"
export CUDA_CACHE_PATH="$PWD/.cache/awq_host/cuda"
.venv-awq-host/bin/hf download Qwen/Qwen3-VL-2B-Instruct \
  --revision 89644892e4d85e24eaac8bacfd4f463576704203 \
  --local-dir models/qwen3vl2b_source_89644892
sha256sum models/qwen3vl2b_source_89644892/model.safetensors
# 7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0 확인
test ! -e models/qwen3vl2b_int4_awq_128 && \
.venv-awq-host/bin/python -u -m tensorrt_edgellm.scripts.quantize llm \
  --model_dir models/qwen3vl2b_source_89644892 \
  --output_dir models/qwen3vl2b_int4_awq_128 \
  --quantization int4_awq --dtype fp16 --device cuda \
  --image_dataset mmmu --num_samples 128
sha256sum models/qwen3vl2b_int4_awq_128/model.safetensors
# 기존 결과: b7cd727161c63e8a2b047e9e21647f33fb6ef8405ad46424bb0e73b198bb9989 (2,186,333,424 bytes)
```

변환은 약 9분 걸린다. 평가 이미지·정답은 보정에 사용하지 않는다.
결과 폴더를 젯슨 `/home/hana/Desktop/vlm/models/qwen3vl2b_int4_awq_128/`로 복사하고 젯슨에서도 SHA-256을 대조한다.
엔진 `models/edgellm/`은 젯슨에서 `scripts/test_edgellm.py --checkpoint models/qwen3vl2b_int4_awq_128 --precision int4_awq` 또는 IPC 실행을 처음 할 때 자동으로 빌드된다. 엔진 생성 시간은 추론 지연에 포함하지 않는다.

## 3. Qwen3.5-0.8B INT4 AWQ (소형 모델 시험)

```bash
cd /mnt/c/Users/RND-001/prj/vlm
.venv-awq-host/bin/hf download Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --local-dir models/qwen35_08b_source_2fc06364
sha256sum models/qwen35_08b_source_2fc06364/model.safetensors-00001-of-00001.safetensors
# 04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696 확인
.venv-awq-host/bin/python scripts/quantize_vlm_awq.py \
  --model-dir models/qwen35_08b_source_2fc06364 \
  --output-dir models/qwen35_08b_int4_awq_128_512 \
  --image-edge 512 --num-samples 128
# 기존 결과: d29d5f423612ab22daf04d3993f6a8ff12244882afe0276630b7885dea1d84f4 (1,496,005,032 bytes)
```

## 4. RAG·등록 물체 임베딩 모델

```bash
cd /mnt/c/Users/RND-001/prj/vlm
.venv-awq-host/bin/python -m pip install --target .cache/rag_host/python --no-deps -r requirements-rag-host.txt
export PYTHONPATH="$PWD/.cache/rag_host/python"
# MobileCLIP2-S0: 고정 리비전 다운로드와 해시 기록 (models/mobileclip2_s0/)
.venv-awq-host/bin/python scripts/prepare_rag_model.py
# ONNX 내보내기: 기존 폴더가 있으면 새 이름을 쓴다
.venv-awq-host/bin/python scripts/export_rag_encoder.py --output-dir models/mobileclip2_s0_onnx_20261013_v3
# DINOv2-S/14
.venv-awq-host/bin/hf download facebook/dinov2-small \
  --revision ed25f3a31f01632728cabb09d1542f84ab7b0056 \
  --include model.safetensors config.json preprocessor_config.json \
  --local-dir models/dinov2_small
```

MobileCLIP2 체크포인트 SHA-256은 `bc3bc861baa680df2f9e3dc1aa0acbe5a21af21032df385026dda70c33505aa6`, DINOv2 `model.safetensors`는 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`이다.
ONNX 폴더를 젯슨 같은 경로로 복사한 뒤 젯슨에서 `scripts/build_rag_trt.py --output-dir models/mobileclip2_s0_trt_20261013`로 TensorRT 엔진을 빌드한다.
OpenVINO IR(`models/embedding_poc/`)은 `evaluation/registry_poc/convert_mobileclip.py`(WSL `python3`, openvino 필요)와 `convert_dinov2.py`(transformers·openvino·torch가 있는 Python, 예: amr_detection `.venv`)로 만든다.
