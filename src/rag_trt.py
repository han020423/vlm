"""Jetson에서 PyTorch 없이 고정 크기 MobileCLIP 이미지 임베딩을 TensorRT로 계산한다."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import tensorrt as trt
from cuda.bindings import runtime as cu


def cuda_call(result):
    """CUDA 오류를 빈 검색 결과로 숨기지 않고 호출 지점에서 중단한다."""
    if result[0] != cu.cudaError_t.cudaSuccess:
        raise RuntimeError(f'CUDA call failed: {result[0]}')
    return result[1] if len(result) == 2 else result[1:]


def preprocess_rgb(image):
    """Torchvision의 Resize/CenterCrop/ToTensor와 같은 RGB 배열을 만든다."""
    image = image.convert('RGB')
    width, height = image.size
    if width <= height:
        resized = (256, int(height * 256 / width))
    else:
        resized = (int(width * 256 / height), 256)
    image = image.resize(resized, Image.Resampling.BILINEAR)
    left, top = int(round((resized[0] - 256) / 2)), int(round((resized[1] - 256) / 2))
    image = image.crop((left, top, left + 256, top + 256))
    return np.ascontiguousarray(np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / np.float32(255))


class TensorRTImageEncoder:
    """모델·버퍼를 한 번 준비하고 매 호출의 실제 인코더 연산과 전후처리를 측정한다."""
    def __init__(self, directory):
        directory = Path(directory)
        self.metadata = json.loads((directory / 'engine.json').read_text(encoding='utf-8'))
        plan = directory / 'engine.plan'
        data = plan.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.metadata['engine_sha256']:
            raise ValueError('TensorRT image encoder hash mismatch')
        self.identity = self.metadata['encoder_identity']
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(data)
        if self.engine is None:
            raise RuntimeError('Could not deserialize image encoder')
        self.context = self.engine.create_execution_context()
        if tuple(self.engine.get_tensor_shape('image')) != (1, 3, 256, 256):
            raise ValueError('Unexpected TensorRT input dimensions')
        if trt.nptype(self.engine.get_tensor_dtype('image')) != np.float32 or trt.nptype(self.engine.get_tensor_dtype('embedding')) != np.float32:
            raise ValueError('Expected float32 external input/output')
        cuda_call(cu.cudaSetDevice(0))
        self.stream = cuda_call(cu.cudaStreamCreate())
        self.input_ptr = cuda_call(cu.cudaMalloc(3 * 256 * 256 * 4))
        self.output_ptr = cuda_call(cu.cudaMalloc(512 * 4))
        self.context.set_tensor_address('image', self.input_ptr)
        self.context.set_tensor_address('embedding', self.output_ptr)
        self.closed = False

    def encode_tensor(self, tensor):
        """저장한 기준 입력과 실제 사진에 같은 고정 형상 GPU 경로를 적용한다."""
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        if tensor.shape != (1, 3, 256, 256):
            raise ValueError('Unexpected image tensor shape')
        output = np.empty((1, 512), dtype=np.float32)
        cuda_call(cu.cudaMemcpyAsync(self.input_ptr, tensor.ctypes.data, tensor.nbytes,
                                    cu.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
        if not self.context.execute_async_v3(self.stream):
            raise RuntimeError('TensorRT image encoder execution failed')
        cuda_call(cu.cudaMemcpyAsync(output.ctypes.data, self.output_ptr, output.nbytes,
                                    cu.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))
        cuda_call(cu.cudaStreamSynchronize(self.stream))
        vector = output[0]
        if not np.isfinite(vector).all() or np.linalg.norm(vector) <= 1e-12:
            raise RuntimeError('Invalid image embedding')
        return vector / np.linalg.norm(vector)

    def encode(self, path):
        started = time.perf_counter()
        with Image.open(path) as image:
            image = image.convert('RGB')
            size = list(image.size)
        read_end = time.perf_counter()
        tensor = preprocess_rgb(image)
        prep_end = time.perf_counter()
        vector = self.encode_tensor(tensor)
        end = time.perf_counter()
        return vector, {'image_read_ms': (read_end - started) * 1000,
                        'preprocess_ms': (prep_end - read_end) * 1000,
                        'trt_transfer_encode_normalize_ms': (end - prep_end) * 1000,
                        'encode_total_ms': (end - started) * 1000, 'input_image_size': size}

    def close(self):
        if not self.closed:
            cuda_call(cu.cudaFree(self.input_ptr))
            cuda_call(cu.cudaFree(self.output_ptr))
            cuda_call(cu.cudaStreamDestroy(self.stream))
            self.closed = True
