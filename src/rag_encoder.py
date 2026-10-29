"""공식 전처리와 MobileCLIP2-S0 이미지 인코더만 사용하는 PyTorch 검색 경로."""
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
from PIL import Image
import open_clip
import torch
from timm.utils import reparameterize_model


class MobileCLIPImageEncoder:
    """고정 가중치로 참고·입력 이미지에 동일한 512차원 임베딩을 적용한다."""
    def __init__(self, model_directory, device='cuda'):
        started = time.perf_counter()
        model_directory = Path(model_directory)
        lock = json.loads((model_directory / 'model_lock.json').read_text(encoding='utf-8'))
        checkpoint = model_directory / lock['checkpoint_file']
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != lock['checkpoint_sha256']:
            raise ValueError('Checkpoint hash differs from locked official checkpoint')
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but not available')
        # 후속 FP16/TensorRT 비교의 기준을 보존하도록 TF32와 자동 혼합 정밀도를 끈다.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        model, _, self.preprocess = open_clip.create_model_and_transforms(
            lock['model_name'], pretrained=str(checkpoint), precision='fp32',
            image_mean=(0, 0, 0), image_std=(1, 1, 1),
            image_interpolation='bilinear', image_resize_mode='shortest')
        model.eval()
        self.visual = model.visual.to(self.device).eval()
        del model  # 이미지 검색에 불필요한 텍스트 인코더를 메모리에 유지하지 않는다.
        self.parameters_before_reparameterization = sum(p.numel() for p in self.visual.parameters())
        probe = torch.linspace(0, 1, 3 * 256 * 256, device=self.device).reshape(1, 3, 256, 256)
        with torch.inference_mode():
            before = self.visual(probe).float()
        # 새 가중치는 일반 tensor로 만들어 ONNX exporter의 버전 추적도 가능하게 한다.
        self.visual = reparameterize_model(self.visual, inplace=True).eval()
        with torch.inference_mode():
            after = self.visual(probe).float()
        max_delta = float((before - after).abs().max().cpu())
        cosine = float(torch.nn.functional.cosine_similarity(before, after).cpu()[0])
        if not torch.allclose(before, after, rtol=1e-4, atol=1e-4) or cosine < 0.99999:
            raise ValueError('Reparameterized encoder changed probe output beyond tolerance')
        self.reparameterization_check = {'max_absolute_difference': max_delta, 'cosine': cosine,
                                         'passed': True, 'probe': 'deterministic 256x256 RGB ramp'}
        self.identity = {'model_name': lock['model_name'], 'repository': lock['repository'],
                         'revision': lock['revision'], 'checkpoint_sha256': lock['checkpoint_sha256'],
                         'open_clip_torch': importlib.metadata.version('open_clip_torch'),
                         'timm': importlib.metadata.version('timm'),
                         'preprocess': str(self.preprocess), 'precision': 'fp32',
                         'reparameterized': True, 'embedding_normalization': 'L2', 'dimension': 512}
        self.environment = {'python': platform.python_version(), 'platform': platform.platform(),
                            'torch': torch.__version__, 'numpy': np.__version__,
                            'torchvision': importlib.metadata.version('torchvision'),
                            'pillow': importlib.metadata.version('pillow'),
                            'device': str(self.device), 'cuda_runtime': torch.version.cuda,
                            'gpu': torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else None,
                            'batch_size': 1, 'tf32': False, 'autocast': False,
                            'reparameterization_check': self.reparameterization_check,
                            'image_encoder_parameters_before_reparameterization': self.parameters_before_reparameterization,
                            'image_encoder_parameters_after_reparameterization': sum(p.numel() for p in self.visual.parameters())}
        self.synchronize()
        self.load_latency_ms = (time.perf_counter() - started) * 1000

    def synchronize(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def encode(self, path):
        """매 호출에서 사진을 읽고 임베딩을 계산한다. 같은 사진도 벡터 캐시를 쓰지 않는다."""
        self.synchronize()
        started = time.perf_counter()
        with Image.open(path) as image:
            image = image.convert('RGB')
            original_size = list(image.size)
        read_end = time.perf_counter()
        tensor = self.preprocess(image).unsqueeze(0)
        prep_end = time.perf_counter()
        tensor = tensor.to(self.device)
        self.synchronize()
        transfer_end = time.perf_counter()
        with torch.inference_mode():
            vector = self.visual(tensor).float()
            vector = torch.nn.functional.normalize(vector, dim=-1)
            vector = vector[0].cpu().numpy().astype(np.float32, copy=False)
        self.synchronize()
        end = time.perf_counter()
        return vector, {'image_read_ms': (read_end - started) * 1000,
                        'preprocess_ms': (prep_end - read_end) * 1000,
                        'host_to_device_ms': (transfer_end - prep_end) * 1000,
                        'encoder_normalize_to_cpu_ms': (end - transfer_end) * 1000,
                        'encode_total_ms': (end - started) * 1000,
                        'input_image_size': original_size, 'tensor_shape': list(tensor.shape)}
