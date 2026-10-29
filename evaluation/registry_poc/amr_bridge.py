"""amr_detection의 등록 물체 검색 코드(embedding.py, registry.py)를 수정 없이 불러온다.

PoC 기준값이 실제 노드와 같은 crop·전처리·유사도로 정해지도록 amr 원본 파일을 그대로 실행한다.
amr의 inference.py는 YOLO 의존성을 함께 불러오므로, 장치 이름 해석 함수만 같은 규칙으로 대신 제공한다.
영상 처리와 검색 계산에는 대체한 코드가 없다.
"""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import types

DEFAULT_SOURCE = Path(os.environ.get(
    'AMR_VISION_SOURCE',
    '/mnt/c/Users/RND-001/prj/amr_detection/artifacts/AMR_IPC_INT8_WBF_RAG/src/amr_vision/amr_vision'
    if os.name != 'nt' else
    r'C:\Users\RND-001\prj\amr_detection\artifacts\AMR_IPC_INT8_WBF_RAG\src\amr_vision\amr_vision'))


def resolve_openvino_device(requested, devices):
    """amr inference.resolve_openvino_device와 같은 허용값(CPU 또는 명시 GPU)만 받는다."""
    if requested in ('auto', 'cpu', 'intel:cpu'):
        target = 'CPU'
    elif requested in ('gpu', 'intel:gpu'):
        candidates = [d for d in devices if d == 'GPU' or d.startswith('GPU.')]
        if len(candidates) != 1:
            raise ValueError('OpenVINO GPU가 없거나 여러 개입니다.')
        target = candidates[0]
    elif requested.startswith('intel:gpu.') and requested[10:].isdecimal():
        target = 'GPU.' + requested[10:]
    else:
        raise ValueError('OpenVINO 장치는 intel:cpu 또는 intel:gpu.0 형식을 사용하세요.')
    if target not in devices:
        raise ValueError(f'요청한 OpenVINO {target}가 없습니다: {devices}')
    return requested, target


def load(source=DEFAULT_SOURCE):
    """amr 원본 embedding·registry 모듈과 각 파일 sha256을 돌려준다."""
    source = Path(source)
    package = types.ModuleType('amr_vision')
    package.__path__ = [str(source)]
    inference = types.ModuleType('amr_vision.inference')
    inference.resolve_openvino_device = resolve_openvino_device
    sys.modules.update({'amr_vision': package, 'amr_vision.inference': inference})
    modules, hashes = {}, {}
    for name in ('embedding', 'registry'):
        path = source / f'{name}.py'
        spec = importlib.util.spec_from_file_location(f'amr_vision.{name}', path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules[name] = module
        hashes[f'{name}.py'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return modules['embedding'], modules['registry'], hashes
