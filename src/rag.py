"""소규모 이미지 참고 DB. 검색 입력은 벡터만 받으며 정답 종류를 사용하지 않는다."""
import hashlib
import json
from pathlib import Path

import numpy as np


def unit_vectors(vectors):
    """입력 크기에 영향을 받지 않는 코사인 검색을 위해 벡터를 정규화한다."""
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim not in (1, 2) or not np.isfinite(values).all():
        raise ValueError('Embeddings must be finite vectors or matrices')
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError('Zero embeddings cannot be searched')
    return values / norms


class ReferenceIndex:
    """한 번 읽은 DB를 재사용하여 유사도 순으로 이미지·설명·종류 ID를 반환한다."""

    def __init__(self, directory, encoder_identity=None):
        self.directory = Path(directory).resolve()
        self.metadata = json.loads((self.directory / 'index.json').read_text(encoding='utf-8'))
        if encoder_identity is not None and self.metadata['encoder_identity'] != encoder_identity:
            raise ValueError('Query encoder differs from the reference encoder')
        vector_file = self.directory / self.metadata['embedding_file']
        if hashlib.sha256(vector_file.read_bytes()).hexdigest() != self.metadata['embedding_sha256']:
            raise ValueError('Index embedding file hash mismatch')
        self.vectors = np.load(vector_file, allow_pickle=False)
        self.records = self.metadata['references']
        if self.vectors.dtype != np.float32 or self.vectors.shape != (len(self.records), self.metadata['dimension']):
            raise ValueError('Embedding shape/dtype does not match reference metadata')
        if not np.isfinite(self.vectors).all() or not np.allclose(np.linalg.norm(self.vectors, axis=1), 1, atol=1e-5):
            raise ValueError('Reference embeddings must be finite unit vectors')
        if len({r['reference_id'] for r in self.records}) != len(self.records):
            raise ValueError('Reference IDs must be unique')
        for r in self.records:
            for path_key, hash_key in [('image_file', 'image_sha256'), ('original_file', 'original_sha256')]:
                if hashlib.sha256((self.directory / r[path_key]).read_bytes()).hexdigest() != r[hash_key]:
                    raise ValueError(f'Reference asset hash mismatch: {r["reference_id"]}')
        # WSL 마운트 경로 확인이 매 호출의 지연에 들어가지 않도록 로딩 때 준비한다.
        self.image_paths = {r['reference_id']: str(self.directory / r['image_file']) for r in self.records}

    def search(self, embedding, top_k=3):
        """전체 참고 사진을 코사인 유사도로 정렬한다. 점수는 확률이 아니다."""
        if type(top_k) is not int or not 1 <= top_k <= len(self.records):
            raise ValueError('top_k must be between one and the reference count')
        vector = unit_vectors(embedding)
        if vector.shape != (self.vectors.shape[1],):
            raise ValueError('Query dimension differs from reference vectors')
        scores = self.vectors @ vector
        order = np.argsort(-scores, kind='stable')[:top_k]
        return [{**self.records[int(i)], 'rank': rank + 1, 'cosine_similarity': float(scores[i])}
                for rank, i in enumerate(order)]

    def reference_payload(self, matches):
        """후속 VLM 입력용 참고 자료를 준비한다. 테스트 정답은 포함하지 않는다."""
        return [{'reference_id': r['reference_id'], 'object_id': r['object_id'],
                 'class_name': r['class_name'], 'description': r['description'],
                 'image_path': self.image_paths[r['reference_id']],
                 'cosine_similarity': r['cosine_similarity']} for r in matches]
