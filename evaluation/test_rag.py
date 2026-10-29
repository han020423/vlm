"""벡터 크기 불변성·동점 순서·파일 손상·인코더 불일치에 대한 검색 계약 검증."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.rag import ReferenceIndex


class ReferenceIndexTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.identity = {'model': 'fixture'}
        np.save(self.directory / 'embeddings.npy', np.array([[1, 0], [0.8, 0.6], [0, 1], [1, 0]], dtype=np.float32))
        asset = self.directory / 'photo.png'
        asset.write_bytes(b'asset-integrity-fixture')
        digest = hashlib.sha256(asset.read_bytes()).hexdigest()
        self.metadata = {'dimension': 2, 'embedding_file': 'embeddings.npy',
                         'embedding_sha256': hashlib.sha256((self.directory / 'embeddings.npy').read_bytes()).hexdigest(),
                         'encoder_identity': self.identity,
                         'references': [{'reference_id': f'R{i+1:02}', 'object_id': f'OBJ-{i}',
                                         'class_name': str(i), 'description': 'reference description',
                                         'image_file': 'photo.png', 'image_sha256': digest,
                                         'original_file': 'photo.png', 'original_sha256': digest} for i in range(4)]}
        (self.directory / 'index.json').write_text(json.dumps(self.metadata), encoding='utf-8')
        self.index = ReferenceIndex(self.directory, self.identity)

    def test_cosine_is_scale_invariant_and_equal_scores_have_stable_order(self):
        small = self.index.search(np.array([0.1, 0]), 4)
        large = self.index.search(np.array([100, 0]), 4)
        self.assertEqual(small, large)
        self.assertEqual([r['reference_id'] for r in small], ['R01', 'R04', 'R02', 'R03'])
        np.testing.assert_allclose([r['cosine_similarity'] for r in small], [1, 1, 0.8, 0], atol=1e-7)

    def test_invalid_vectors_and_top_k_fail(self):
        for vector in ([0, 0], [np.nan, 1], [np.inf, 1], [1, 0, 0], [[1, 0]]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                self.index.search(vector)
        for count in (0, 5, True, 1.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.index.search([1, 0], count)

    def test_mismatched_encoder_fails_before_retrieval(self):
        with self.assertRaisesRegex(ValueError, 'encoder'):
            ReferenceIndex(self.directory, {'model': 'different'})

    def test_corrupted_vectors_or_assets_are_rejected(self):
        with (self.directory / 'embeddings.npy').open('ab') as stream:
            stream.write(b'tampered')
        with self.assertRaisesRegex(ValueError, 'hash'):
            ReferenceIndex(self.directory)
        # 벡터 손상과 사진 손상이 각각 검사되는지 확인하기 위해 벡터만 복구한다.
        np.save(self.directory / 'embeddings.npy', self.index.vectors)
        self.metadata['embedding_sha256'] = hashlib.sha256((self.directory / 'embeddings.npy').read_bytes()).hexdigest()
        (self.directory / 'index.json').write_text(json.dumps(self.metadata), encoding='utf-8')
        (self.directory / 'photo.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'asset hash'):
            ReferenceIndex(self.directory)

    def test_reference_payload_has_no_query_answers(self):
        payload = self.index.reference_payload(self.index.search([1, 0], 1))[0]
        self.assertEqual(set(payload), {'reference_id', 'object_id', 'class_name', 'description', 'image_path', 'cosine_similarity'})
        self.assertTrue(Path(payload['image_path']).is_absolute())
        self.assertEqual(Path(payload['image_path']).read_bytes(), b'asset-integrity-fixture')


if __name__ == '__main__':
    unittest.main()
