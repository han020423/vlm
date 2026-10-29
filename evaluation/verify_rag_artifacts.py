"""저장 벡터로 순위·채점·지연을 다시 계산하고 검토 화면의 로컬 링크를 확인한다."""
import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.rag import ReferenceIndex


class LocalLinks(HTMLParser):
    def __init__(self, directory):
        super().__init__()
        self.directory = directory
        self.count = 0

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ('href', 'src') and value and not value.startswith(('#', 'http:', 'https:')):
                assert (self.directory / value).is_file(), value
                self.count += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index-dir', type=Path, required=True)
    parser.add_argument('--result-dir', type=Path, required=True)
    args = parser.parse_args()
    index = ReferenceIndex(args.index_dir)
    data = json.loads((args.result_dir / 'retrieval_results.json').read_text(encoding='utf-8'))
    summary, rows = data['summary'], data['results']
    vectors = np.load(args.result_dir / 'query_embeddings.npy', allow_pickle=False)
    vector_rows = json.loads((args.result_dir / 'query_embedding_rows.json').read_text(encoding='utf-8'))
    scores = np.load(args.result_dir / 'cosine_scores.npy', allow_pickle=False)
    assert vectors.shape == (23, 512) and scores.shape == (23, 25)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(scores, vectors @ index.vectors.T, atol=1e-6)
    assert len(rows) == 23 * summary['passes']
    saved = {(r['query_id'], r['input_mode']): r for r in rows if r['pass'] == 1}
    for vector, meta in zip(vectors, vector_rows):
        recomputed = index.search(vector, 3)
        original = saved[meta['query_id'], meta['input_mode']]
        assert [m['reference_id'] for m in recomputed] == [m['reference_id'] for m in original['matches']]
        np.testing.assert_allclose([m['cosine_similarity'] for m in recomputed], [m['cosine_similarity'] for m in original['matches']], atol=1e-6)
        if original['role'] == 'query':
            expected = original['expected_object_ids']
            assert original['top1_category_hit'] == (recomputed[0]['object_id'] in expected)
            assert original['top3_category_hit'] == any(m['object_id'] in expected for m in recomputed)
    for mode, metric in [('crop', 'crop_query_metrics'), ('scene', 'whole_scene_selected_target_metrics')]:
        selected = [r for r in saved.values() if r['input_mode'] == mode and r['role'] == 'query']
        assert len(selected) == summary[metric]['n'] == 10
        assert sum(r['top1_category_hit'] for r in selected) == summary[metric]['top1_category_hits']
        assert sum(r['top3_category_hit'] for r in selected) == summary[metric]['top3_category_hits']
        all_times = [r['timings']['retrieval_total_ms'] for r in rows if r['input_mode'] == mode and r['role'] == 'query']
        stats = summary['crop_query_latency' if mode == 'crop' else 'whole_scene_latency']['retrieval_total_ms']
        assert stats['n'] == len(all_times) == 10 * summary['passes']
        np.testing.assert_allclose(stats['mean_ms'], np.mean(all_times), rtol=1e-10)
        np.testing.assert_allclose(stats['p95_ms'], np.percentile(all_times, 95), rtol=1e-10)
    assert all(r['top1_category_hit'] is None and r['top3_category_hit'] is None for r in rows if r['role'] == 'negative')
    for r in index.records:
        assert r['reference_id'].startswith('R') and 'expected_object_ids' not in r
    links = LocalLinks(args.result_dir)
    links.feed((args.result_dir / 'index.html').read_text(encoding='utf-8'))
    audit = {'passed': True, 'references': len(index.records), 'query_embeddings': len(vectors),
             'recomputed_first_pass_rankings': len(saved), 'requests': len(rows),
             'local_review_links_checked': links.count, 'metrics_and_latency_recomputed': True,
             'vector_and_asset_integrity_checked': True}
    (args.result_dir / 'verification.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
