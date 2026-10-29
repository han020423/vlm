"""실제 VLM 비교 결과의 입력 동일성·참고 개수·채점·지연 집계를 독립 검산한다."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from evaluation.evaluate_results import compare_state_references


class LinkCheck(HTMLParser):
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
    parser.add_argument('--result-dir', type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.result_dir / 'summary.json').read_text(encoding='utf-8'))
    annotation_file = PROJECT / 'data/evaluation50/annotations_draft.json'
    annotations = json.loads(annotation_file.read_text(encoding='utf-8'))
    assert summary['annotation_sha256'] == hashlib.sha256(annotation_file.read_bytes()).hexdigest()
    assert summary['settings_identical_except_reference_materials'] is True
    assert summary['full_live_pipeline_measured'] is False
    rows_by_condition = {}
    scores = {}
    total = 0
    for count in (0, 1, 3):
        results, field_score = [], 0
        for p in range(1, summary['passes'] + 1):
            doc = json.loads((args.result_dir / f'refs{count}_pass{p}/predictions.json').read_text(encoding='utf-8'))
            doc.setdefault('model', doc['model_id'])
            for key, value in summary['fingerprint'].items():
                assert doc[key] == value, key
            assert len(doc['predictions']) == 50
            report = compare_state_references(doc, annotations)
            assert report['identity_verified_count'] == 50
            field_score += sum(v['matched'] for v in report['field_counts'].values())
            for result in doc['predictions']:
                assert result['input_image_count'] == 1 + count
                assert len(result['references']) == count
                assert result['scene_encoder_cache_possible'] is False
                assert result['structured_result']['context']['rag_used'] == (count > 0)
                assert result['pipeline_success']
            results.extend(doc['predictions'])
            total += 50
        c = summary['conditions'][str(count)]
        assert c['all_field_matches'] == field_score
        scores[count] = field_score
        assert c['pipeline_success'] == len(results)
        times = [r['pipeline_latency_ms'] for r in results if not r['warmup']]
        np.testing.assert_allclose(c['pipeline_latency_excluding_first']['mean_ms'], np.mean(times), rtol=1e-10)
        np.testing.assert_allclose(c['pipeline_latency_excluding_first']['p95_ms'], np.percentile(times, 95), rtol=1e-10)
        rows_by_condition[count] = results
    changes = json.loads((args.result_dir / 'judgment_changes.json').read_text(encoding='utf-8'))
    assert len(changes) == summary['passes'] * 50 * 4 * 2
    for count in (1, 3):
        delta = summary['conditions'][str(count)]['vs_baseline']
        selected = [r for r in changes if r['references'] == count]
        assert sum(r['improved'] for r in selected) == delta['improved_fields']
        assert sum(r['worsened'] for r in selected) == delta['worsened_fields']
        assert delta['improved_fields'] - delta['worsened_fields'] == scores[count] - scores[0]
        for row in selected:
            np.testing.assert_allclose(row['additional_ms'], row['rag_ms'] - row['baseline_ms'], rtol=1e-10)
    link_check = LinkCheck(args.result_dir)
    link_check.feed((args.result_dir / 'index.html').read_text(encoding='utf-8'))
    engine = json.loads((PROJECT / 'models/mobileclip2_s0_trt_20261013/engine.json').read_text(encoding='utf-8'))
    assert engine['validated'] and engine['validation_images'] == 38
    assert engine['top3_ids_equal_count'] == 38
    audit = {'passed': True, 'requests_verified': total, 'paired_field_comparisons': len(changes),
             'local_review_links_verified': link_check.count, 'reference_image_counts_verified': True,
             'input_image_hashes_and_parameter_equality_verified': True, 'scores_and_latency_recomputed': True,
             'encoder_validation_images': 38,
             'provenance_sha256': {f: hashlib.sha256((PROJECT / f).read_bytes()).hexdigest() for f in
                ['data/evaluation50/manifest.json', 'data/evaluation50/annotations_draft.json',
                 'data/rag_index_mobileclip2_s0_20261013/index.json', 'data/rag_yolo_rois_20261013/rois.json',
                 'src/rag.py', 'src/rag_trt.py', 'src/rag_vlm.py', 'src/semantic.py',
                 'scripts/test_edgellm.py', 'scripts/run_rag_edgellm.py', 'evaluation/run_rag_comparison.py']}}
    (args.result_dir / 'verification.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
