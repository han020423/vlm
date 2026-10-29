"""결과 원본으로 전처리·검색 순위·채점·지연·검토 링크를 독립 검산한다."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.rag import ReferenceIndex
from src.rag_whole_scene import whole_scene_canvas
from evaluation.evaluate_results import compare_state_references
from evaluation.verify_rag_vlm_comparison import LinkCheck
from evaluation.run_rag_whole_scene_comparison import CONDITIONS, read, write, FIELDS, HISTORICAL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', type=Path, required=True)
    args = parser.parse_args()
    summary = read(args.result_dir / 'summary.json')
    annotations_path = PROJECT / 'data/evaluation50/annotations_draft.json'
    annotations = read(annotations_path)
    assert summary['annotation_sha256'] == hashlib.sha256(annotations_path.read_bytes()).hexdigest()
    assert summary['annotation_sha256'] == read(HISTORICAL / 'summary.json')['annotation_sha256']
    truth = {r['number']: r['expected_states'] for r in annotations['images']}
    manifest = read(PROJECT / 'data/evaluation50/manifest.json')
    entries = {r['number']: r for r in manifest['images']}
    index = ReferenceIndex(PROJECT / 'data/rag_index_mobileclip2_s0_20261013')
    total, vectors_verified, previews_verified = 0, 0, 0
    scores = {}
    for name, count in CONDITIONS:
        all_rows, matches, exact = [], 0, 0
        for p in range(1, summary['passes'] + 1):
            folder = args.result_dir / f'{name}_pass{p}'
            doc = read(folder / 'predictions.json')
            for k, v in summary['fingerprint'].items():
                assert doc[k] == v, (name, p, k)
            assert len(doc['predictions']) == 50
            assert [r['image_number'] for r in doc['predictions']] == list(entries)
            doc.setdefault('model', doc['model_id'])
            review = compare_state_references(doc, annotations)
            assert review['identity_verified_count'] == 50
            # 생 응답과 정답을 직접 비교해 기존 채점 함수의 집계도 검산한다.
            raw_states = [(r['image_number'], json.loads(r['response'])) for r in doc['predictions']]
            assert sum(v[f] == truth[n][f] for n, v in raw_states for f in FIELDS) == sum(c['matched'] for c in review['field_counts'].values())
            assert sum(all(v[f] == truth[n][f] for f in FIELDS) for n, v in raw_states) == review['exact_images']
            matches += sum(c['matched'] for c in review['field_counts'].values())
            exact += review['exact_images']
            if name.startswith('whole'):
                assert doc['detector_used'] is False and doc['roi_manifest_used'] is False
                vectors = np.load(folder / 'query_embeddings.npy', allow_pickle=False)
                assert vectors.shape == (50, 512) and vectors.dtype == np.float32
                assert doc['query_embedding_numbers'] == list(entries)
                np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
            for i, result in enumerate(doc['predictions']):
                n = result['image_number']; entry = entries[n]
                source = PROJECT / 'data/evaluation50' / entry['file']
                assert hashlib.sha256(source.read_bytes()).hexdigest() == entry['image_sha256']
                assert result['pipeline_success']
                assert result['input_image_count'] == 1 + count
                assert len(result['references']) == count
                assert result['structured_result']['context']['rag_used'] == (count > 0)
                assert result['structured_result']['context']['rag_reference_ids'] == [m['reference_id'] for m in result['references']]
                assert result['scene_encoder_cache_possible'] is False
                if name.startswith('whole'):
                    assert result['image_sha256'] == entry['image_sha256']
                    assert result['selected_detection'] is None
                    assert result['roi_method'] == 'whole_scene_letterbox'
                    with Image.open(source) as image:
                        preview, geometry = whole_scene_canvas(image)
                    assert result['retrieval_stages']['geometry'] == geometry
                    with Image.open(folder / result['query_preview']) as saved:
                        np.testing.assert_array_equal(np.asarray(preview), np.asarray(saved))
                    ranked = index.search(vectors[i], count)
                    assert [r['reference_id'] for r in ranked] == [r['reference_id'] for r in result['references']]
                    np.testing.assert_allclose([r['cosine_similarity'] for r in ranked], [r['cosine_similarity'] for r in result['references']], atol=1e-6)
                    vectors_verified += 1; previews_verified += 1
            all_rows.extend(doc['predictions']); total += 50
        c = summary['conditions'][name]
        assert c['pipeline_success'] == len(all_rows)
        assert c['all_field_matches'] == matches
        assert c['exact_images'] == exact
        for key, source_key in [('pipeline_latency_excluding_first', 'pipeline_latency_ms'), ('retrieval_latency', 'retrieval_ms'), ('chat_latency', 'chat_ms')]:
            values = [r[source_key] for r in all_rows if not r['warmup']]
            np.testing.assert_allclose(c[key]['mean_ms'], np.mean(values), rtol=1e-10)
            np.testing.assert_allclose(c[key]['p95_ms'], np.percentile(values, 95), rtol=1e-10)
        assert c['under_1_second'] == sum(r['pipeline_latency_ms'] <= 1000 for r in all_rows)
        scores[name] = matches
    changes = read(args.result_dir / 'judgment_changes.json')
    assert len(changes) == summary['passes'] * 50 * 4 * 6
    for name, count in CONDITIONS[1:]:
        for before_name in (['none', f'yolo{count}'] if name.startswith('whole') else ['none']):
            rows = [r for r in changes if r['condition'] == name and r['compared_to'] == before_name]
            delta = summary['conditions'][name]['vs_' + before_name]
            assert sum(r['improved'] for r in rows) == delta['improved_fields']
            assert sum(r['worsened'] for r in rows) == delta['worsened_fields']
            assert delta['improved_fields'] - delta['worsened_fields'] == scores[name] - scores[before_name]
            for row in rows:
                assert row['changed'] == (row['before'] != row['after'])
                assert row['improved'] == (row['before'] != row['expected'] and row['after'] == row['expected'])
                assert row['worsened'] == (row['before'] == row['expected'] and row['after'] != row['expected'])
                np.testing.assert_allclose(row['delta_ms'], row['after_ms'] - row['before_ms'], rtol=1e-10)
    # HTML가 아직 작성 전 검증 기록에 링크하므로 존재를 먼저 만든다.
    write(args.result_dir / 'verification.json', {'status': 'checking'})
    links = LinkCheck(args.result_dir)
    links.feed((args.result_dir / 'index.html').read_text(encoding='utf-8'))
    provenance = ['data/evaluation50/manifest.json', 'data/evaluation50/annotations_draft.json',
                  'data/rag_index_mobileclip2_s0_20261013/index.json', 'data/rag_yolo_rois_20261013/rois.json',
                  'src/rag.py', 'src/rag_trt.py', 'src/rag_vlm.py', 'src/rag_whole_scene.py',
                  'src/semantic.py', 'scripts/run_rag_edgellm.py', 'scripts/run_rag_whole_scene_edgellm.py',
                  'scripts/test_edgellm.py', 'evaluation/run_rag_whole_scene_comparison.py']
    provenance.extend(['results/rag_vlm_comparison_20261013/summary.json',
                       'evaluation/verify_rag_whole_scene_comparison.py'])
    audit = {'passed': True, 'requests_verified': total, 'whole_scene_queries_verified': vectors_verified,
             'uncropped_query_previews_verified': previews_verified, 'paired_field_comparisons_verified': len(changes),
             'local_links_verified': links.count, 'same_historical_prompt_model_budgets_verified': True,
             'scores_latency_reference_counts_hashes_verified': True,
             'provenance_sha256': {f: hashlib.sha256((PROJECT / f).read_bytes()).hexdigest() for f in provenance}}
    write(args.result_dir / 'verification.json', audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
