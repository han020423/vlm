"""정답을 미승인 상태로 두고 실출력의 종류·ID·검색 입력·원본·검토 화면을 검증한다."""
import argparse
from collections import Counter
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.object_types import load_catalog, parse_response, convert_result, output_settings, FIELDS
from src.rag import ReferenceIndex
from src.rag_whole_scene import whole_scene_canvas


class ReviewCheck(HTMLParser):
    """50장 사진 링크와 체크 값이 미승인 초안 JSON과 일치하는지 검증한다."""
    def __init__(self, directory):
        super().__init__()
        self.directory, self.number = directory, None
        self.choices, self.links = {}, 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'article':
            self.number = int(a['data-number']); self.choices[self.number] = []
        if tag == 'input' and 'data-kind' in a and 'checked' in a:
            self.choices[self.number].append(a['data-kind'])
        for key in ('href', 'src'):
            value = a.get(key)
            if value and not value.startswith(('#', 'http:', 'https:')):
                assert (self.directory / value).is_file(), value
                self.links += 1


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', type=Path, required=True)
    parser.add_argument('--draft-dir', type=Path, default=PROJECT / 'data/evaluation50_object_types_draft_20261014')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    catalog = load_catalog(PROJECT / 'data/rag_index_mobileclip2_s0_20261013')
    manifest = read(PROJECT / 'data/evaluation50/manifest.json')
    entries = {e['number']: e for e in manifest['images']}
    draft = read(args.draft_dir / 'annotations.json')
    assert draft['approved_for_evaluation'] is False
    assert len(draft['images']) == 50 and all(e['approved'] is False for e in draft['images'])
    assert draft['catalog'] == catalog
    assert draft['source_manifest_sha256'] == hashlib.sha256((PROJECT / 'data/evaluation50/manifest.json').read_bytes()).hexdigest()
    counts = Counter()
    for e in draft['images']:
        assert hashlib.sha256((args.draft_dir / e['file']).read_bytes()).hexdigest() == e['image_sha256'] == entries[e['number']]['image_sha256']
        counts.update(e['expected_object_types'])
        assert e['expected_category_ids'] == [catalog[k] for k in e['expected_object_types'] if k != 'unknown']
    assert draft['coverage'] == {k: counts[k] for k in list(catalog) + ['unknown']}
    review = ReviewCheck(args.draft_dir)
    review.feed((args.draft_dir / 'index.html').read_text(encoding='utf-8'))
    assert len(review.choices) == 50
    assert all(review.choices[e['number']] == e['expected_object_types'] for e in draft['images'])
    doc = read(args.result_dir / 'predictions.json')
    assert doc['annotation_used'] is False and doc['scoring_performed'] is False
    assert doc['detector_used'] is False and doc['roi_manifest_used'] is False
    assert doc['query_mode'] == 'whole_scene' and doc['object_catalog'] == catalog
    prompt, guide = output_settings(catalog)
    assert doc['prompt'] == prompt and doc['guided_decoding'] == list(guide)
    assert len(doc['predictions']) == 50 and {r['image_number'] for r in doc['predictions']} == set(entries)
    index = ReferenceIndex(PROJECT / 'data/rag_index_mobileclip2_s0_20261013')
    vectors = np.load(args.result_dir / 'query_embeddings.npy', allow_pickle=False)
    assert vectors.shape == (50, 512)
    warnings = 0
    for i, r in enumerate(doc['predictions']):
        n = r['image_number']; source = PROJECT / 'data/evaluation50' / entries[n]['file']
        assert r['pipeline_success'] and r['input_image_count'] == 1 + doc['reference_count']
        assert r['image_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert r['selected_detection'] is None and r['roi_method'] == 'whole_scene_letterbox'
        observation = parse_response(r['response'], catalog)
        expected = convert_result(observation, catalog)
        for key in list(FIELDS) + ['object_types', 'objects', 'object_types_uncertain', 'consistency_warnings', 'ai_events']:
            assert r['structured_result'][key] == expected[key], (n, key)
        warnings += bool(expected['consistency_warnings'])
        ranked = index.search(vectors[i], doc['reference_count'])
        assert [m['reference_id'] for m in ranked] == [m['reference_id'] for m in r['references']]
        assert r['structured_result']['context']['rag_used'] is True
        assert r['structured_result']['context']['rag_reference_ids'] == [m['reference_id'] for m in ranked]
        with Image.open(source) as image:
            canvas, geometry = whole_scene_canvas(image)
        assert r['retrieval_stages']['geometry'] == geometry
        with Image.open(args.result_dir / r['query_preview']) as saved:
            np.testing.assert_array_equal(np.asarray(saved), np.asarray(canvas))
    audit = {'passed': True, 'demo_requests_verified': 50, 'query_previews_and_rankings_verified': 50,
             'draft_images_hashes_and_candidate_ids_verified': 50, 'review_links_verified': review.links,
             'no_yolo_or_query_cropping': True, 'taxonomy_not_limited_to_retrieved_kinds': True,
             'draft_remains_unapproved': True, 'accuracy_scoring_performed': False,
             'presence_type_consistency_warning_images': warnings,
             'provenance_sha256': {f: hashlib.sha256((PROJECT / f).read_bytes()).hexdigest() for f in [
                 'src/object_types.py', 'scripts/run_rag_object_types_edgellm.py',
                 'data/evaluation50_object_types_draft_20261014/annotations.json',
                 'data/evaluation50/annotations_draft.json', 'data/evaluation50/manifest.json']}}
    args.output.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
