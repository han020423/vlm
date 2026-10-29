"""종류 ID·다중 종류·미판정·실패·승인 전 채점 금지 계약을 검증한다."""
import copy
import json
from pathlib import Path
import re
import tempfile
import unittest

from src.object_types import (load_catalog, output_settings, parse_response, convert_result,
                              attach_result, SCHEMA_VERSION)
from src.semantic import SemanticValidationError
from evaluation.evaluate_object_types import evaluate


CATALOG = {'AMR': 'OBJ-AMR', 'cart': 'OBJ-CART', 'forklift': 'OBJ-FORKLIFT',
           'palletjack': 'OBJ-PALLETJACK', 'person': 'OBJ-PERSON'}


def observation(kinds=None):
    return {'people': 'present', 'equipment': 'present', 'visibility': 'clear', 'path': 'unknown',
            'object_types': ['forklift', 'person'] if kinds is None else kinds}


class ObjectTypeTests(unittest.TestCase):
    def test_grammar_accepts_multiple_empty_and_mixed_uncertainty(self):
        prompt, guide = output_settings(CATALOG)
        for kinds in [[], ['person'], ['forklift', 'person'], ['unknown'], ['cart', 'unknown'], list(CATALOG)]:
            text = json.dumps(observation(kinds), separators=(',', ':'))
            self.assertIsNotNone(re.fullmatch(guide[1], text))
            self.assertEqual(parse_response(text, CATALOG)['object_types'], kinds)
        self.assertIn('kinds without retrieved examples may still be present', prompt)
        self.assertNotIn('No arrays', prompt)

    def test_invalid_duplicates_unregistered_labels_and_extra_keys_fail(self):
        for kinds in [['cart', 'cart'], ['pallet'], [123], 'forklift', [None]]:
            with self.assertRaises(SemanticValidationError):
                parse_response(json.dumps(observation(kinds)), CATALOG)
        data = dict(observation(), expected_object_types=['SECRET'])
        with self.assertRaises(SemanticValidationError):
            parse_response(json.dumps(data), CATALOG)
        with self.assertRaises(SemanticValidationError):
            parse_response('[]', CATALOG)

    def test_category_ids_are_mapped_not_generated_and_unknown_is_not_an_instance(self):
        data = observation(['forklift', 'person', 'unknown'])
        converted = convert_result(data, CATALOG)
        self.assertEqual(converted['schema_version'], SCHEMA_VERSION)
        self.assertEqual(converted['objects'], [{'category_id': 'OBJ-FORKLIFT', 'type': 'forklift'},
                                               {'category_id': 'OBJ-PERSON', 'type': 'person'}])
        self.assertTrue(converted['object_types_uncertain'])
        self.assertEqual(converted['analysis_status'], 'partial')
        self.assertTrue(all('bounding_box' not in o and 'id' not in o for o in converted['objects']))
        self.assertEqual(next(e for e in converted['ai_events'] if e['type'] == 'person_presence')['category_ids'], ['OBJ-PERSON'])

    def test_inconsistent_presence_is_recorded_without_rewriting_the_model(self):
        data = observation(['forklift']); data['people'] = 'present'; data['equipment'] = 'not_observed'
        converted = convert_result(data, CATALOG)
        self.assertEqual(converted['people'], 'present')
        self.assertEqual(converted['equipment'], 'not_observed')
        self.assertEqual(len(converted['consistency_warnings']), 2)
        self.assertEqual(converted['analysis_status'], 'partial')

    def test_truncated_response_is_not_silently_repaired(self):
        result = {'success': True, 'finish_reason': 'length', 'response': json.dumps(observation()), 'image': 'unused.jpg'}
        attach_result(result, CATALOG)
        self.assertFalse(result['pipeline_success'])
        self.assertIsNone(result['structured_result'])
        self.assertEqual(result['semantic_error_type'], 'TRUNCATED_RESPONSE')

    def test_catalog_conflicting_ids_fail_and_all_registered_kinds_are_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'index.json'
            refs = [{'class_name': k, 'object_id': v} for k, v in CATALOG.items()]
            path.write_text(json.dumps({'references': refs}), encoding='utf-8')
            self.assertEqual(load_catalog(tmp), CATALOG)
            refs.append({'class_name': 'cart', 'object_id': 'OTHER'})
            path.write_text(json.dumps({'references': refs}), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_catalog(tmp)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.annotations = {'approved_for_evaluation': True, 'catalog': CATALOG, 'images': [
            {'number': 1, 'approved': True, 'image_sha256': 'sha', 'expected_object_types': ['cart']}]}
        self.predictions = {'predictions': [{'image_number': 1, 'pipeline_success': True, 'image_sha256': 'sha',
                                            'structured_result': {'object_types': ['person']}}]}

    def test_unapproved_document_or_row_cannot_be_scored(self):
        for target in ['document', 'row']:
            data = copy.deepcopy(self.annotations)
            if target == 'document':
                data['approved_for_evaluation'] = False
            else:
                data['images'][0]['approved'] = False
            with self.assertRaisesRegex(ValueError, '사용자 확인'):
                evaluate(self.predictions, data)

    def test_multilabel_false_positives_and_missing_types_are_separate(self):
        result = evaluate(self.predictions, self.annotations)
        self.assertEqual(result['per_type_valid_requests']['cart']['fn'], 1)
        self.assertEqual(result['per_type_valid_requests']['person']['fp'], 1)
        self.assertEqual(result['exact_type_sets'], 0)
        self.assertIsNone(result['per_type_valid_requests']['AMR']['recall'])

    def test_hash_mismatch_and_failure_are_not_treated_as_empty_success(self):
        data = copy.deepcopy(self.predictions); data['predictions'][0]['image_sha256'] = 'different'
        with self.assertRaises(ValueError):
            evaluate(data, self.annotations)
        data = copy.deepcopy(self.predictions); data['predictions'][0].update(pipeline_success=False, structured_result=None)
        result = evaluate(data, self.annotations)
        self.assertEqual(result['failed_requests'], 1)
        self.assertEqual(result['valid_type_metric_requests'], 0)
        self.assertIsNone(result['details'][0]['predicted'])


if __name__ == '__main__':
    unittest.main()
