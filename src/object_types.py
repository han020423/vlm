"""전체 사진의 종류 목록을 기존 네 상태와 함께 검증하고 종류 ID를 연결한다."""
import hashlib
import json
from pathlib import Path
import re
import time

from src.semantic import (SemanticValidationError, build_minimal_prompt,
                          minimal_json_schema, load_observation_json,
                          parse_minimal_response, convert_minimal_events)

SCHEMA_VERSION = 'semantic-object-types-dev-0.1'
FIELDS = ('people', 'equipment', 'visibility', 'path')
DEFINITIONS = {
    'AMR': 'a recognizable low mobile robot base; cargo or a rack alone is insufficient',
    'cart': 'a transport trolley or roll cage with a recognizable wheeled base; not a fixed rack or pallet',
    'forklift': 'a lifting vehicle or stacker with a recognizable lifting mast and fork structure',
    'palletjack': 'a manual or powered low pallet truck with fork/base and control structure; do not confuse its load guard with a lifting mast',
    'person': 'a recognizable human, including identifiable partly visible people',
}


def load_catalog(index_dir):
    """검색 순위가 아닌 등록 DB 전체에서 종류와 ID의 대응을 만든다."""
    metadata = json.loads((Path(index_dir) / 'index.json').read_text(encoding='utf-8'))
    catalog = {}
    for ref in metadata['references']:
        name, identifier = ref['class_name'], ref['object_id']
        if name == 'unknown' or not isinstance(name, str) or not name or not isinstance(identifier, str) or not identifier:
            raise ValueError('Invalid reference category/ID')
        if name in catalog and catalog[name] != identifier:
            raise ValueError('One category has conflicting IDs')
        catalog[name] = identifier
    if not catalog or len(set(catalog.values())) != len(catalog):
        raise ValueError('Category IDs must be unique')
    return dict(sorted(catalog.items()))


def object_type_schema(catalog):
    schema = minimal_json_schema(True)
    schema['properties']['object_types'] = {'type': 'array', 'items': {'type': 'string', 'enum': list(catalog) + ['unknown']},
                                           'uniqueItems': True, 'maxItems': len(catalog) + 1}
    schema['required'].append('object_types')
    return schema


def output_settings(catalog):
    """한 번의 VLM 호출에서 전체 영역의 종류와 상태를 답하고 참고 종류를 정답으로 삼지 않는다."""
    definitions = build_minimal_prompt(True, False, True, 'original').split('\n', 1)[1]
    kinds = '; '.join(f'{name}: {DEFINITIONS.get(name, "use registered reference appearance descriptions")}' for name in catalog)
    prompt = (
        'Observe the entire CURRENT SCENE, including image edges, background and partial objects. '
        'Return ONLY minified JSON with keys in order: people, equipment, visibility, path, object_types. '
        'The first four are strings; object_types is an array of unique category strings. No reasons or extra keys. '
        'Use visible evidence only. Do not infer hidden objects, autonomy, motion, distance or safety.\n'
        + definitions + '\n'
        + 'object_types: list ALL registered kinds visibly identifiable in the CURRENT SCENE, not only the main object. '
        + 'The complete allowed catalog is: ' + ', '.join(catalog) + '. '
        + kinds + '. '
        + 'Use each kind once, even if several instances are visible. '
        + 'Use unknown as an uncertainty marker if a possible target/other transport vehicle cannot be assigned a registered kind, '
        + 'or important regions cannot be assessed. It may accompany known kinds. '
        + 'An empty array means no registered target kind is observed in assessable regions. '
        + 'Boxes, bare pallets, cargo and fixed racks are not target kinds. '
        + 'Reference labels are examples, not proof of current presence; kinds without retrieved examples may still be present. '
        + 'Do not count a kind appearing only in reference photos. '
        + 'person must agree with people=present. Registered transport kinds must agree with equipment=present. '
        + 'Judge visibility and path from the current scene only.'
    )
    properties = object_type_schema(catalog)['properties']
    parts = []
    for field in FIELDS:
        choices = '|'.join(re.escape(json.dumps(v)) for v in properties[field]['enum'])
        parts.append(re.escape(json.dumps(field)) + ':(' + choices + ')')
    category = '(' + '|'.join(re.escape(json.dumps(v, ensure_ascii=False)) for v in list(catalog) + ['unknown']) + ')'
    array = r'\[(?:' + category + '(?:,' + category + '){0,' + str(len(catalog)) + r'})?\]'
    parts.append('"object_types":' + array)
    guide = ('regex', r'\{' + ','.join(parts) + r'\}')
    return prompt, guide


def parse_response(response, catalog):
    data = load_observation_json(response)
    if not isinstance(data, dict) or set(data) != set(FIELDS) | {'object_types'}:
        raise SemanticValidationError('SCHEMA_MISMATCH', '객체 종류 관찰의 필수 키·추가 키가 맞지 않습니다.')
    states = {f: data[f] for f in FIELDS}
    parse_minimal_response(json.dumps(states), True)
    values = data['object_types']
    if (not isinstance(values, list) or len(values) > len(catalog) + 1
            or any(not isinstance(v, str) or v not in set(catalog) | {'unknown'} for v in values)
            or len(values) != len(set(values))):
        raise SemanticValidationError('INVALID_OBJECT_TYPES', '종류 목록에 미등록 값·중복·잘못된 형식이 있습니다.')
    return data


def convert_result(observation, catalog):
    """모델 관찰은 보존하며 종류/존재 상충을 기록하고 일련번호·박스를 만들지 않는다."""
    result = convert_minimal_events({f: observation[f] for f in FIELDS}, True)
    values = observation['object_types']
    result.update(schema_version=SCHEMA_VERSION, output_profile='object_types', object_types=values,
                  objects=[{'category_id': catalog[v], 'type': v} for v in values if v != 'unknown'],
                  object_types_uncertain='unknown' in values)
    warnings = []
    if ('person' in values) != (observation['people'] == 'present'):
        warnings.append('people_and_person_type_disagree')
    transport = [v for v in values if v != 'person' and v != 'unknown']
    if transport and observation['equipment'] != 'present':
        warnings.append('equipment_and_transport_types_disagree')
    if observation['equipment'] == 'present' and not transport and 'unknown' not in values:
        warnings.append('equipment_present_but_no_type_or_uncertainty')
    result['consistency_warnings'] = warnings
    result['context']['omitted_fields'] = ['relations', 'summary', 'reason', 'instance_count', 'bounding_boxes', 'instance_identity']
    result['context']['object_scope'] = 'unique_category_presence; category IDs, not individual device IDs'
    if 'unknown' in values or warnings:
        result['analysis_status'] = 'partial'
    for event in result['ai_events']:
        if event['type'] == 'person_presence':
            event['category_ids'] = [catalog['person']] if 'person' in values else []
        elif event['type'] == 'person_equipment_coexistence':
            event['category_ids'] = [catalog[v] for v in values if v != 'unknown']
    return result


def attach_result(result, catalog):
    """원본 응답·후처리 시간을 보존하고 잘못되거나 잘린 응답을 보수하지 않고 실패로 처리한다."""
    started = time.perf_counter()
    result.update(inference_success=bool(result['success']), semantic_success=False,
                  semantic_profile='object_types', semantic_error_type=None, semantic_error=None,
                  vlm_latency_ms=result.get('latency_ms'))
    try:
        if not result['inference_success']:
            raise SemanticValidationError('INFERENCE_FAILED', '추론 실패로 종류 관찰을 생성할 수 없습니다.')
        if result.get('finish_reason') == 'length':
            raise SemanticValidationError('TRUNCATED_RESPONSE', '생성 상한으로 잘린 응답은 완성된 관찰로 취급하지 않습니다.')
        observation = parse_response(result['response'], catalog)
        structured = convert_result(observation, catalog)
        structured['frame_id'] = Path(result['image']).name
        result.update(structured_result=structured, semantic_success=True,
                      image_sha256=hashlib.sha256(Path(result['image']).read_bytes()).hexdigest())
    except (SemanticValidationError, OSError) as error:
        result.update(semantic_error_type=getattr(error, 'code', type(error).__name__), semantic_error=str(error),
                      structured_result=None)
    result['postprocess_latency_ms'] = (time.perf_counter() - started) * 1000
    result['pipeline_success'] = result['inference_success'] and result['semantic_success']
    return result
