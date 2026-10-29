"""사용자가 확인한 상태 수정과 14번 종류 정정을 새 승인 버전으로 보관한다."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.semantic import convert_minimal_events, parse_minimal_response

CORRECTIONS = {
    4: {'path': 'clear'}, 7: {'people': 'not_observed'},
    10: {'path': 'clear'}, 11: {'path': 'clear'},
    14: {'people': 'not_observed'},
    15: {'people': 'not_observed', 'equipment': 'present'},
    17: {'people': 'not_observed', 'equipment': 'not_observed'},
    25: {'equipment': 'not_observed'}, 26: {'equipment': 'not_observed'},
    27: {'equipment': 'not_observed'},
    35: {'people': 'not_observed', 'equipment': 'not_observed'},
    40: {'equipment': 'not_observed'},
    41: {'equipment': 'not_observed', 'path': 'blocked_suspected'},
    43: {'path': 'blocked_suspected'}, 50: {'path': 'clear'},
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, document):
    raw = (json.dumps(document, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != raw:
        raise FileExistsError('서로 다른 승인 파일을 덮어쓰지 않습니다: ' + str(path))
    path.write_bytes(raw)


def main():
    source = PROJECT / 'data/evaluation50/annotations_draft.json'
    assert sha(source) == '6d59434c7ece0f4e3679a4a629dc327511d805f50f2b2ed3dfeab7957e145632'
    previous = json.loads(source.read_text(encoding='utf-8'))
    confirmed = deepcopy(previous)
    changed_fields = 0
    for e in confirmed['images']:
        assert sha(source.parent / e['file']) == e['image_sha256']
        e['file'] = '../evaluation50/' + e['file']
        e['previous_states'] = deepcopy(e['expected_states'])
        e['previous_state_evidence'] = e.pop('state_evidence')
        e['previous_scene_summary'] = e.pop('scene_summary', None)
        e['user_state_corrections'] = CORRECTIONS.get(e['number'], {})
        for field, value in e['user_state_corrections'].items():
            changed_fields += e['expected_states'][field] != value
            e['expected_states'][field] = value
        parse_minimal_response(json.dumps(e['expected_states']), True)
        e.update(review_status='approved_for_development', approved=True, use_for_final_metrics=True)
        e['approval_basis'] = '사용자가 50/50장 확인 후 15장 상태 수정 목록을 채팅으로 전달. 14번 사람 미관찰은 추가 질문으로 재확인.'
        e['annotation_note'] = '이번 사용자 확정값이 정답이며 과거 근거·대안은 검토 이력으로만 보존.'
        e['expected_event_assessments'] = convert_minimal_events(e['expected_states'], True)['event_assessments']
    counts = {field: dict(Counter(e['expected_states'][field] for e in confirmed['images'])) for field in ('people', 'equipment', 'visibility', 'path')}
    confirmed.update(schema_version='evaluation50-states-confirmed-20261014-0.1', confirmed_date='2026-10-14',
                     review_status='approved_for_development', approved_for_evaluation=True,
                     approved_for_development_state_comparison=True, source_annotations='../evaluation50/annotations_draft.json',
                     source_annotations_sha256=sha(source),
                     user_corrections=[{'number': n, 'states': values} for n, values in CORRECTIONS.items()],
                     user_reviewed_images=50, corrected_image_count=len(CORRECTIONS), changed_state_fields=changed_fields,
                     state_counts=counts,
                     review_policy='2026-10-14 사용자가 50/50장 확인한 상태 수정 15장·19개 필드를 반영. 미기재 필드는 기존 승인값 유지. 시야 값은 이번에 수정하지 않음. 과거 근거와 대안은 정답으로 사용하지 않는다.',
                     annotation_method='기존 원본 사진 50장과 사용자 재검토 화면의 채팅 확인을 반영. 모델 출력이나 검색 결과를 정답으로 삼지 않음.',
                     reconciled_object_types_annotations='../evaluation50_object_types_confirmed_20261014_v2/annotations.json')
    confirmed['path_definition']['scope'] += ' 2026-10-14 사용자 확인으로 4·10·11·50번도 clear, 41·43번은 blocked_suspected로 수정. 나머지 path는 이전 승인값 유지.'
    state_path = PROJECT / 'data/evaluation50_states_confirmed_20261014/annotations.json'
    save(state_path, confirmed)

    kinds_source = PROJECT / 'data/evaluation50_object_types_confirmed_20261014/annotations.json'
    assert sha(kinds_source) == '5f2054199d8746ccaaa8bd3744f5ffe4420bbbd27654f9514f405737cb0d1fe2'
    kinds = json.loads(kinds_source.read_text(encoding='utf-8'))
    row14 = next(e for e in kinds['images'] if e['number'] == 14)
    row14['previous_confirmed_types'] = list(row14['expected_object_types'])
    row14['expected_object_types'].remove('person')
    row14['expected_category_ids'] = [kinds['catalog'][k] for k in row14['expected_object_types'] if k != 'unknown']
    row14['user_corrected'] = True
    row14['approval_basis'] = '사용자가 14번 사람 미관찰이며 객체 종류에서도 person을 제거하라고 추가 확인.'
    for e in kinds['images']:
        if 'person' in e['expected_object_types']:
            state = next(item for item in confirmed['images'] if item['number'] == e['number'])
            assert state['expected_states']['people'] == 'present'
    coverage = Counter(k for e in kinds['images'] for k in e['expected_object_types'])
    kinds.update(schema_version='object-types-evaluation50-confirmed-0.2',
                 previous_confirmed_annotations='../evaluation50_object_types_confirmed_20261014/annotations.json',
                 previous_confirmed_sha256=sha(kinds_source),
                 additional_user_corrections=[{'number': 14, 'expected_object_types': row14['expected_object_types'], 'reason': '사용자 추가 확인: 사람 미관찰, person 제거'}],
                 state_annotations_status='approved_for_development',
                 state_annotations='../evaluation50_states_confirmed_20261014/annotations.json',
                 state_annotations_sha256=sha(state_path),
                 coverage={k: coverage[k] for k in list(kinds['catalog']) + ['unknown']})
    kind_path = PROJECT / 'data/evaluation50_object_types_confirmed_20261014_v2/annotations.json'
    save(kind_path, kinds)
    print(json.dumps({'approved_states': 50, 'corrected_state_images': len(CORRECTIONS), 'changed_fields': changed_fields,
                      'state_counts': counts, 'state_sha256': sha(state_path), 'object_type_v2_sha256': sha(kind_path),
                      'kind_coverage': kinds['coverage']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
