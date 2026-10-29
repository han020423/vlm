"""사용자의 50장 검토와 14개 수정 사항을 별도 승인 버전으로 보관한다."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CORRECTIONS = {
    1: ['cart', 'palletjack', 'person'],
    2: ['cart', 'palletjack', 'person'],
    6: ['AMR'], 7: ['AMR'],
    12: ['AMR', 'cart', 'forklift'],
    13: ['AMR', 'cart', 'person'],
    17: ['unknown'], 25: [], 27: [],
    28: ['palletjack'], 35: [], 40: ['person'],
    48: ['palletjack', 'person'],
    49: ['cart', 'palletjack', 'person'],
}


def main():
    source = PROJECT / 'data/evaluation50_object_types_draft_20261014/annotations.json'
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '2a1eea8ac6e75bcd3da998c12d09ebc51145a4b6b9b8e9db65a7b41598b1acc4'
    original = json.loads(raw)
    confirmed = deepcopy(original)
    assert {e['number'] for e in confirmed['images']} == set(range(1, 51))
    for e in confirmed['images']:
        assert hashlib.sha256((source.parent / e['file']).read_bytes()).hexdigest() == e['image_sha256']
        e['previous_draft_types'] = list(e['expected_object_types'])
        e['initial_visual_evidence'] = e.pop('visual_evidence')
        if e['number'] in CORRECTIONS:
            e['expected_object_types'] = CORRECTIONS[e['number']]
        assert len(set(e['expected_object_types'])) == len(e['expected_object_types'])
        assert set(e['expected_object_types']) <= set(confirmed['catalog']) | {'unknown'}
        e['expected_category_ids'] = [confirmed['catalog'][k] for k in e['expected_object_types'] if k != 'unknown']
        e.update(approved=True, review_status='approved_by_user', user_corrected=e['number'] in CORRECTIONS)
        e['approval_basis'] = '사용자가 전체 확인 후 수정 번호와 종류 목록을 채팅으로 전달. 미기재 번호는 확인한 기존 후보 유지.'
    counts = Counter(k for e in confirmed['images'] for k in e['expected_object_types'])
    confirmed.update(
        schema_version='object-types-evaluation50-confirmed-0.1',
        review_status='approved_by_user', approved_for_evaluation=True,
        confirmed_date='2026-10-14', original_draft_sha256=hashlib.sha256(raw).hexdigest(),
        source_draft='../evaluation50_object_types_draft_20261014/annotations.json',
        user_corrections=[{'number': n, 'expected_object_types': values} for n, values in CORRECTIONS.items()],
        coverage={k: counts[k] for k in list(confirmed['catalog']) + ['unknown']},
        coverage_note='사용자 확인으로 AMR 양성 4장(6·7·12·13)이 포함됨. 50장 중 종류별 표본 수는 서로 다름.',
        scoring_policy='사용자 확인 종류 정답으로 종류별 오탐/누락과 집합 일치를 평가. unknown 표시의 일치는 별도 집계. 사람·장비·경로 상태 재검토는 별도이며 자동 수정하지 않음.',
        state_annotations_status='pending_separate_user_rereview',
    )
    output = PROJECT / 'data/evaluation50_object_types_confirmed_20261014'
    output.mkdir(exist_ok=True)
    destination = output / 'annotations.json'
    data = (json.dumps(confirmed, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    if destination.exists() and destination.read_bytes() != data:
        raise FileExistsError('서로 다른 승인 정답이 이미 존재합니다. 덮어쓰지 않습니다.')
    destination.write_bytes(data)
    print(json.dumps({'approved_images': 50, 'corrected_numbers': list(CORRECTIONS), 'coverage': confirmed['coverage'],
                      'confirmed_sha256': hashlib.sha256(data).hexdigest()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
