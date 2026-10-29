"""사용자 승인 종류 정답만 읽어 다중 종류 누락·오탐과 집합 일치를 평가한다."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def evaluate(predictions, annotations):
    """확인 대기 초안은 채점하지 않고 실패를 정상 빈 관찰로 바꾸지 않는다."""
    if not annotations.get('approved_for_evaluation') or any(not r.get('approved') for r in annotations['images']):
        raise ValueError('객체 종류 정답은 사용자 확인 대기 중입니다. 승인 전에는 채점하지 않습니다.')
    expected = {r['number']: r for r in annotations['images']}
    rows = predictions['predictions']
    if len({r['image_number'] for r in rows}) != len(rows) or {r['image_number'] for r in rows} != set(expected):
        raise ValueError('평가 사진 목록이 정답과 다릅니다.')
    counts = {k: {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0} for k in annotations['catalog']}
    details, exact, failures, unknown_exact = [], 0, 0, 0
    for row in rows:
        n = row['image_number']; reference = expected[n]
        if row.get('image_sha256') != reference['image_sha256']:
            raise ValueError(f'평가 원본 해시 불일치: {n}')
        truth = set(reference['expected_object_types'])
        values = row.get('structured_result')
        if not row.get('pipeline_success') or values is None:
            failures += 1
            details.append({'number': n, 'failed': True, 'predicted': None, 'expected': sorted(truth)})
            continue
        predicted = set(values['object_types'])
        if not predicted <= set(counts) | {'unknown'}:
            raise ValueError('미등록 종류가 포함된 결과입니다.')
        exact += predicted == truth
        unknown_exact += ('unknown' in predicted) == ('unknown' in truth)
        missing, extra = truth - predicted, predicted - truth
        for k, c in counts.items():
            key = 'tp' if k in predicted and k in truth else 'fp' if k in predicted else 'fn' if k in truth else 'tn'
            c[key] += 1
        details.append({'number': n, 'failed': False, 'predicted': sorted(predicted), 'expected': sorted(truth),
                        'missing_types': sorted(missing), 'extra_types': sorted(extra), 'exact': predicted == truth})
    for c in counts.values():
        c['precision'] = c['tp'] / (c['tp'] + c['fp']) if c['tp'] + c['fp'] else None
        c['recall'] = c['tp'] / (c['tp'] + c['fn']) if c['tp'] + c['fn'] else None
    return {'requests': len(rows), 'failed_requests': failures, 'exact_type_sets': exact,
            'exact_set_denominator_including_failures': len(rows), 'valid_type_metric_requests': len(rows) - failures,
            'unknown_marker_matches': unknown_exact, 'per_type_valid_requests': counts,
            'failure_policy': '실패는 빈 종류로 바꾸지 않고 별도 집계. 종류별 TP/FP/FN/TN은 정상 응답만 집계. 전체 일치는 실패도 분모에 포함.',
            'details': details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    annotations = json.loads(args.annotations.read_text(encoding='utf-8'))
    # 미승인 초안이면 예측 파일을 읽기 전에 중단한다.
    if not annotations.get('approved_for_evaluation'):
        raise ValueError('객체 종류 정답은 미승인 상태입니다. 먼저 사용자 확인이 필요합니다.')
    for e in annotations['images']:
        if hashlib.sha256((args.annotations.parent / e['file']).read_bytes()).hexdigest() != e['image_sha256']:
            raise ValueError('정답 원본 사진의 해시가 다릅니다.')
    result = evaluate(json.loads(args.predictions.read_text(encoding='utf-8')), annotations)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
