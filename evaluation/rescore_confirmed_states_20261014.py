"""저장된 4상태/객체 종류 실행을 새 사용자 상태 정답으로 다시 채점한다."""
from collections import Counter
import hashlib
import html
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.semantic import parse_minimal_response
from src.object_types import parse_response
from evaluation.run_rag_comparison import stats

FIELDS = ('people', 'equipment', 'visibility', 'path')
REQUESTED = ('people', 'equipment', 'path')
LABELS = {'none': 'RAG 없음', 'yolo1': '기존 YOLO ROI · 참고 1장', 'whole1': '전체 사진 · 참고 1장',
          'yolo3': '기존 YOLO ROI · 참고 3장', 'whole3': '전체 사진 · 참고 3장', 'object_types1': '객체 종류 추가 · 전체 사진 · 참고 1장'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observation(doc, row):
    """원본 응답과 구조화 상태가 같은지 확인하고 출력 프로필을 바꾸지 않는다."""
    if not row.get('pipeline_success') or row.get('finish_reason') == 'length':
        return None
    if doc['semantic_profile'] == 'object_types':
        full = parse_response(row['response'], doc['object_catalog'])
        result = parse_minimal_response(json.dumps({f: full[f] for f in FIELDS}), True)
    elif doc['semantic_profile'] == 'minimal' and doc['response_encoding'] == 'json':
        result = parse_minimal_response(row['response'], True)
    else:
        raise ValueError('지원하지 않는 출력 프로필/인코딩입니다.')
    assert result == {f: row['structured_result'][f] for f in FIELDS}
    return result


def score(name, docs, annotations):
    truth = {e['number']: e for e in annotations['images']}
    field_counts = {f: Counter() for f in FIELDS}
    matrix = {f: {} for f in FIELDS}
    details, exact3, exact4 = [], 0, 0
    timings, failures, all_rows = [], 0, []
    for pass_number, doc in enumerate(docs, 1):
        assert doc['path_assessment'] == 'visible_scene'
        assert len(doc['predictions']) == 50 and {r['image_number'] for r in doc['predictions']} == set(truth)
        for row in doc['predictions']:
            n = row['image_number']; expected = truth[n]['expected_states']
            assert row['image_sha256'] == truth[n]['image_sha256']
            actual = observation(doc, row)
            failures += actual is None
            matches = {}
            for f in FIELDS:
                predicted = actual[f] if actual else 'failed'
                matches[f] = predicted == expected[f]
                field_counts[f]['matched' if matches[f] else 'mismatched'] += 1
                field_counts[f]['predicted_unknown'] += predicted == 'unknown'
                field_counts[f]['expected_unknown'] += expected[f] == 'unknown'
                c = matrix[f].setdefault(expected[f], Counter())
                c[predicted] += 1
            exact3 += all(matches[f] for f in REQUESTED)
            exact4 += all(matches.values())
            details.append({'pass': pass_number, 'number': n, 'expected': expected, 'predicted': actual,
                            'matches': matches, 'exact_three': all(matches[f] for f in REQUESTED),
                            'exact_four': all(matches.values()), 'latency_ms': row['pipeline_latency_ms']})
            all_rows.append(row)
            if not row['warmup']:
                timings.append(row['pipeline_latency_ms'])
    total = len(details)
    path = matrix['path']; blocked = path.get('blocked_suspected', {}); clear = path.get('clear', {})
    blocked_total, clear_total = sum(blocked.values()), sum(clear.values())
    return {'label': LABELS[name], 'output_profile': docs[0]['semantic_profile'], 'passes': len(docs),
            'requests': total, 'identity_verified': total, 'failed_requests': failures,
            'field_counts': field_counts, 'confusion': matrix,
            'four_state_matches': sum(field_counts[f]['matched'] for f in FIELDS), 'four_state_denominator': 4*total,
            'four_state_accuracy': sum(field_counts[f]['matched'] for f in FIELDS)/(4*total),
            'three_state_matches': sum(field_counts[f]['matched'] for f in REQUESTED), 'three_state_denominator': 3*total,
            'three_state_accuracy': sum(field_counts[f]['matched'] for f in REQUESTED)/(3*total),
            'exact_four_images': exact4, 'exact_three_images': exact3,
            'steady_latency': stats(timings),
            'path_blocked_recall': blocked.get('blocked_suspected', 0)/blocked_total if blocked_total else None,
            'path_clear_recall': clear.get('clear', 0)/clear_total if clear_total else None,
            'path_always_clear_baseline': clear_total/total,
            'details': details}


def main():
    source = PROJECT/'data/evaluation50_states_confirmed_20261014/annotations.json'
    annotations = read(source)
    assert annotations['approved_for_evaluation'] and all(e['approved'] for e in annotations['images'])
    for e in annotations['images']:
        assert sha(source.parent/e['file']) == e['image_sha256']
    original = PROJECT/'results/rag_whole_scene_20261014/comparison'
    output = PROJECT/'results/evaluation50_confirmed_rescore_20261014'
    output.mkdir(exist_ok=True)
    conditions, inputs = {}, {}
    for name in ('none', 'yolo1', 'whole1', 'yolo3', 'whole3'):
        paths = [original/f'{name}_pass{p}/predictions.json' for p in (1, 2, 3)]
        docs = [read(path) for path in paths]
        conditions[name] = score(name, docs, annotations)
        inputs[name] = [{'file': Path(os.path.relpath(path, output)).as_posix(), 'sha256': sha(path)} for path in paths]
    path = PROJECT/'results/rag_object_types_20261014/demo50_refs1/predictions.json'
    conditions['object_types1'] = score('object_types1', [read(path)], annotations)
    inputs['object_types1'] = [{'file': Path(os.path.relpath(path, output)).as_posix(), 'sha256': sha(path)}]
    baseline = conditions['none']
    for name in ('whole1', 'whole3', 'yolo1', 'yolo3'):
        c = conditions[name]
        c['vs_none'] = {'four_state_accuracy_delta': c['four_state_accuracy']-baseline['four_state_accuracy'],
                        'three_state_accuracy_delta': c['three_state_accuracy']-baseline['three_state_accuracy'],
                        'steady_latency_delta_ms': c['steady_latency']['mean_ms']-baseline['steady_latency']['mean_ms']}
    summary = {'new_inference_performed': False, 'state_annotations_sha256': sha(source),
               'state_annotations': Path(os.path.relpath(source, output)).as_posix(),
               'state_counts': annotations['state_counts'], 'input_predictions': inputs, 'conditions': conditions,
               'accuracy_scope': '같은 사진 50장의 개발용 상태 비교. 3회는 동일 사진 반복이며 독립된 150장이 아님.',
               'scope_note': '객체 종류 추가 조건은 프롬프트·출력 항목도 다르고 1회 실행이므로 동일 프롬프트 RAG 유무 비교로 해석하지 않는다.',
               'latency_note': '기존 측정 시간 재사용. 모델 로딩·IPC·ACS 제외. YOLO 조건은 오프라인 crop이며 탐지 시간 제외.',
               'path_note': '새 경로 정답은 열림 43장·막힘 의심 7장으로 불균형. 항상 열림이면 86%이므로 전체 일치율 외에 막힘 재현율을 함께 표시.'}
    (output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    render(output, summary, annotations)
    print(json.dumps({n:{'four_state': c['four_state_accuracy'], 'three_state': c['three_state_accuracy'],
                         'matches': {f:c['field_counts'][f]['matched'] for f in FIELDS}, 'requests':c['requests'],
                         'exact_four':c['exact_four_images'], 'exact_three':c['exact_three_images'],
                         'mean_ms':c['steady_latency']['mean_ms'], 'blocked_recall':c['path_blocked_recall']}
                      for n,c in conditions.items()}, ensure_ascii=False))


def render(output, summary, annotations):
    def link(path):
        return html.escape(Path(os.path.relpath(path, output)).as_posix(), quote=True)
    def pct(x):
        return f'{x*100:.1f}%'
    table = []
    for c in summary['conditions'].values():
        n = c['requests']; fields = ''.join(f'<td>{pct(c["field_counts"][f]["matched"]/n)}</td>' for f in FIELDS)
        table.append(f'<tr><th>{c["label"]}</th>{fields}<td>{pct(c["three_state_accuracy"])}</td><td>{pct(c["four_state_accuracy"])}</td><td>{c["exact_three_images"]}/{n}</td><td>{pct(c["path_blocked_recall"])}</td><td>{c["steady_latency"]["mean_ms"]/1000:.3f}초</td></tr>')
    selected = ('none', 'whole1', 'whole3', 'object_types1')
    headers = ''.join(f'<th>{LABELS[n]}</th>' for n in selected)
    cards = []
    for e in annotations['images']:
        n = e['number']; rows = []
        for f in FIELDS:
            cells = ''.join(f'<td class="{"ok" if next(r for r in summary["conditions"][name]["details"] if r["number"]==n and r["pass"]==1)["matches"][f] else "bad"}">{html.escape(next(r for r in summary["conditions"][name]["details"] if r["number"]==n and r["pass"]==1)["predicted"][f])}</td>' for name in selected)
            rows.append(f'<tr><th>{f}</th><td>{e["expected_states"][f]}</td>{cells}</tr>')
        picture = PROJECT/'data/evaluation50_states_confirmed_20261014'/e['file']
        cards.append(f'<article id="n{n}"><h2>{n:02d}</h2><a href="{link(picture)}" target="_blank" rel="noopener"><img src="{link(picture)}" loading="lazy" alt="{n}번 원본 사진"></a><div class="scroll"><table><tr><th>항목</th><th>사용자 확정 정답</th>{headers}</tr>{"".join(rows)}</table></div></article>')
    page = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>사용자 확정 상태 · 기존 결과 재채점</title><style>body{{font-family:"Malgun Gothic",sans-serif;background:#edf2f6;color:#18243b;margin:0}}main{{max-width:1350px;margin:auto;padding:22px}}article,.intro{{background:white;border-radius:12px;padding:20px;margin:18px 0}}p{{line-height:1.65}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccd7e3;padding:10px;text-align:center}}.scroll{{overflow:auto}}article img{{width:100%;max-height:650px;object-fit:contain}}.ok{{background:#eaf7ed}}.bad{{background:#ffebe7}}</style><main><h1>사용자 확정 상태 · 기존 결과 재채점</h1><div class="intro"><p>사용자가 50/50장을 확인하고 수정한 15장·19개 필드를 반영했습니다. 14번 사람은 미관찰로 확정하고 종류에서도 person을 제거했습니다. 시야 정답은 기존 값을 유지했습니다.</p><p><b>새 추론은 하지 않았습니다.</b> 같은 원본 출력과 측정 시간을 사용하고 정답만 새 버전으로 채점합니다. 기존 5조건은 각 50장×3회이며, 객체 종류 추가 조건은 50장×1회입니다.</p><p>사람·장비·경로 3항목과 시야까지 포함한 4항목 점수를 구분합니다. 객체 종류 추가 조건은 질문과 출력도 바뀌었으므로 RAG 효과만의 비교로 해석하지 않습니다.</p><p><b>경로 정답: 열림 43장, 막힘 의심 7장.</b> 항상 열림을 출력해도 86%가 되므로 막힘 재현율도 함께 확인해야 합니다.</p><div class="scroll"><table><tr><th>조건</th><th>사람</th><th>장비</th><th>시야</th><th>경로</th><th>3항목 일치율</th><th>4항목 일치율</th><th>3항목 모두 일치</th><th>막힘 재현율</th><th>평균 지연</th></tr>{''.join(table)}</table></div><p><a href="{link(PROJECT/'data/evaluation50_states_confirmed_20261014/annotations.json')}">확정 상태 정답 JSON</a> · <a href="summary.json">전체 평가 JSON</a></p><p>아래 사진별 표는 각 조건의 1회차 실제 출력입니다. 전체 사진에는 YOLO·크롭을 사용하지 않았으며 기존 YOLO 조건은 비교 이력에 포함했습니다. 시간에는 모델 로딩·IPC·ACS가 포함되지 않습니다.</p></div>{''.join(cards)}</main></html>'''
    (output/'index.html').write_text(page, encoding='utf-8')


if __name__ == '__main__':
    main()
