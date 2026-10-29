"""사용자 확정 종류 정답과 기존 50장 실제 출력을 읽기 전용으로 비교한다."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, default=PROJECT / 'data/evaluation50_object_types_confirmed_20261014/annotations.json')
    parser.add_argument('--score', type=Path, default=PROJECT / 'results/rag_object_types_20261014/object_types_confirmed_evaluation.json')
    parser.add_argument('--output-dir', type=Path, default=PROJECT / 'results/rag_object_types_20261014/confirmed_evaluation')
    args = parser.parse_args()
    annotation_path = args.annotations.resolve()
    prediction_path = PROJECT / 'results/rag_object_types_20261014/demo50_refs1/predictions.json'
    score_path = args.score.resolve()
    annotation = json.loads(annotation_path.read_text(encoding='utf-8'))
    predictions = json.loads(prediction_path.read_text(encoding='utf-8'))
    score = json.loads(score_path.read_text(encoding='utf-8'))
    assert annotation['approved_for_evaluation'] and all(e['approved'] for e in annotation['images'])
    output = args.output_dir.resolve()
    output.mkdir(exist_ok=True)
    references = {e['number']: e for e in annotation['images']}
    rows = {e['image_number']: e for e in predictions['predictions']}
    labels = {'AMR': 'AMR', 'cart': '카트', 'forklift': '지게차', 'palletjack': '팔레트잭', 'person': '사람', 'unknown': '미판정'}

    def link(path):
        return html.escape(Path(os.path.relpath(path, output)).as_posix(), quote=True)

    def kinds(values):
        return html.escape(' · '.join(labels[k] for k in values) or '등록 5종 없음')

    def percent(value):
        return '해당 없음' if value is None else f'{100*value:.1f}%'

    table = []
    for kind, counts in score['per_type_valid_requests'].items():
        table.append(f'<tr><th>{labels[kind]}</th><td>{counts["tp"]+counts["fn"]}</td><td>{counts["tp"]}</td><td>{counts["fn"]}</td><td>{counts["fp"]}</td><td>{percent(counts["recall"])}</td><td>{percent(counts["precision"])}</td></tr>')
    cards = []
    for detail in score['details']:
        n = detail['number']; e = references[n]; row = rows[n]
        picture = annotation_path.parent / e['file']
        assert hashlib.sha256(picture.read_bytes()).hexdigest() == e['image_sha256'] == row['image_sha256']
        assert not detail['failed'] and set(detail['expected']) == set(e['expected_object_types'])
        predicted = row['structured_result']['object_types']
        assert set(detail['predicted']) == set(predicted)
        refs = ' · '.join(r['reference_id'] + ' / ' + r['class_name'] for r in row['references'])
        status = '전체 일치' if detail['exact'] else '불일치'
        # 오류 집합이 비어 있을 때는 "대상 없음" 대신 "없음"으로 표현한다.
        errors = f'<p class="errors">누락: {kinds(detail["missing_types"]) if detail["missing_types"] else "없음"}<br>추가 출력: {kinds(detail["extra_types"]) if detail["extra_types"] else "없음"}</p>' if not detail['exact'] else ''
        cards.append(f'<article id="n{n}" data-exact="{str(detail["exact"]).lower()}"><h2>{n:02d} · {status}</h2><a href="{link(picture)}" target="_blank" rel="noopener"><img loading="lazy" src="{link(picture)}" alt="{n}번 원본 전체 사진"></a><p><b>사용자 확정 정답:</b> {kinds(e["expected_object_types"])}</p><p><b>VLM 실제 출력:</b> {kinds(predicted)}</p>{errors}<p class="small">실제 검색 참고 1장: {html.escape(refs)} · 지연 {row["latency_ms"]/1000:.2f}초</p></article>')
    exact = score['exact_type_sets']; total = score['requests']
    state_pending = annotation.get('state_annotations_status') != 'approved_for_development'
    state_status = '사람·장비·경로 상태 정답은 재검토 중입니다.' if state_pending else '사람·장비·경로 상태 정답도 사용자 검토로 확정됐습니다. 14번은 사람 미관찰이며 종류에서도 person을 제거했습니다.'
    state_page = PROJECT / ('data/evaluation50_state_review_20261014/index.html' if state_pending else 'results/evaluation50_confirmed_rescore_20261014/index.html')
    page = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>사용자 확정 객체 종류 평가 · 50장</title><style>body{{font-family:"Malgun Gothic",sans-serif;margin:0;background:#edf2f6;color:#18243b}}main{{max-width:1100px;margin:auto;padding:22px}}article,.intro{{background:white;padding:22px;margin:18px 0;border-radius:12px}}p{{line-height:1.65}}article img{{width:100%;max-height:640px;object-fit:contain}}table{{width:100%;border-collapse:collapse}}td,th{{padding:10px;border:1px solid #d3dce6;text-align:center}}.errors{{color:#9d2c1e}}.small{{color:#536478;font-size:14px}}nav{{position:sticky;top:0;background:#edf2f6f5;padding:12px}}article[hidden]{{display:none}}.scroll{{overflow-x:auto}}h2{{scroll-margin-top:80px}}@media(max-width:600px){{main{{padding:8px}}article,.intro{{padding:14px}}}}</style><main><h1>사용자 확정 객체 종류 평가 · 50장</h1><div class="intro"><p><b>종류 목록 전체 일치: {exact}/{total}장 ({100*exact/total:.1f}%)</b></p><p>한 사진에서 필요한 모든 종류가 맞고, 불필요한 종류를 추가하지 않아야 전체 일치입니다. 미판정(unknown) 표시도 목록 일치에 포함합니다. 종류별 표는 등록 5종의 누락과 오탐을 따로 집계합니다.</p><p>새 추론 없이 기존 Jetson 실행(전체 사진·YOLO 없음·참고 1장)을 사용자 수정 정답으로 채점했습니다. 종류 정답은 확정됐습니다. {state_status} RAG 없는 같은 객체 종류 출력과의 성능 비교는 아직 수행하지 않았습니다.</p><div class="scroll"><table><tr><th>종류</th><th>정답 사진 수</th><th>종류 맞힘</th><th>누락</th><th>오탐</th><th>재현율</th><th>정밀도</th></tr>{''.join(table)}</table></div><p class="small">재현율: 실제 있는 사진 중 해당 종류를 출력한 비율. 정밀도: 해당 종류를 출력한 사진 중 실제로 있던 비율. 추론/형식 실패 {score['failed_requests']}장. 종류·존재 상태의 모순을 후처리로 고치지 않고, 실제 출력한 종류 목록을 그대로 채점했습니다.</p><p><a href="{link(annotation_path)}">확정 종류 정답 JSON</a> · <a href="{link(score_path)}">사진별 평가 JSON</a> · <a href="{link(state_page)}">사람·장비·경로 상태 결과</a></p></div><nav><label><input id="errors_only" type="checkbox"> 불일치 사진만 보기 ({total-exact}장)</label></nav>{''.join(cards)}<script>document.querySelector('#errors_only').onchange=()=>{{const errorsOnly=document.querySelector('#errors_only').checked;document.querySelectorAll('article').forEach(a=>a.hidden=errorsOnly&&a.dataset.exact==='true');}};</script></main></html>'''
    (output / 'index.html').write_text(page, encoding='utf-8')
    provenance = {
        'annotations_sha256': hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
        'predictions_sha256': hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
        'score_sha256': hashlib.sha256(score_path.read_bytes()).hexdigest(),
        'scoring_uses_user_confirmed_annotations': True, 'new_inference_performed': False,
        'object_type_corrected_images': len({e['number'] for e in annotation['user_corrections'] + annotation.get('additional_user_corrections', [])}),
        'object_type_approved_images': 50, 'state_rereview_pending': state_pending,
        'exact_type_sets': exact, 'requests': total,
    }
    (output / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(provenance, ensure_ascii=False))


if __name__ == '__main__':
    main()
