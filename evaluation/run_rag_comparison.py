"""동일한 50장을 RAG 없음·참고 1장·3장으로 독립 프로세스 실행하고 정답과 비교한다."""
import argparse
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from evaluation.evaluate_results import compare_state_references

FIELDS = ['people', 'equipment', 'visibility', 'path']
CONDITIONS = [0, 1, 3]


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return None
    return {'n': len(values), 'mean_ms': float(values.mean()), 'p95_ms': float(np.percentile(values, 95)),
            'min_ms': float(values.min()), 'max_ms': float(values.max())}


def states(result):
    return {field: result.get('structured_result', {}).get(field, 'failed') for field in FIELDS}


def summarize(output, passes):
    """추론에 전달하지 않은 개발용 정답으로 같은 사진의 개선·악화를 비교한다."""
    annotations = json.loads((PROJECT / 'data/evaluation50/annotations_draft.json').read_text(encoding='utf-8'))
    expected = {r['number']: r for r in annotations['images']}
    documents, reviews, conditions, pairs = {}, {}, {}, []
    for count in CONDITIONS:
        all_rows, review_list = [], []
        for pass_number in range(1, passes + 1):
            folder = output / f'refs{count}_pass{pass_number}'
            document = json.loads((folder / 'predictions.json').read_text(encoding='utf-8'))
            document.setdefault('model', document['model_id'])
            review = compare_state_references(document, annotations)
            review['limitations'] = ['사용자 확인 개발용 상태 기준이며 독립 현장·주행 안전 성능이 아님',
                                     'RAG 포함 VLM 비교. YOLO ROI는 PC에서 미리 생성했고 해당 시간은 Jetson 지연에서 제외']
            (folder / 'review.json').write_text(json.dumps(review, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            documents[count, pass_number] = document
            reviews[count, pass_number] = review
            all_rows.extend(document['predictions'])
            review_list.append(review)
        conditions[str(count)] = {'requests': len(all_rows), 'pipeline_success': sum(bool(r.get('pipeline_success')) for r in all_rows),
                                 'field_matches': {f: sum(review['field_counts'][f]['matched'] for review in review_list) for f in FIELDS},
                                 'field_denominator': len(all_rows),
                                 'all_field_matches': sum(review['field_counts'][f]['matched'] for review in review_list for f in FIELDS),
                                 'all_field_denominator': len(all_rows) * 4,
                                 'exact_images': sum(review['exact_images'] for review in review_list),
                                 'pipeline_latency_all': stats([r['pipeline_latency_ms'] for r in all_rows]),
                                 'pipeline_latency_excluding_first': stats([r['pipeline_latency_ms'] for r in all_rows if not r['warmup']]),
                                 'under_1_second': sum(r['pipeline_latency_ms'] <= 1000 for r in all_rows),
                                 'retrieval_latency': stats([r['retrieval_ms'] for r in all_rows]),
                                 'chat_latency': stats([r.get('chat_ms', 0) for r in all_rows]),
                                 'first_requests_ms': [r['pipeline_latency_ms'] for r in all_rows if r['warmup']],
                                 'repeat_responses_consistent': all(len({next(r for r in documents[count, p]['predictions'] if r['image_number'] == n)['response'] for p in range(1, passes + 1)}) == 1 for n in expected)}
    fingerprint_keys = ['model_id', 'revision', 'precision', 'max_image_tokens', 'max_image_tokens_per_image', 'max_input_len',
                        'max_new_tokens', 'temperature', 'seed', 'path_assessment', 'prompt_variant', 'prompt', 'guided_decoding', 'manifest_sha256']
    fingerprints = [{k: d[k] for k in fingerprint_keys} for d in documents.values()]
    if any(f != fingerprints[0] for f in fingerprints):
        raise ValueError('Model/prompt/image/token settings differ across conditions')
    for count in [1, 3]:
        improved = worsened = changed = unchanged = 0
        for p in range(1, passes + 1):
            baseline = {r['image_number']: r for r in documents[0, p]['predictions']}
            for result in documents[count, p]['predictions']:
                number = result['image_number']
                before, after = states(baseline[number]), states(result)
                for field in FIELDS:
                    truth = expected[number]['expected_states'][field]
                    different = before[field] != after[field]
                    better = before[field] != truth and after[field] == truth
                    worse = before[field] == truth and after[field] != truth
                    changed += int(different)
                    unchanged += int(not different)
                    improved += int(better)
                    worsened += int(worse)
                    pairs.append({'pass': p, 'references': count, 'image_number': number, 'field': field,
                                  'expected': truth, 'baseline': before[field], 'rag': after[field],
                                  'changed': different, 'improved': better, 'worsened': worse,
                                  'baseline_ms': baseline[number]['pipeline_latency_ms'],
                                  'rag_ms': result['pipeline_latency_ms'],
                                  'additional_ms': result['pipeline_latency_ms'] - baseline[number]['pipeline_latency_ms']})
        selected = [r for r in pairs if r['references'] == count and r['field'] == 'people']
        conditions[str(count)]['vs_baseline'] = {'changed_fields': changed, 'unchanged_fields': unchanged,
                                               'improved_fields': improved, 'worsened_fields': worsened,
                                               'changed_but_still_wrong_fields': changed - improved - worsened,
                                               'paired_additional_latency': stats([r['additional_ms'] for r in selected])}
    summary = {'passes': passes, 'images_per_condition_per_pass': 50, 'conditions': conditions,
               'settings_identical_except_reference_materials': True, 'fingerprint': fingerprints[0],
               'annotation_sha256': hashlib.sha256((PROJECT / 'data/evaluation50/annotations_draft.json').read_bytes()).hexdigest(),
               'scope': 'four development state fields, not object category accuracy or navigation safety',
               'latency_scope': 'Jetson retrieval + scene/reference image input + VLM + semantic/internal AI Events; offline PC YOLO excluded',
               'full_live_pipeline_measured': False, 'jetson_measured': True,
               'reference_visual_cache': 'static reference media may be reused; each current scene once per fresh condition process',
               'comparison_note': '현재 장면은 동일하며 참고 이미지·설명 토큰 증가는 RAG의 추가 비용으로 측정한다.'}
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output / 'judgment_changes.json').write_text(json.dumps(pairs, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with (output / 'judgment_changes.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    render_review(output, summary, documents, expected)
    print(json.dumps(summary['conditions'], ensure_ascii=False, indent=2))


def render_review(output, summary, documents, expected):
    def link(path):
        return html.escape(Path(os.path.relpath(path, output)).as_posix(), quote=True)
    manifest = json.loads((PROJECT / 'data/evaluation50/manifest.json').read_text(encoding='utf-8'))
    files = {r['number']: PROJECT / 'data/evaluation50' / r['file'] for r in manifest['images']}
    refs = json.loads((PROJECT / 'data/rag_index_mobileclip2_s0_20261013/index.json').read_text(encoding='utf-8'))['references']
    ref_map = {r['reference_id']: r for r in refs}
    records = {c: {r['image_number']: r for r in documents[c, 1]['predictions']} for c in CONDITIONS}
    titles = {'people': '사람', 'equipment': '운반장비', 'visibility': '시야', 'path': '이동 공간'}
    labels = {'present': '있음', 'not_observed': '미관찰', 'unknown': '불명', 'clear': 'clear', 'limited': '제한',
              'blocked_suspected': '차단 의심', 'unavailable': '판독 불가', 'failed': '실패'}
    table_rows = []
    for count in CONDITIONS:
        c = summary['conditions'][str(count)]
        latency = c['pipeline_latency_excluding_first']
        table_rows.append(f'<tr><td>{"RAG 없음" if count == 0 else f"참고 {count}장"}</td><td>{c["all_field_matches"]}/{c["all_field_denominator"]}</td><td>{c["exact_images"]}/{c["requests"]}</td><td>{latency["mean_ms"] / 1000:.3f}s</td><td>{latency["p95_ms"] / 1000:.3f}s</td><td>{c["under_1_second"]}/{c["requests"]}</td></tr>')
    cards = []
    for number in sorted(expected):
        values = {c: states(records[c][number]) for c in CONDITIONS}
        changed = any(values[c] != values[0] for c in [1, 3])
        fields = []
        for field in FIELDS:
            truth = expected[number]['expected_states'][field]
            cells = ''.join(f'<td class="{"good" if values[c][field] == truth else "bad"}">{html.escape(labels.get(values[c][field], values[c][field]))}</td>' for c in CONDITIONS)
            fields.append(f'<tr><td>{titles[field]}</td><td>{labels.get(truth, truth)}</td>{cells}</tr>')
        examples = []
        for match in records[3][number].get('references', []):
            ref = ref_map[match['reference_id']]
            path = PROJECT / 'data/rag_index_mobileclip2_s0_20261013' / ref['image_file']
            examples.append(f'<a href="{link(path)}" target="_blank"><img src="{link(path)}"><span>{ref["reference_id"]} · {ref["class_name"]} · {match["cosine_similarity"]:.3f}</span></a>')
        timing = ' / '.join(f'{c}장 {records[c][number]["pipeline_latency_ms"] / 1000:.3f}s' for c in CONDITIONS)
        crop = PROJECT / f'data/rag_yolo_rois_20261013/crops/{number}.png'
        cards.append(f'<article data-changed="{str(changed).lower()}"><h3>{number:02d} · {"판단 변화 있음" if changed else "동일 판단"}</h3><div class="scene"><a href="{link(files[number])}" target="_blank"><img src="{link(files[number])}"><span>현재 장면</span></a><div><table><tr><th>상태</th><th>개발용 정답</th><th>없음</th><th>1장</th><th>3장</th></tr>{"".join(fields)}</table><p>{timing}</p><p>검색 ROI: {html.escape(records[3][number]["roi_method"])}</p><a href="{link(crop)}" target="_blank">검색 입력 crop 확인</a></div></div><details><summary>참고 3장 입력의 실제 검색 후보</summary><div class="references">{"".join(examples)}</div></details></article>')
    document = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RAG와 VLM 비교</title><style>body{{font-family:"Malgun Gothic",sans-serif;background:#eef2f6;color:#18243b;margin:0}}main{{max-width:1250px;margin:auto;padding:24px}}article,.summary{{background:white;border-radius:12px;padding:20px;margin:20px 0}}p{{line-height:1.6}}table{{border-collapse:collapse}}th,td{{padding:9px 16px;text-align:left;border-bottom:1px solid #dfe5ee}}.good{{color:#207346}}.bad{{color:#ad542a}}.scene{{display:grid;grid-template-columns:1fr 1.2fr;gap:16px}}.scene img{{width:100%;height:260px;object-fit:contain}}a{{color:#174c87;text-decoration:none}}span{{display:block;text-align:center}}.references{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}.references img{{width:100%;height:180px;object-fit:contain}}article[hidden]{{display:none}}nav{{position:sticky;top:0;background:#eef2f6ef;padding:12px}}@media(max-width:850px){{.scene{{grid-template-columns:1fr}}th,td{{padding:8px}}}}</style><main><h1>RAG 없음 · 참고 1장 · 참고 3장 비교</h1><div class="summary"><p>Jetson Orin NX · 기존 Qwen3-VL-2B FP16 · 사람/운반장비/시야/이동 공간 4필드 · 50장 × {summary['passes']}회차</p><table><tr><th>조건</th><th>필드 일치</th><th>4필드 전체 일치</th><th>평균</th><th>p95</th><th>1초 이하</th></tr>{''.join(table_rows)}</table><p>평균·p95는 프로세스별 첫 요청을 제외합니다. 1초 이하 개수와 상태 점수에는 전체 요청을 포함합니다. 아래 사진별 결과는 첫 회차입니다. 참고 이미지와 설명은 현재 장면과 구분하여 전달했습니다.</p><p><b>YOLO ROI는 PC에서 미리 생성했습니다. 표의 시간은 Jetson 검색·VLM·구조화까지이며 실제 YOLO 실행·IPC·ACS 시간을 포함하지 않습니다.</b><br>객체 종류 ID를 출력하지 않는 기존 4필드 비교이며 카트/AMR 종류 정확도 개선을 직접 검증한 것은 아닙니다. 정답과 사진은 반복 사용하는 개발 세트입니다.</p><a href="summary.json">측정 요약</a> · <a href="judgment_changes.csv">개선·악화·추가 지연 CSV</a></div><nav><label><input id="changes" type="checkbox" checked> 판단이 바뀐 사진만 보기</label></nav>{''.join(cards)}<script>function filter(){{document.querySelectorAll('article').forEach(a=>a.hidden=document.querySelector('#changes').checked&&a.dataset.changed!=='true');}}document.querySelector('#changes').addEventListener('change',filter);filter();</script></main></html>'''
    (output / 'index.html').write_text(document, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--passes', type=int, default=3)
    parser.add_argument('--phase', choices=['run', 'summarize'], default='run')
    args = parser.parse_args()
    if args.phase == 'run':
        args.output_root.mkdir(parents=True, exist_ok=True)
        for p in range(1, args.passes + 1):
            # 열·캐시 준비 상태가 한 조건에만 유리하지 않도록 회차별 조건 순서를 순환한다.
            offset = (p - 1) % 3
            order = CONDITIONS[offset:] + CONDITIONS[:offset]
            for count in order:
                folder = args.output_root / f'refs{count}_pass{p}'
                command = [sys.executable, 'scripts/run_rag_edgellm.py', '--references', str(count), '--output-dir', str(folder)]
                if folder.exists():
                    raise FileExistsError(f'Existing comparison artifact: {folder}')
                print(f'START refs={count} pass={p}', flush=True)
                started = time.perf_counter()
                with (args.output_root / f'refs{count}_pass{p}.log').open('w', encoding='utf-8') as log:
                    completed = subprocess.run(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
                print(f'END refs={count} pass={p} exit={completed.returncode} elapsed={time.perf_counter()-started:.1f}s', flush=True)
                if completed.returncode != 0:
                    raise RuntimeError(f'Comparison request failed; inspect {log.name}')
    summarize(args.output_root, args.passes)


if __name__ == '__main__':
    main()
