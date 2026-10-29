"""YOLO 없는 전체 사진 RAG를 기존 ROI와 같은 날·같은 장비에서 비교한다."""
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
from evaluation.run_rag_comparison import stats, states, FIELDS

CONDITIONS = [('none', 0), ('yolo1', 1), ('whole1', 1), ('yolo3', 3), ('whole3', 3)]
LABELS = {'none': 'RAG 없음', 'yolo1': 'YOLO crop · 참고 1장', 'yolo3': 'YOLO crop · 참고 3장',
          'whole1': '전체 사진 · 참고 1장', 'whole3': '전체 사진 · 참고 3장'}
HISTORICAL = PROJECT / 'results/rag_vlm_comparison_20261013'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def summarize(output, passes):
    annotations = read(PROJECT / 'data/evaluation50/annotations_draft.json')
    expected = {r['number']: r['expected_states'] for r in annotations['images']}
    old = read(HISTORICAL / 'summary.json')
    fingerprint = old['fingerprint']
    documents, conditions, pairs = {}, {}, []
    for name, count in CONDITIONS:
        all_rows, reviews = [], []
        for p in range(1, passes + 1):
            folder = output / f'{name}_pass{p}'
            doc = read(folder / 'predictions.json')
            # 이전 결과와도 같은 프롬프트·모델·토큰 한도인지 확인한다.
            for key, value in fingerprint.items():
                actual = doc[key]
                if isinstance(actual, tuple):
                    actual = list(actual)
                if actual != value:
                    raise ValueError(f'Historical fingerprint mismatch: {name}/{p}/{key}')
            if len(doc['predictions']) != 50 or not all(r.get('pipeline_success') for r in doc['predictions']):
                raise ValueError(f'Incomplete condition {name}/{p}')
            doc.setdefault('model', doc['model_id'])
            review = compare_state_references(doc, annotations)
            if review['identity_verified_count'] != 50:
                raise ValueError('Image identity mismatch')
            write(folder / 'review.json', review)
            documents[name, p] = doc
            all_rows.extend(doc['predictions'])
            reviews.append(review)
        conditions[name] = {
            'label': LABELS[name], 'references': count, 'requests': len(all_rows),
            'pipeline_success': sum(r['pipeline_success'] for r in all_rows),
            'field_matches': {f: sum(r['field_counts'][f]['matched'] for r in reviews) for f in FIELDS},
            'all_field_matches': sum(r['field_counts'][f]['matched'] for r in reviews for f in FIELDS),
            'all_field_denominator': len(all_rows) * 4,
            'exact_images': sum(r['exact_images'] for r in reviews),
            'pipeline_latency_all': stats([r['pipeline_latency_ms'] for r in all_rows]),
            'pipeline_latency_excluding_first': stats([r['pipeline_latency_ms'] for r in all_rows if not r['warmup']]),
            'retrieval_latency': stats([r['retrieval_ms'] for r in all_rows if not r['warmup']]),
            'chat_latency': stats([r['chat_ms'] for r in all_rows if not r['warmup']]),
            'under_1_second': sum(r['pipeline_latency_ms'] <= 1000 for r in all_rows),
            'repeat_responses_consistent': all(len({next(r for r in documents[name, p]['predictions'] if r['image_number'] == n)['response'] for p in range(1, passes + 1)}) == 1 for n in expected),
            'query_mode': 'whole_scene_letterbox' if name.startswith('whole') else ('offline_yolo_roi' if count else 'none')}
        if name.startswith('whole'):
            conditions[name]['repeat_retrieval_consistent'] = all(len({tuple(m['reference_id'] for m in next(r for r in documents[name, p]['predictions'] if r['image_number'] == n)['references']) for p in range(1, passes + 1)}) == 1 for n in expected)
    for name, count in CONDITIONS[1:]:
        for before_name in (['none', f'yolo{count}'] if name.startswith('whole') else ['none']):
            selected = []
            latency_delta = []
            for p in range(1, passes + 1):
                before_rows = {r['image_number']: r for r in documents[before_name, p]['predictions']}
                for after in documents[name, p]['predictions']:
                    n = after['image_number']; before = before_rows[n]
                    a, b = states(before), states(after)
                    for f in FIELDS:
                        row = {'condition': name, 'compared_to': before_name, 'pass': p, 'image_number': n, 'field': f,
                               'expected': expected[n][f], 'before': a[f], 'after': b[f],
                               'changed': a[f] != b[f], 'improved': a[f] != expected[n][f] and b[f] == expected[n][f],
                               'worsened': a[f] == expected[n][f] and b[f] != expected[n][f],
                               'before_ms': before['pipeline_latency_ms'], 'after_ms': after['pipeline_latency_ms'],
                               'delta_ms': after['pipeline_latency_ms'] - before['pipeline_latency_ms']}
                        selected.append(row); pairs.append(row)
                    if not after['warmup'] and not before['warmup']:
                        latency_delta.append(after['pipeline_latency_ms'] - before['pipeline_latency_ms'])
            conditions[name]['vs_' + before_name] = {
                'changed_fields': sum(r['changed'] for r in selected), 'improved_fields': sum(r['improved'] for r in selected),
                'worsened_fields': sum(r['worsened'] for r in selected), 'paired_latency_delta_excluding_first': stats(latency_delta)}
    history = {}
    for name, count in [('none', 0), ('yolo1', 1), ('yolo3', 3)]:
        old_doc = read(HISTORICAL / f'refs{count}_pass1/predictions.json')
        a = {r['image_number']: r for r in old_doc['predictions']}
        current = documents[name, 1]['predictions']
        history[name] = {'historical_metrics': old['conditions'][str(count)],
                         'same_responses': sum(r['response'] == a[r['image_number']]['response'] for r in current),
                         'historical_images': 50,
                         'steady_mean_latency_change_ms': conditions[name]['pipeline_latency_excluding_first']['mean_ms'] - old['conditions'][str(count)]['pipeline_latency_excluding_first']['mean_ms']}
    summary = {'passes': passes, 'images_per_condition_per_pass': 50, 'conditions': conditions,
               'historical_comparison': history, 'fingerprint': fingerprint,
               'annotation_sha256': hashlib.sha256((PROJECT / 'data/evaluation50/annotations_draft.json').read_bytes()).hexdigest(),
               'jetson_measured': True, 'full_live_pipeline_measured': False,
               'scope': 'same approved development four-state dataset, not five-category or independent field accuracy',
               'query_preprocessing': 'whole: bilinear fit256 + RGB128 padding; YOLO: original ROI + standard CenterCrop256',
               'reference_index_unchanged': True, 'reference_count_in_storage': 25,
               'latency_scope': 'file read/hash + retrieval per call + scene/reference input + VLM + semantic/events; model loading/preview writes/IPC/ACS excluded',
               'yolo_latency_note': 'YOLO conditions use offline PC crops; detector time excluded, so live total savings are not measured',
               'interpretation_note': 'Whole-vs-ROI also changes query preprocessing; this experiment compares deployed policies, not cropping alone.'}
    write(output / 'summary.json', summary)
    write(output / 'judgment_changes.json', pairs)
    with (output / 'judgment_changes.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0])); writer.writeheader(); writer.writerows(pairs)
    render(output, summary, documents, expected)
    print(json.dumps({n: {'field_matches': c['all_field_matches'], 'exact': c['exact_images'], 'mean_ms': c['pipeline_latency_excluding_first']['mean_ms']} for n, c in conditions.items()}, ensure_ascii=False), flush=True)


def render(output, summary, documents, expected):
    def link(path):
        return html.escape(Path(os.path.relpath(path, output)).as_posix(), quote=True)
    rows, cards = [], []
    records = {name: {r['image_number']: r for r in documents[name, 1]['predictions']} for name, _ in CONDITIONS}
    references = {r['reference_id']: r for r in read(PROJECT / 'data/rag_index_mobileclip2_s0_20261013/index.json')['references']}
    manifest = read(PROJECT / 'data/evaluation50/manifest.json')
    files = {r['number']: PROJECT / 'data/evaluation50' / r['file'] for r in manifest['images']}
    for name, _ in CONDITIONS:
        c = summary['conditions'][name]; latency = c['pipeline_latency_excluding_first']
        rows.append(f'<tr><td>{LABELS[name]}</td><td>{c["all_field_matches"]}/{c["all_field_denominator"]} ({100*c["all_field_matches"]/c["all_field_denominator"]:.1f}%)</td><td>{c["exact_images"]}/{c["requests"]}</td><td>{latency["mean_ms"]/1000:.3f}s</td><td>{latency["p95_ms"]/1000:.3f}s</td><td>{c["retrieval_latency"]["mean_ms"]:.1f}ms</td></tr>')
    for n in sorted(expected):
        field_rows = []
        for f in FIELDS:
            cells = ''.join(f'<td class="{"good" if states(records[name][n])[f] == expected[n][f] else "bad"}">{states(records[name][n])[f]}</td>' for name, _ in CONDITIONS)
            field_rows.append(f'<tr><td>{f}</td><td>{expected[n][f]}</td>{cells}</tr>')
        examples = []
        for name in ['yolo1', 'whole1', 'yolo3', 'whole3']:
            photos = []
            for m in records[name][n]['references']:
                ref = references[m['reference_id']]
                path = PROJECT / 'data/rag_index_mobileclip2_s0_20261013' / ref['image_file']
                photos.append(f'<a href="{link(path)}" target="_blank"><img src="{link(path)}"><span>{m["reference_id"]} {m["class_name"]} {m["cosine_similarity"]:.3f}</span></a>')
            examples.append(f'<div><b>{LABELS[name]}</b><div class="refs">{"".join(photos)}</div></div>')
        preview = output / 'whole3_pass1' / records['whole3'][n]['query_preview']
        crop = PROJECT / f'data/rag_yolo_rois_20261013/crops/{n}.png'
        changed = any(states(records[name][n]) != states(records['none'][n]) for name, _ in CONDITIONS[1:])
        timings = ' / '.join(f'{LABELS[name]} {records[name][n]["pipeline_latency_ms"]/1000:.3f}s' for name, _ in CONDITIONS)
        cards.append(f'<article data-changed="{str(changed).lower()}"><h2>{n:02d}</h2><div class="images"><a href="{link(files[n])}" target="_blank"><img src="{link(files[n])}"><span>VLM 현재 장면: 모든 조건 동일한 원본</span></a><a href="{link(crop)}" target="_blank"><img src="{link(crop)}"><span>기존 YOLO 검색 입력</span></a><a href="{link(preview)}" target="_blank"><img src="{link(preview)}"><span>전체 사진 검색 입력: 가장자리 보존·여백</span></a></div><div class="scroll"><table><tr><th>상태</th><th>개발용 정답</th>{"".join(f"<th>{LABELS[name]}</th>" for name,_ in CONDITIONS)}</tr>{"".join(field_rows)}</table></div><p>{timings}</p><details><summary>실제로 VLM에 전달한 참고 사진</summary>{"".join(examples)}</details></article>')
    header = ''.join(rows)
    document = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>YOLO 없이 전체 사진 RAG 비교</title><style>body{{font-family:"Malgun Gothic",sans-serif;background:#edf2f6;color:#18243b;margin:0}}main{{max-width:1400px;margin:auto;padding:24px}}article,.summary{{background:white;border-radius:12px;padding:20px;margin:20px 0}}p{{line-height:1.6}}table{{border-collapse:collapse;width:100%}}th,td{{padding:10px;border-bottom:1px solid #dfe5ee;text-align:left}}.good{{color:#18723f}}.bad{{color:#b04926}}.images{{display:grid;grid-template-columns:2fr 1fr 1fr;gap:12px}}img{{width:100%;height:230px;object-fit:contain}}span{{display:block;text-align:center}}a{{color:#174c87;text-decoration:none}}.refs{{display:flex;gap:12px}}.refs a{{max-width:260px}}.refs img{{height:150px}}.scroll{{overflow:auto}}article[hidden]{{display:none}}nav{{position:sticky;top:0;background:#edf2f6ee;padding:12px}}@media(max-width:850px){{.images{{grid-template-columns:1fr}}}}</style><main><h1>YOLO 없이 전체 사진 RAG 비교</h1><div class="summary"><p>Jetson Orin NX 40W · Qwen3-VL-2B FP16 · 50장 × {summary['passes']}회 × 5조건. 참고 DB 25장과 기존 프롬프트·토큰 한도를 유지했습니다.</p><div class="scroll"><table><tr><th>조건</th><th>4필드 일치</th><th>사진 전체 일치</th><th>평균</th><th>p95</th><th>검색 평균</th></tr>{header}</table></div><p>평균·p95·검색 시간은 프로세스별 첫 요청 제외. 정확도는 전체 요청 포함. 전체 사진 검색은 YOLO·객체 선택·CenterCrop을 사용하지 않고 원본 전체를 비율 유지 축소 후 회색 여백으로 채웁니다. 참고 DB의 객체 crop과 임베딩은 그대로입니다.</p><p><b>기존 YOLO 조건은 미리 만든 PC crop을 사용하므로 YOLO 실행 시간은 표에 포함되지 않습니다.</b> 모든 조건에서 VLM은 원본 장면 전체를 봅니다. 참고 이미지의 시각 캐시 재사용은 가능하며 현재 장면은 프로세스당 한 번씩 처리했습니다. 전체 사진과 ROI 비교에는 검색 전처리 차이도 포함됩니다. 반복 150건은 서로 다른 사진 150장이 아닌 같은 50장 3회이며 독립 현장 성능이 아닙니다.</p><a href="summary.json">측정 요약·이전 결과 비교</a> · <a href="judgment_changes.csv">판단 개선·악화·지연 CSV</a> · <a href="verification.json">검증 기록</a></div><nav><label><input id="changes" type="checkbox">판단 변화가 있는 사진만</label></nav>{''.join(cards)}<script>function filter(){{document.querySelectorAll('article').forEach(a=>a.hidden=document.querySelector('#changes').checked&&a.dataset.changed!=='true');}}document.querySelector('#changes').addEventListener('change',filter);filter();</script></main></html>'''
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
            offset = 2 * (p - 1) % len(CONDITIONS)
            order = CONDITIONS[offset:] + CONDITIONS[:offset]
            for name, count in order:
                folder = args.output_root / f'{name}_pass{p}'
                if folder.exists():
                    raise FileExistsError(f'Existing artifact: {folder}')
                runner = 'scripts/run_rag_whole_scene_edgellm.py' if name.startswith('whole') else 'scripts/run_rag_edgellm.py'
                command = [sys.executable, runner, '--references', str(count), '--output-dir', str(folder)]
                print(f'START {name} pass={p}', flush=True)
                started = time.perf_counter()
                with (args.output_root / f'{name}_pass{p}.log').open('w', encoding='utf-8') as log:
                    completed = subprocess.run(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
                print(f'END {name} pass={p} exit={completed.returncode} elapsed={time.perf_counter()-started:.1f}s', flush=True)
                if completed.returncode:
                    raise RuntimeError(f'Failed request: {log.name}')
                # 실패나 설정 변경을 다음 50장 실행 전에 발견한다.
                doc = read(folder / 'predictions.json')
                for key, value in read(HISTORICAL / 'summary.json')['fingerprint'].items():
                    if doc[key] != value:
                        raise ValueError(f'Fingerprint mismatch: {key}')
    summarize(args.output_root, args.passes)


if __name__ == '__main__':
    main()
