"""수동 crop의 종류 진단을 기존 4개 상태와 분리해 집계하고 사진별 변화를 확인한다."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', type=Path, required=True)
    args = parser.parse_args()
    source = PROJECT / 'data/rag_reference_draft_20261013/manifest.json'
    manifest = json.loads(source.read_text(encoding='utf-8'))
    entries = {e['id']: e for e in manifest['images'] if e['role'] == 'query'}
    documents, records, summary = {}, {}, {}
    fingerprints = []
    for count in (0, 1, 3):
        doc = json.loads((args.result_dir / f'refs{count}/predictions.json').read_text(encoding='utf-8'))
        assert doc['manifest_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
        fingerprint = {k: doc[k] for k in ['model_id', 'revision', 'precision', 'prompt', 'guide', 'max_image_tokens', 'max_image_tokens_per_image', 'max_input_len', 'max_new_tokens', 'manifest_sha256']}
        fingerprints.append(fingerprint)
        assert len(doc['predictions']) == 10
        rows = {r['query_id']: r for r in doc['predictions']}
        assert set(rows) == set(entries)
        for key, row in rows.items():
            assert row['success'] and row['finish_reason'] == 'stop'
            assert row['image_sha256'] == entries[key]['crop_sha256']
            assert row['expected_category'] == entries[key]['class_name']
            assert row['matched'] == (row['category'] == entries[key]['class_name'])
            assert json.loads(row['response']) == {'category': row['category']}
            assert len(row['reference_ids']) == count
        times = [r['latency_ms'] for r in rows.values() if not r['warmup']]
        summary[str(count)] = {'correct': sum(r['matched'] for r in rows.values()), 'n': 10,
                               'pipeline_success': sum(r['success'] for r in rows.values()),
                               'latency_excluding_first': {'n': len(times), 'mean_ms': float(np.mean(times)), 'p95_ms': float(np.percentile(times, 95))},
                               'per_class': {c: {'correct': sum(r['matched'] for r in rows.values() if r['expected_category'] == c),
                                                 'n': sum(r['expected_category'] == c for r in rows.values())} for c in manifest['reference_object_classes']}}
        documents[count] = doc
        records[count] = rows
    assert all(f == fingerprints[0] for f in fingerprints)
    for count in (1, 3):
        summary[str(count)]['vs_baseline'] = {'improved_ids': [key for key in entries if not records[0][key]['matched'] and records[count][key]['matched']],
                                            'worsened_ids': [key for key in entries if records[0][key]['matched'] and not records[count][key]['matched']]}
    result = {'scope': 'manual crop category diagnostic; 10 images, 2 per class; one pass per condition; no scene states/events',
              'conditions': summary, 'settings_identical_except_reference_materials': True,
              'verified_predictions': 30, 'fingerprint': fingerprints[0],
              'limitations': ['Same source/venue AMR references; not independent environment validation',
                              'Manual ROI crop, not live detector performance', 'Category latency excludes 4-state output/events, ROI creation and IPC/ACS']}
    (args.result_dir / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    def link(path):
        return html.escape(Path(os.path.relpath(path, args.result_dir)).as_posix(), quote=True)
    labels = {'forklift': '지게차', 'palletjack': '팔레트잭', 'cart': '카트', 'AMR': 'AMR', 'person': '사람', 'unknown': '불명'}
    cards = []
    for key, entry in entries.items():
        path = source.parent / entry['crop_file']
        values = ''.join(f'<td class="{"good" if records[c][key]["matched"] else "bad"}">{labels[records[c][key]["category"]]}</td>' for c in (0, 1, 3))
        ids = ' / '.join(f'{c}장: {", ".join(records[c][key]["reference_ids"]) or "없음"}' for c in (0, 1, 3))
        cards.append(f'<article><h3>{key} · 정답 {labels[entry["class_name"]]}</h3><div class="row"><a href="{link(path)}" target="_blank"><img src="{link(path)}"></a><div><table><tr><th>RAG 없음</th><th>참고 1장</th><th>참고 3장</th></tr><tr>{values}</tr></table><p>{ids}</p></div></div></article>')
    table_rows = ''.join(f'<tr><td>{"RAG 없음" if c == 0 else f"참고 {c}장"}</td><td>{summary[str(c)]["correct"]}/10</td><td>{summary[str(c)]["latency_excluding_first"]["mean_ms"] / 1000:.3f}s</td></tr>' for c in (0, 1, 3))
    document = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RAG 객체 종류 진단</title><style>body{{font-family:"Malgun Gothic",sans-serif;background:#eef2f6;color:#18243b}}main{{max-width:1100px;margin:auto;padding:20px}}article,.summary{{background:white;padding:20px;border-radius:12px;margin:20px 0}}.row{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}img{{width:100%;height:260px;object-fit:contain}}table{{border-collapse:collapse}}th,td{{padding:12px 20px;text-align:left;border-bottom:1px solid #dfe5ee}}.good{{color:#207346}}.bad{{color:#ad542a}}p{{line-height:1.6}}a{{color:#174c87}}@media(max-width:750px){{.row{{grid-template-columns:1fr}}}}</style><main><h1>객체 crop 10장 · VLM 종류 판정 진단</h1><div class="summary"><table><tr><th>조건</th><th>종류 정답</th><th>평균 진단 시간</th></tr>{table_rows}</table><p>AMR Q07·Q08은 RAG 없음에서 unknown, 참고 1장/3장에서 AMR로 바뀌었습니다. Q04 팔레트잭은 세 조건 모두 틀렸습니다.</p><p>종류별 2장의 수동 crop, 조건별 1회입니다. AMR는 동일 출처·장소의 참고 사진입니다. 기존 사람·장비·시야·경로 4필드 결과와 별도 실험이며 이 진단 시간에는 그 상태 출력·AI Event·ROI 탐지 시간이 포함되지 않습니다. 평균은 각 조건 첫 요청을 제외한 9건입니다.</p><a href="summary.json">검증한 진단 요약</a> · <a href="../rag_vlm_comparison_20261013/index.html">기존 4개 상태 비교</a></div>{''.join(cards)}</main></html>'''
    (args.result_dir / 'index.html').write_text(document, encoding='utf-8')
    print(json.dumps(result['conditions'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
