"""별도 개발용 사진으로 참고 검색을 검증하고 VLM과 분리해 지연을 측정한다."""
import argparse
from collections import Counter
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.rag import ReferenceIndex
from src.rag_encoder import MobileCLIPImageEncoder


def statistics(values):
    values = np.asarray(values, dtype=np.float64)
    return {'n': len(values), 'mean_ms': float(values.mean()), 'median_ms': float(np.median(values)),
            'p95_ms': float(np.percentile(values, 95)), 'min_ms': float(values.min()), 'max_ms': float(values.max())}


def retrieval_metrics(rows):
    return {'n': len(rows), 'top1_category_hits': sum(r['top1_category_hit'] for r in rows),
            'top3_category_hits': sum(r['top3_category_hit'] for r in rows),
            'top1_category_rate': sum(r['top1_category_hit'] for r in rows) / len(rows),
            'top3_category_rate': sum(r['top3_category_hit'] for r in rows) / len(rows)}


def render_review(destination, summary, first_pass, manifest_root, index):
    """테스트 입력과 실제 상위 검색 사진을 나란히 보여주는 오프라인 화면을 만든다."""
    def link(path):
        return html.escape(Path(os.path.relpath(path, destination)).as_posix(), quote=True)

    def photo(path, label):
        return f'<a href="{link(path)}" target="_blank"><img src="{link(path)}" alt="{html.escape(label)}"><span>{html.escape(label)}</span></a>'

    cards = []
    labels = {'forklift': '지게차', 'palletjack': '팔레트잭', 'cart': '카트', 'AMR': 'AMR', 'person': '사람', 'pallet': '팔레트 영역'}
    for row in first_pass:
        mode = row['input_mode']
        negative = row['role'] == 'negative'
        verdict = '미등록 대상 · 자동 거절 미구현' if negative else ('Top-1 일치' if row['top1_category_hit'] else 'Top-3에 포함' if row['top3_category_hit'] else 'Top-3에 목표 종류 없음')
        query_path = manifest_root / row['input_file']
        tiles = [photo(query_path, f'입력 {row["query_id"]} · {labels[row["target_class"]]}')]
        for match in row['matches'][:3]:
            tiles.append(photo(index.directory / match['image_file'],
                               f'{match["rank"]}위 {match["reference_id"]} · {labels[match["class_name"]]} · {match["cosine_similarity"]:.4f}'))
        status = 'negative' if negative else 'hit' if row['top1_category_hit'] else 'miss'
        cards.append(f'<article data-mode="{mode}" data-status="{status}"><h3>{row["query_id"]} · {"객체 crop" if mode == "crop" else "전체 장면"} <small>{verdict}</small></h3><div class="tiles">{"".join(tiles)}</div><p>첫 측정 검색 준비 {row["timings"]["retrieval_total_ms"]:.2f} ms · 코사인 점수는 확률이 아닙니다.</p></article>')
    crop = summary['crop_query_metrics']
    scene = summary['whole_scene_selected_target_metrics']
    latency = summary['crop_query_latency']['retrieval_total_ms']
    rows = ''.join(f'<tr><td>{labels[c]}</td><td>{v["top1_category_hits"]}/{v["n"]}</td><td>{v["top3_category_hits"]}/{v["n"]}</td></tr>' for c, v in summary['per_class_crop'].items())
    document = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MobileCLIP2-S0 검색 검증</title><style>
    body{{font-family:"Malgun Gothic",sans-serif;margin:0;background:#eef2f6;color:#18243b}}main{{max-width:1380px;margin:auto;padding:24px}}h1{{font-size:28px}}p{{line-height:1.65}}.summary,article{{background:white;border-radius:12px;padding:18px;margin-bottom:20px}}.tiles{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}a{{color:#174c87;text-decoration:none}}.tiles a{{background:#f4f6fa;text-align:center;border-radius:8px}}img{{width:100%;height:230px;object-fit:contain}}span{{display:block;padding:10px;font-size:14px}}small{{font-size:15px;color:#576982}}table{{border-collapse:collapse}}th,td{{padding:8px 25px 8px 0;text-align:left;border-bottom:1px solid #dde4ed}}nav{{position:sticky;top:0;background:#eef2f6f5;padding:12px 0;display:flex;gap:15px;align-items:center;z-index:2}}select{{padding:8px;font-size:15px}}article[hidden]{{display:none}}@media(max-width:800px){{.tiles{{grid-template-columns:repeat(2,1fr)}}img{{height:180px}}main{{padding:14px}}}}</style><main>
    <h1>MobileCLIP2-S0 · 참고 이미지 검색 검증</h1><div class="summary">
    <p><b>참고 DB 5종 × 5장 = 25장 · 512차원 FP32 · NumPy 코사인 검색</b><br>객체 crop 10장: Top-1 {crop['top1_category_hits']}/10 · Top-3 {crop['top3_category_hits']}/10<br>전체 장면에서 지정 목표 종류 검색: Top-1 {scene['top1_category_hits']}/10 · Top-3 {scene['top3_category_hits']}/10</p>
    <p>PC {html.escape(summary['environment']['gpu'] or summary['environment']['device'])} · PyTorch FP32 · batch 1<br>crop 입력부터 임베딩·검색·참고 메타데이터 준비까지: 평균 {latency['mean_ms']:.2f} ms · p95 {latency['p95_ms']:.2f} ms · {latency['n']}회 ({summary['passes']}회차). 워밍업 제외, 매번 이미지 인코더 실행, OS 파일 캐시 영향 포함.<br><b>Jetson 속도·VLM 판단 변화·RAG 전체 지연은 아직 측정하지 않았습니다.</b></p>
    <table><tr><th>종류</th><th>Top-1</th><th>Top-3</th></tr>{rows}</table>
    <p>객체 crop은 사람이 확인한 라벨 박스 기반 진단 입력입니다. 실제 YOLO 탐지 결과가 아닙니다. 전체 장면에는 여러 객체가 있어 지정한 목표 종류의 검색 여부만 집계합니다. Top-3은 상위 참고 이미지 3장 중 같은 종류가 한 장 이상 있는지를 뜻합니다.<br>팔레트 3장은 DB에 등록하지 않은 별도 비교 자료입니다. 임계값과 자동 거절 기능은 미적용입니다. 현재는 어떤 입력도 가까운 참고 사진을 반환합니다. 촬영 그룹을 분리했지만 독립 현장 성능 검증은 아닙니다.</p>
    <a href="retrieval_results.json">원본 결과 JSON</a> · <a href="summary.json">측정 요약</a> · <a href="retrieval_results.csv">전체 측정 CSV</a></div>
    <nav><label>입력 <select id="mode"><option value="crop">객체 crop · 주 검증</option><option value="scene">전체 장면 · 별도 진단</option><option value="all">모두</option></select></label><label>결과 <select id="status"><option value="all">모두</option><option value="miss">Top-1 불일치</option><option value="hit">Top-1 일치</option><option value="negative">미등록 대상</option></select></label></nav>
    {''.join(cards)}<script>function filter(){{const m=document.querySelector('#mode').value,s=document.querySelector('#status').value;document.querySelectorAll('article').forEach(a=>a.hidden=(m!=='all'&&a.dataset.mode!==m)||(s!=='all'&&a.dataset.status!==s));}}document.querySelectorAll('select').forEach(s=>s.addEventListener('change',filter));filter();</script></main></html>'''
    (destination / 'index.html').write_text(document, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=PROJECT / 'data/rag_reference_draft_20261013/manifest.json')
    parser.add_argument('--index-dir', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, default=PROJECT / 'models/mobileclip2_s0')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--passes', type=int, default=5)
    args = parser.parse_args()
    if args.passes < 1 or args.output_dir.exists():
        raise ValueError('Use at least one pass and a new output directory')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    encoder = MobileCLIPImageEncoder(args.model_dir, args.device)
    index_load_start = time.perf_counter()
    index = ReferenceIndex(args.index_dir, encoder.identity)
    index_load_ms = (time.perf_counter() - index_load_start) * 1000
    if index.metadata['manifest_sha256'] != hashlib.sha256(args.manifest.read_bytes()).hexdigest():
        raise ValueError('Index was built from a different approved manifest')
    entries = [e for e in manifest['images'] if e['role'] in ('query', 'negative')]
    refs = index.records
    for entry in entries:
        if entry['group_key'] in {r['group_key'] for r in refs} or entry['image_sha256'] in {r['original_sha256'] for r in refs}:
            raise ValueError('Test/reference leakage')
        for field, hash_field in [('crop_file', 'crop_sha256'), ('file', 'image_sha256')]:
            if hashlib.sha256((args.manifest.parent / entry[field]).read_bytes()).hexdigest() != entry[hash_field]:
                raise ValueError('Test image differs from reviewed manifest')
    cases = [(e, 'crop') for e in entries] + [(e, 'scene') for e in entries if e['role'] == 'query']
    # 초기 준비 비용은 별도 기록하고, 본 측정에서는 매번 임베딩을 다시 계산한다.
    warmup = []
    for _ in range(3):
        vector, timing = encoder.encode(args.manifest.parent / entries[0]['crop_file'])
        index.search(vector, top_k=3)
        warmup.append(timing)
    rows, embedding_rows, vectors = [], [], []
    for pass_number in range(1, args.passes + 1):
        shuffled = cases.copy()
        random.Random(20261013 + pass_number).shuffle(shuffled)
        for entry, mode in shuffled:
            file = entry['crop_file' if mode == 'crop' else 'file']
            path = args.manifest.parent / file
            encoder.synchronize()
            start = time.perf_counter()
            vector, timing = encoder.encode(path)
            search_start = time.perf_counter()
            matches = index.search(vector, top_k=3)
            search_end = time.perf_counter()
            payload = index.reference_payload(matches)
            end = time.perf_counter()
            timing['cosine_rank_ms'] = (search_end - search_start) * 1000
            timing['reference_payload_ms'] = (end - search_end) * 1000
            timing['retrieval_total_ms'] = (end - start) * 1000
            # 정답은 검색이 끝난 뒤에만 채점에 사용하여 답안 유입을 막는다.
            expected = entry['expected_reference_object_ids']
            row = {'pass': pass_number, 'query_id': entry['id'], 'role': entry['role'], 'input_mode': mode,
                   'input_file': file, 'target_class': entry['class_name'], 'expected_object_ids': expected,
                   'expected_scope': 'reviewed crop target only' if mode == 'crop' else 'one selected target category in a multi-object scene',
                   'top1_category_hit': matches[0]['object_id'] in expected if expected else None,
                   'top3_category_hit': any(m['object_id'] in expected for m in matches) if expected else None,
                   'matches': matches, 'reference_payload': payload, 'timings': timing}
            rows.append(row)
            if pass_number == 1:
                embedding_rows.append({'query_id': entry['id'], 'input_mode': mode, 'input_file': file})
                vectors.append(vector)
    first_pass = sorted([r for r in rows if r['pass'] == 1], key=lambda r: (r['input_mode'] != 'crop', r['query_id']))
    crop_rows = [r for r in first_pass if r['input_mode'] == 'crop' and r['role'] == 'query']
    scene_rows = [r for r in first_pass if r['input_mode'] == 'scene']
    crop_all = [r for r in rows if r['input_mode'] == 'crop' and r['role'] == 'query']
    scene_all = [r for r in rows if r['input_mode'] == 'scene']
    keys = ['image_read_ms', 'preprocess_ms', 'host_to_device_ms', 'encoder_normalize_to_cpu_ms',
            'encode_total_ms', 'cosine_rank_ms', 'reference_payload_ms', 'retrieval_total_ms']
    consistent = all(len({tuple(m['reference_id'] for m in r['matches']) for r in rows
                           if r['query_id'] == case['query_id'] and r['input_mode'] == case['input_mode']}) == 1 for case in first_pass)
    summary = {'reference_count': len(refs), 'reference_class_counts': dict(Counter(r['class_name'] for r in refs)),
               'encoder_identity': encoder.identity, 'environment': encoder.environment,
               'model_load_ms': encoder.load_latency_ms, 'index_load_integrity_check_ms': index_load_ms,
               'passes': args.passes, 'requests': len(rows), 'warmup_requests': len(warmup),
               'crop_query_metrics': retrieval_metrics(crop_rows),
               'per_class_crop': {c: retrieval_metrics([r for r in crop_rows if r['target_class'] == c]) for c in manifest['reference_object_classes']},
               'whole_scene_selected_target_metrics': retrieval_metrics(scene_rows),
               'crop_query_latency': {k: statistics([r['timings'][k] for r in crop_all]) for k in keys},
               'whole_scene_latency': {k: statistics([r['timings'][k] for r in scene_all]) for k in keys},
               'repeat_ranking_consistent': consistent,
               'negative_crop_nearest_matches': [{'query_id': r['query_id'], 'matches': r['matches'], 'rejected': False} for r in first_pass if r['role'] == 'negative'],
               'rejection_threshold': None, 'vlm_used': False, 'jetson_measured': False,
               'timing_scope': 'resident model/index; image file decode + preprocess + H2D + GPU encode + L2 + D2H + cosine ranking + reference metadata paths; synchronized; no embedding cache',
               'timing_exclusions': ['model/index load', 'offline index build', 'ROI detection/cropping', 'reference pixel read for VLM', 'VLM inference', 'parsing/events', 'result file write'],
               'limitations': ['Development set: 10 query crops, only 2 per class; not independent field validation',
                               'Manual dataset ROI crops, not live YOLO results',
                               'Whole-scene metrics only concern one selected target; other retrieved objects may also be visible',
                               'Repeated file reads benefit from OS cache; PC/WSL host timing is not Jetson or total RAG latency',
                               'No calibrated abstention/rejection; negative crops still return nearest references',
                               'Top-3 category hit is any matching category among 3 image references, not 3 unique classes'],
               'warmup': warmup}
    args.output_dir.mkdir(parents=True)
    for name, data in [('summary.json', summary), ('retrieval_results.json', {'summary': summary, 'results': rows}),
                       ('query_embedding_rows.json', embedding_rows)]:
        (args.output_dir / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    np.save(args.output_dir / 'query_embeddings.npy', np.stack(vectors), allow_pickle=False)
    np.save(args.output_dir / 'cosine_scores.npy', np.stack(vectors) @ index.vectors.T, allow_pickle=False)
    with (args.output_dir / 'retrieval_results.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['pass', 'query_id', 'input_mode', 'role', 'target_class', 'top1_category_hit', 'top3_category_hit',
                               'rank1_id', 'rank1_class', 'rank1_score', 'rank2_id', 'rank2_class', 'rank2_score', 'rank3_id', 'rank3_class', 'rank3_score'] + keys)
        writer.writeheader()
        for r in rows:
            out = {k: r[k] for k in ['pass', 'query_id', 'input_mode', 'role', 'target_class', 'top1_category_hit', 'top3_category_hit']}
            for m in r['matches']:
                out.update({f'rank{m["rank"]}_id': m['reference_id'], f'rank{m["rank"]}_class': m['class_name'], f'rank{m["rank"]}_score': m['cosine_similarity']})
            out.update({k: r['timings'][k] for k in keys})
            writer.writerow(out)
    render_review(args.output_dir, summary, first_pass, args.manifest.parent, index)
    print(json.dumps({k: summary[k] for k in ['crop_query_metrics', 'per_class_crop', 'whole_scene_selected_target_metrics', 'repeat_ranking_consistent']}, indent=2))
    print(json.dumps({'crop_latency': summary['crop_query_latency']['retrieval_total_ms'], 'output': str(args.output_dir)}, indent=2))


if __name__ == '__main__':
    main()
