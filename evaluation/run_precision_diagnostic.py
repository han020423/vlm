"""FP16과 INT4 AWQ의 정밀도 차이만 확정110장에서 비교하는 진단 실행기.

1단계 states: 10/16에 동결한 path512_v2 질문·출력 보정·512px 전처리를 그대로 실행한다.
2단계 scene: 10/16 영어 장면 설명 프롬프트·샘플링을 그대로 실행한다.
정밀도(체크포인트·엔진) 외의 조건은 기존 동결 파일에서 읽고 해시로 확인한다.
기본 실행 설정을 바꾸는 실험이 아니라 원인 진단용이며, 결과는 새 폴더에만 저장한다.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fast_queries import query_settings, query_policy, infer_queries, query_image_edges, prepare_queries
from src.fast_state import encode_frame
from evaluation.run_fast_state_matrix import score

STATES_FREEZE = ROOT/'data/pathonly_20261016/selection.json'
SCENE_FREEZE = ROOT/'data/scene_analysis_en_20261016/freeze.json'
MODE = 'path512_v2'
MODEL_ID = 'Qwen/Qwen3-VL-2B-Instruct'
REVISION = '89644892e4d85e24eaac8bacfd4f463576704203'
AWQ_CHECKPOINT = ROOT/'models/qwen3vl2b_int4_awq_128'
# 10/12에 만든 FP16·AWQ 엔진이 같은 캐시에 있다(엔진 파일은 각 약 30MB, 가중치는 체크포인트에서 읽음).
# 기존 실험과 같은 엔진을 쓰기 위해 두 정밀도 모두 운영 캐시를 그대로 읽는다.
CACHE = {'int4_awq': ROOT/'models/edgellm', 'fp16': ROOT/'models/edgellm'}
# 정지 사진에서 확인할 수 없는 움직임·의도 표현. 오류 확정이 아니라 검토 후보 표시용이다.
MOTION = re.compile(r"\b(walk(s|ing)?|mov(es|ing)|approach(es|ing)?|driv(es|ing)|heading|"
                    r"push(es|ing)|pull(s|ing)|running|travel(s|ing)|enter(s|ing)|leav(es|ing))\b", re.I)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def load_freeze(path):
    """동결 이후 소스·정답·이미지가 바뀌었다면 같은 조건 비교가 아니므로 실행을 거부한다."""
    freeze = json.loads(path.read_text(encoding='utf-8'))
    assert freeze['confirmed_only'] and freeze['image_edge'] == 512
    for name, digest in freeze['source_sha256'].items():
        assert sha(ROOT/name) == digest, '동결 이후 변경된 소스: ' + name
    datasets = {}
    for name, definition in freeze['datasets'].items():
        path_ = ROOT/definition['annotations']
        assert sha(path_) == definition['sha256'], '정답 파일 변경: ' + name
        ann = json.loads(path_.read_text(encoding='utf-8'))
        assert ann['approved_for_evaluation'] and len(ann['images']) == definition['count']
        if name == 'dev60':
            assert ann['full_review_confirmed']
        for ref in ann['images']:
            assert sha(path_.parent/ref['file']) == ref['image_sha256'], ref['file']
        datasets[name] = (path_, ann)
    return freeze, datasets


def checkpoint(precision):
    """FP16은 기존 실험과 같은 고정 리비전 원본을 로컬 캐시에서만 읽는다(새 다운로드 금지)."""
    if precision == 'int4_awq':
        assert (AWQ_CHECKPOINT/'hf_quant_config.json').is_file()
        return AWQ_CHECKPOINT
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(MODEL_ID, revision=REVISION, cache_dir=str(ROOT/'models/huggingface'),
                                  token=False, local_files_only=True))
    assert not (path/'hf_quant_config.json').exists(), 'FP16 경로에 양자화 체크포인트가 지정됨'
    return path


def open_model(precision):
    from experimental.server import LLM
    started = time.perf_counter()
    model = LLM(model=str(checkpoint(precision)), cache_dir=str(CACHE[precision]),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    return model, time.perf_counter() - started


def read_frame(path):
    import cv2
    import numpy as np
    frame = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError('이미지 디코딩 실패: %s' % path)
    return frame


def run_states(precision, dataset, folder):
    """run_prompt512.run과 같은 측정 범위로 path512_v2 세 질의를 실행한다."""
    from experimental.server import SamplingParams
    freeze, datasets = load_freeze(STATES_FREEZE)
    assert freeze['profiles']['selected'] == MODE
    assert query_settings(MODE) == tuple((f, p, l) for f, p, l in freeze['queries']['selected'])
    assert query_policy(MODE)['word_biases'] == freeze['word_biases']['selected']
    assert set(query_image_edges(MODE, 512).values()) == {512}
    path, ann = datasets[dataset]
    folder.mkdir(parents=True, exist_ok=False)
    doc = dict(part='states', precision=precision, dataset=dataset, mode=MODE, image_edge=512,
               freeze_sha256=sha(STATES_FREEZE), annotations_sha256=sha(path),
               queries=query_settings(MODE), policy=query_policy(MODE),
               started_at=datetime.now(timezone.utc).isoformat(), predictions=[],
               latency_scope='pipeline_ms: 디코딩 후 512px 축소·PNG/base64·3회 질의·상태 해석. 첫 요청 포함, 모델 준비 제외.')
    model = None
    try:
        model, doc['load_seconds'] = open_model(precision)
        doc['bundle_dir'] = str(model.bundle_dir)
        prepare_queries(model, MODE)
        with (folder/'responses.jsonl').open('w', encoding='utf-8') as stream:
            for i, ref in enumerate(ann['images']):
                row = dict(image_number=ref['number'], image_sha256=ref['image_sha256'], first_request=i == 0, success=False)
                begin = time.perf_counter()
                frame = read_frame(path.parent/ref['file'])
                decoded = time.perf_counter()
                uri, meta = encode_frame(frame, 512, 'opencv_area')
                prepared = time.perf_counter()
                try:
                    states, calls = infer_queries(model, SamplingParams, uri, MODE)
                    row.update(success=True, states=states, raw_calls=calls)
                except ValueError as error:
                    # 형식 불일치는 정상 상태로 바꾸지 않고 실패로 채점한다.
                    row['error'] = f'{type(error).__name__}: {error}'
                ended = time.perf_counter()
                row.update(preprocessing=meta, decode_ms=(decoded-begin)*1000, preprocess_ms=(prepared-decoded)*1000,
                           inference_ms=(ended-prepared)*1000, pipeline_ms=(ended-decoded)*1000,
                           file_to_output_ms=(ended-begin)*1000)
                doc['predictions'].append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n'); stream.flush()
                print(f"STATES {precision} {dataset} #{ref['number']:02d} {row['pipeline_ms']:.0f}ms {row.get('states')}", flush=True)
        doc.update(score=score(doc['predictions'], ann), completed_at=datetime.now(timezone.utc).isoformat())
        save(folder/'predictions.json', doc)
    finally:
        if model is not None:
            model.close()


def scene_flags(text, finish_reason):
    """자동 지표는 형식·반복·움직임 표현만 센다. 설명 내용의 정답 여부는 사람이 검토한다."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    sentences = [s.strip().lower() for s in re.split(r'(?<=[.!?])\s+|\n', text) if len(s.strip()) > 3]
    words = re.findall(r"[a-z']+", text.lower())
    grams = Counter(tuple(words[i:i+6]) for i in range(max(0, len(words)-5)))
    return dict(token_limit=finish_reason == 'length',
                format_ok=len(lines) == 2 and lines[0].startswith('Scene:') and lines[1].startswith('Passage:'),
                repeated=len(sentences) != len(set(sentences)) or any(v > 1 for v in grams.values()),
                motion_terms=sorted({m.group(0).lower() for m in MOTION.finditer(text)}),
                words=len(words))


def run_scene(precision, folder, limit=None):
    """10/16 영어 장면 설명과 같은 프롬프트·샘플링으로 실행한다. limit은 데이터셋별 앞쪽 장수만 쓴다."""
    from experimental.server import SamplingParams
    freeze, datasets = load_freeze(SCENE_FREEZE)
    if limit:
        # 빠른 진단용 부분 실행. 두 정밀도에 같은 장면이 들어가도록 순서 기준으로 자른다.
        datasets = {k: (p, dict(a, images=a['images'][:limit])) for k, (p, a) in datasets.items()}
    folder.mkdir(parents=True, exist_ok=False)
    doc = dict(part='scene', precision=precision, scene_limit=limit, freeze_sha256=sha(SCENE_FREEZE), prompt=freeze['prompt'],
               sampling=freeze['sampling'], started_at=datetime.now(timezone.utc).isoformat(), predictions=[],
               latency_scope='pipeline_ms: 디코딩 후 512px 축소·PNG/base64·설명 1회. 첫 요청 포함, 모델 준비 제외.')
    model = None
    try:
        model, doc['load_seconds'] = open_model(precision)
        doc['bundle_dir'] = str(model.bundle_dir)
        with (folder/'responses.jsonl').open('w', encoding='utf-8') as stream:
            for dataset, (path, ann) in datasets.items():
                for ref in ann['images']:
                    row = dict(dataset=dataset, image_number=ref['number'], image_sha256=ref['image_sha256'],
                               expected_states=ref['expected_states'], first_request=not doc['predictions'], success=False)
                    try:
                        begin = time.perf_counter()
                        frame = read_frame(path.parent/ref['file'])
                        decoded = time.perf_counter()
                        uri, meta = encode_frame(frame, 512, 'opencv_area')
                        prepared = time.perf_counter()
                        reply = model.chat([{'role': 'user', 'content': [
                            {'type': 'image_url', 'image_url': {'url': uri}},
                            {'type': 'text', 'text': freeze['prompt']}]}], SamplingParams(**freeze['sampling']))
                        ended = time.perf_counter()
                        row.update(success=True, response=reply.text, finish_reason=reply.finish_reason,
                                   generated_tokens=len(reply.token_ids), prompt_tokens=reply.prompt_tokens,
                                   image_uri_sha256=hashlib.sha256(uri.encode()).hexdigest(), preprocessing=meta,
                                   decode_ms=(decoded-begin)*1000, preprocess_ms=(prepared-decoded)*1000,
                                   inference_ms=(ended-prepared)*1000, pipeline_ms=(ended-decoded)*1000,
                                   flags=scene_flags(reply.text, reply.finish_reason))
                    except Exception as error:
                        # 한 장의 실패로 나머지 비교가 사라지지 않게 원인만 남기고 계속한다.
                        row['error'] = f'{type(error).__name__}: {error}'
                        traceback.print_exc()
                    doc['predictions'].append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n'); stream.flush()
                    print(f"SCENE {precision} {dataset} #{ref['number']:02d} {row.get('pipeline_ms', 0):.0f}ms "
                          f"{row.get('finish_reason')} {row.get('flags')}", flush=True)
        doc['completed_at'] = datetime.now(timezone.utc).isoformat()
        save(folder/'predictions.json', doc)
    finally:
        if model is not None:
            model.close()


def mean(values):
    values = list(values)
    return sum(values)/len(values) if values else None


def summarize(root):
    """정밀도별 핵심 수치와 10/16 AWQ 원본 재현 여부를 한 파일로 정리한다."""
    result = dict(states={}, scene={})
    for file in sorted(root.glob('states/*/*/predictions.json')):
        doc = json.loads(file.read_text(encoding='utf-8'))
        s = doc['score']
        entry = dict(accuracy=s['accuracy'], exact_three=s['exact_three_accuracy'], failed=s['failed'],
                     blocked_recall=s['blocked_recall'], clear_false_blocked=s['clear_false_blocked_rate'],
                     pipeline_mean_ms=s['pipeline_steady']['mean_ms'] if s['pipeline_steady'] else None,
                     pipeline_p95_ms=s['pipeline_steady']['p95_ms'] if s['pipeline_steady'] else None,
                     load_seconds=doc['load_seconds'])
        if doc['precision'] == 'int4_awq':
            # temperature 0 고정이므로 같은 엔진이면 10/16 저장 응답과 같아야 한다.
            old = ROOT/f"results/pathonly_20261016/final/{doc['dataset']}/selected/pass1/predictions.json"
            if old.is_file():
                before = {r['image_number']: r.get('states') for r in json.loads(old.read_text(encoding='utf-8'))['predictions']}
                entry['same_as_20261016'] = sum(before.get(r['image_number']) == r.get('states') for r in doc['predictions'])
        result['states'][f"{doc['precision']}/{doc['dataset']}"] = entry
    for file in sorted(root.glob('scene/*/predictions.json')):
        doc = json.loads(file.read_text(encoding='utf-8'))
        rows = [r for r in doc['predictions'] if r['success']]
        flags = [r['flags'] for r in rows]
        result['scene'][doc['precision']] = dict(
            requests=len(doc['predictions']), success=len(rows), token_limit=sum(f['token_limit'] for f in flags),
            format_ok=sum(f['format_ok'] for f in flags), repeated=sum(f['repeated'] for f in flags),
            motion_terms=sum(bool(f['motion_terms']) for f in flags), mean_words=mean(f['words'] for f in flags),
            pipeline_mean_ms=mean(r['pipeline_ms'] for r in rows if not r['first_request']),
            load_seconds=doc['load_seconds'])
    save(root/'summary.json', result)
    # 같은 사진의 FP16/AWQ 설명을 나란히 검토할 수 있게 한 줄에 모은다.
    docs = {p.parent.name: json.loads(p.read_text(encoding='utf-8')) for p in root.glob('scene/*/predictions.json')}
    if len(docs) == 2:
        import csv
        keyed = {k: {(r['dataset'], r['image_number']): r for r in d['predictions']} for k, d in docs.items()}
        with (root/'scene_compare.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['dataset', 'number', 'expected_states', 'fp16_response', 'fp16_flags', 'awq_response', 'awq_flags'])
            for key, fp in keyed['fp16'].items():
                awq = keyed['int4_awq'].get(key, {})
                writer.writerow([*key, json.dumps(fp['expected_states']), fp.get('response'), json.dumps(fp.get('flags')),
                                 awq.get('response'), json.dumps(awq.get('flags'))])
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def suite(root, scene_limit=None):
    """조건마다 새 프로세스를 쓰고, 정밀도 순서를 번갈아 시간대·발열 영향을 한쪽에 몰지 않는다."""
    if root.exists():
        raise SystemExit('기존 결과 보호를 위해 새 출력 폴더를 지정하세요: %s' % root)
    load_freeze(STATES_FREEZE), load_freeze(SCENE_FREEZE)
    engines_before = sorted(p.name for p in (CACHE['fp16']/'engines').glob('*'))
    root.mkdir(parents=True)
    plan = [('states', 'fp16', 'old50'), ('states', 'int4_awq', 'old50'),
            ('states', 'int4_awq', 'dev60'), ('states', 'fp16', 'dev60'),
            ('scene', 'int4_awq', None), ('scene', 'fp16', None)]
    power = subprocess.run(['nvpmodel', '-q'], capture_output=True, text=True).stdout if shutil.which('nvpmodel') else None
    record = dict(started_at=datetime.now(timezone.utc).isoformat(), plan=plan, scene_limit=scene_limit,
                  power_mode=power, runs=[], completed=False)
    save(root/'suite.json', record)
    # 발열·전력 제한이 정밀도 비교에 섞였는지 나중에 확인할 수 있게 전체 구간을 기록한다.
    tegra = None
    if shutil.which('tegrastats'):
        tegra = subprocess.Popen(['tegrastats', '--interval', '1000', '--logfile', str(root/'tegrastats.log')])
    try:
        for part, precision, dataset in plan:
            command = [sys.executable, __file__, '--output-root', str(root), '--part', part, '--precision', precision]
            if dataset:
                command += ['--dataset', dataset]
            if part == 'scene' and scene_limit:
                command += ['--scene-limit', str(scene_limit)]
            subprocess.run(command, check=True, cwd=ROOT)
            if part == 'states':
                # 3항목 결과는 몇 분 안에 끝나므로 장면 설명을 기다리지 않고 먼저 집계한다.
                summarize(root)
            record['runs'].append([part, precision, dataset]); save(root/'suite.json', record)
    finally:
        if tegra is not None:
            tegra.terminate(); tegra.wait()
    # 새 엔진이 생겼다면 기존 실험과 다른 엔진을 썼다는 뜻이므로 기록으로 남긴다.
    record.update(completed=True, completed_at=datetime.now(timezone.utc).isoformat(), engines_before=engines_before,
                  engines_after=sorted(p.name for p in (CACHE['fp16']/'engines').glob('*')))
    save(root/'suite.json', record)
    summarize(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--part', choices=('states', 'scene'))
    parser.add_argument('--precision', choices=('fp16', 'int4_awq'))
    parser.add_argument('--dataset', choices=('old50', 'dev60'))
    parser.add_argument('--scene-limit', type=int, help='장면 설명을 데이터셋별 앞쪽 N장만 실행한다.')
    parser.add_argument('--summarize', action='store_true', help='저장된 결과만 다시 집계한다.')
    args = parser.parse_args()
    root = args.output_root if args.output_root.is_absolute() else ROOT/args.output_root
    if args.summarize:
        summarize(root)
    elif args.part == 'states':
        assert args.precision and args.dataset
        run_states(args.precision, args.dataset, root/'states'/args.precision/args.dataset)
    elif args.part == 'scene':
        assert args.precision
        run_scene(args.precision, root/'scene'/args.precision, args.scene_limit)
    else:
        suite(root, args.scene_limit)


if __name__ == '__main__':
    main()
