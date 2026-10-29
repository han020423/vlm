"""path512_v2 3항목에 차단 원인 질문을 더해 확정110장에서 측정·채점한다.

실행(Jetson): 3항목은 10/16 동결 설정 그대로 실행하고, 원인 질문은 평가를 위해 모든 사진에 실행한다.
실제 운영 흐름(경로 차단일 때만 질문)의 지연은 runtime_ms로 따로 계산한다.
채점(PC 가능): 사용자가 확정한 차단 원인 정답이 있을 때만 정확도를 낸다. 정답을 추정해 만들지 않는다.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.blocker_cause import BLOCKER_PROMPT, BLOCKER_LABELS, SITUATIONS, BLOCKER_SITUATION, situation
from evaluation.run_precision_diagnostic import STATES_FREEZE, MODE, load_freeze, save, sha, read_frame

ANSWERS = ROOT/'data/blocker_cause_20261021/answers.json'


def run(root):
    from experimental.server import LLM, SamplingParams
    from src.fast_queries import query_settings, query_policy, infer_queries, prepare_queries
    from src.fast_state import encode_frame
    from src.blocker_cause import infer_blocker
    freeze, datasets = load_freeze(STATES_FREEZE)
    assert query_settings(MODE) == tuple((f, p, l) for f, p, l in freeze['queries']['selected'])
    assert query_policy(MODE)['word_biases'] == freeze['word_biases']['selected']
    root.mkdir(parents=True, exist_ok=False)
    model = LLM(model=str(ROOT/'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT/'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    try:
        prepare_queries(model, MODE)
        for name, (path, ann) in datasets.items():
            doc = dict(dataset=name, mode=MODE, precision='int4_awq', blocker_prompt=BLOCKER_PROMPT,
                       blocker_labels=BLOCKER_LABELS, freeze_sha256=sha(STATES_FREEZE), annotations_sha256=sha(path),
                       started_at=datetime.now(timezone.utc).isoformat(), predictions=[],
                       latency_scope='pipeline_ms: 디코딩 후 축소·3항목. runtime_ms: 모델이 차단으로 판정한 경우에만 원인 질문 시간을 더한 값.')
            for i, ref in enumerate(ann['images']):
                row = dict(image_number=ref['number'], image_sha256=ref['image_sha256'], first_request=i == 0, success=False)
                frame = read_frame(path.parent/ref['file'])
                start = time.perf_counter()
                uri, _ = encode_frame(frame, 512, 'opencv_area')
                try:
                    states, calls = infer_queries(model, SamplingParams, uri, MODE)
                    pipeline = (time.perf_counter()-start)*1000
                    blocker, call = infer_blocker(model, SamplingParams, uri)
                    row.update(success=True, states=states, raw_calls=calls+[call], blocker=blocker,
                               blocker_ms=call['inference_ms'], pipeline_ms=pipeline,
                               runtime_ms=pipeline + (call['inference_ms'] if states['path'] == 'blocked_suspected' else 0),
                               situation=situation(states, blocker if states['path'] == 'blocked_suspected' else None))
                except ValueError as error:
                    row.update(error=f'{type(error).__name__}: {error}', situation='UNCERTAIN')
                doc['predictions'].append(row)
                print(f"BLOCKER {name} #{ref['number']:02d} {row.get('states')} {row.get('blocker')} "
                      f"{row.get('situation')} {row.get('runtime_ms', 0):.0f}ms", flush=True)
            doc['completed_at'] = datetime.now(timezone.utc).isoformat()
            save(root/name/'predictions.json', doc)
    finally:
        model.close()


def mean(values):
    values = list(values)
    return round(statistics.mean(values), 1) if values else None


def score(root):
    """원인 정답은 사용자 확정본만 쓴다. 없으면 정답이 필요 없는 분포·지연만 낸다."""
    answers = json.loads(ANSWERS.read_text(encoding='utf-8'))['answers'] if ANSWERS.is_file() else None
    _, datasets = load_freeze(STATES_FREEZE)
    report = {}
    for name, (_, ann) in datasets.items():
        doc = json.loads((root/name/'predictions.json').read_text(encoding='utf-8'))
        truth = {e['number']: e for e in ann['images']}
        rows = doc['predictions']
        gt_blocked = [r for r in rows if truth[r['image_number']]['expected_states']['path'] == 'blocked_suspected']
        model_blocked = [r for r in rows if r.get('states', {}).get('path') == 'blocked_suspected']
        steady = [r for r in rows if r['success'] and not r['first_request']]
        entry = dict(
            images=len(rows), failed=sum(not r['success'] for r in rows),
            blocker_on_gt_blocked=dict(Counter(r.get('blocker') for r in gt_blocked)),
            blocker_on_model_blocked=dict(Counter(r.get('blocker') for r in model_blocked)),
            blocker_on_false_blocked=dict(Counter(r.get('blocker') for r in model_blocked
                                                  if truth[r['image_number']]['expected_states']['path'] == 'clear')),
            situation_predicted=dict(Counter(r['situation'] for r in rows)),
            blocker_ms_mean=mean(r['blocker_ms'] for r in steady), pipeline_ms_mean=mean(r['pipeline_ms'] for r in steady),
            runtime_ms_mean=mean(r['runtime_ms'] for r in steady),
            runtime_ms_blocked_mean=mean(r['runtime_ms'] for r in steady if r['states']['path'] == 'blocked_suspected'))
        if answers is not None:
            key = {(a['dataset'], a['number']): a['cause'] for a in answers}
            # 1) 실제 차단 사진에서 원인 질문 자체의 정확도
            judged = [(key[(name, r['image_number'])], r.get('blocker')) for r in gt_blocked if (name, r['image_number']) in key]
            entry['blocker_accuracy'] = dict(correct=sum(a == p for a, p in judged), total=len(judged),
                                             confusion=dict(Counter(f'{a}->{p}' for a, p in judged)))
            # 2) 3항목 오류까지 포함한 상황 분류 정확도. 정답 상황도 같은 규칙으로 만든다.
            pairs = []
            for r in rows:
                gt_states = truth[r['image_number']]['expected_states']
                cause = key.get((name, r['image_number'])) if gt_states['path'] == 'blocked_suspected' else None
                pairs.append((situation(gt_states, cause), r['situation']))
            entry['situation_accuracy'] = dict(correct=sum(a == p for a, p in pairs), total=len(pairs),
                                               confusion=dict(Counter(f'{a}->{p}' for a, p in pairs if a != p)))
        report[name] = entry
    report['answers_used'] = str(ANSWERS.relative_to(ROOT)) if answers is not None else None
    save(root/'score.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--score', action='store_true', help='저장된 결과만 채점한다.')
    args = parser.parse_args()
    root = args.output_root if args.output_root.is_absolute() else ROOT/args.output_root
    score(root) if args.score else run(root)


if __name__ == '__main__':
    main()
