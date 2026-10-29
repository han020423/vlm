"""사용자 확정50장·60장에 한해512px 프롬프트를 새 프로세스로 측정한다."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fast_queries import query_settings, query_policy, infer_queries, query_image_edges
from src.fast_state import encode_frame
from evaluation.run_fast_state_matrix import score

OUT = ROOT / 'results/prompt512_20261016'
FREEZE = ROOT / 'data/prompt512_20261016/freeze.json'
PROFILES = {
    'baseline': 'path_binary_v1',
    'equipment': 'prompt512_equipment_v1',
    'path': 'prompt512_path_v1',
    'both': 'prompt512_both_v1',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def run(dataset, profile, repeat):
    freeze = json.loads(FREEZE.read_text(encoding='utf-8'))
    assert freeze['confirmed_only'] and freeze['image_edge'] == 512
    for name, digest in freeze['source_sha256'].items():
        assert sha(ROOT/name) == digest, name
    definition = freeze['datasets'][dataset]
    path = ROOT/definition['annotations']
    assert sha(path) == definition['sha256']
    ann = json.loads(path.read_text(encoding='utf-8'))
    assert ann['approved_for_evaluation']
    if dataset == 'dev60':
        assert ann['full_review_confirmed']
    for ref in ann['images']:
        assert sha(path.parent/ref['file']) == ref['image_sha256']
    mode = PROFILES[profile]
    assert query_settings(mode) == tuple((f,p,l) for f,p,l in freeze['queries'][profile])
    assert query_policy(mode)['word_biases'] == freeze.get('word_biases', {}).get(profile, {})
    assert set(query_image_edges(mode, 512).values()) == {512}
    folder = OUT/dataset/profile/f'pass{repeat}'
    folder.mkdir(parents=True, exist_ok=False)
    doc = dict(dataset=dataset, profile=profile, mode=mode, repeat=repeat,
               image_edge=512, confirmed_only=True, annotations_sha256=sha(path),
               freeze_sha256=sha(FREEZE), queries=query_settings(mode), policy=query_policy(mode),
               started_at=datetime.now(timezone.utc).isoformat(), predictions=[],
               latency_scope={'pipeline_ms':'프레임 디코딩 후 축소·PNG/base64·3회 질의·상태 해석. 첫 요청 포함.',
                              'file_to_output_ms':'파일 읽기·디코딩과 pipeline_ms. 모델 준비·검산·저장 제외.'})
    import cv2
    import numpy as np
    from experimental.server import LLM, SamplingParams
    model = None
    try:
        started = time.perf_counter()
        model = LLM(model=str(ROOT/'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT/'models/edgellm'),
                    engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                    max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
        doc.update(load_seconds=time.perf_counter()-started, bundle_dir=str(model.bundle_dir))
        with (folder/'responses.jsonl').open('w', encoding='utf-8') as stream:
            for i, ref in enumerate(ann['images']):
                row = dict(image_number=ref['number'], image_sha256=ref['image_sha256'], first_request=i==0, success=False)
                begin = time.perf_counter()
                raw = (path.parent/ref['file']).read_bytes()
                frame = cv2.imdecode(np.frombuffer(raw,dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError('이미지 디코딩 실패')
                decoded = time.perf_counter()
                uri, meta = encode_frame(frame, 512, 'opencv_area')
                prepared = time.perf_counter()
                states, calls = infer_queries(model, SamplingParams, uri, mode)
                ended = time.perf_counter()
                assert max(meta['sent_size']) <= 512
                assert len({c['image_uri_sha256'] for c in calls}) == 1
                row.update(success=True, states=states, raw_calls=calls, preprocessing=meta,
                           decode_ms=(decoded-begin)*1000, preprocess_ms=(prepared-decoded)*1000,
                           inference_ms=(ended-prepared)*1000, pipeline_ms=(ended-decoded)*1000,
                           file_to_output_ms=(ended-begin)*1000)
                doc['predictions'].append(row)
                stream.write(json.dumps(row,ensure_ascii=False)+'\n'); stream.flush()
                print(f"PROMPT512 {dataset} {profile} pass{repeat} #{ref['number']:02d} {row['pipeline_ms']:.1f}ms {states}",flush=True)
        doc.update(score=score(doc['predictions'],ann), completed_at=datetime.now(timezone.utc).isoformat())
        save(folder/'predictions.json',doc)
    finally:
        if model is not None:
            model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=('old50','dev60'))
    parser.add_argument('--profile',choices=tuple(PROFILES))
    parser.add_argument('--repeat',type=int,default=1)
    args = parser.parse_args()
    if args.dataset:
        assert args.profile
        run(args.dataset,args.profile,args.repeat)
        return
    suite = dict(completed=False, started_at=datetime.now(timezone.utc).isoformat(), runs=[])
    save(OUT/'suite.json',suite)
    # 두 번째 반복에서는 순서를 뒤집어 시간대·열 상태 영향을 줄인다.
    for repeat in (1,2):
        profiles = list(PROFILES) if repeat==1 else list(reversed(PROFILES))
        datasets = ('old50','dev60') if repeat==1 else ('dev60','old50')
        for dataset in datasets:
            for profile in profiles:
                subprocess.run([sys.executable,__file__,'--dataset',dataset,'--profile',profile,'--repeat',str(repeat)],check=True,cwd=ROOT)
                suite['runs'].append(dict(dataset=dataset,profile=profile,repeat=repeat))
                save(OUT/'suite.json',suite)
    suite.update(completed=True, completed_at=datetime.now(timezone.utc).isoformat())
    save(OUT/'suite.json',suite)


if __name__ == '__main__':
    main()
