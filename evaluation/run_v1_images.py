"""정지 이미지 묶음에 실시간 프로그램과 같은 v1 코드(src.vlm_amr_queries.infer_v1)로 A1·C1을 묻는다(Jetson).

이미지에는 amr 탐지 결과가 없으므로 B2는 묻지 않는다(person.status=unavailable).
전처리는 path512_v2 평가와 같은 512px opencv_area(src.fast_state.encode_file).
--set 이름=목록JSON 형식. 목록 JSON은 images[{number, file, ...}]를 가지며 file은 JSON 위치 기준 상대 경로.
실행: .venv-edgellm/bin/python evaluation/run_v1_images.py --set extra40=data/det_extra40_20261027/manifest.json --out <폴더>
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fast_state import encode_file
from src import vlm_amr_queries as V


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--set', action='append', required=True, help='이름=목록JSON')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    from experimental.server import LLM, SamplingParams
    model = LLM(model=str(ROOT / 'models/qwen3vl2b_int4_awq_128'), cache_dir=str(ROOT / 'models/edgellm'),
                engine_cache_max_size_gb=12, max_input_len=4096, max_kv_cache_capacity=4096,
                max_batch_size=1, max_image_tokens=768, max_image_tokens_per_image=768)
    rows = []
    try:
        for spec in args.set:
            name, listing = spec.split('=', 1)
            listing = ROOT / listing
            for ref in json.loads(listing.read_text(encoding='utf-8'))['images']:
                file = listing.parent / ref['file']
                if ref.get('image_sha256'):
                    assert hashlib.sha256(file.read_bytes()).hexdigest() == ref['image_sha256'], file
                uri, meta = encode_file(file, 512, 'opencv_area')
                tick = time.perf_counter()
                entry, calls = V.infer_v1(model, SamplingParams, uri, [], 'unavailable', meta['sent_size'][0])
                rows.append(dict(set=name, number=ref['number'], file=ref['file'], path=entry['path'],
                                 floor=entry['floor_hazard'], ms=(time.perf_counter() - tick) * 1000,
                                 sent_sha256=meta['sent_sha256'], calls=calls))
                print(name, ref['number'], entry['path'], entry['floor_hazard'], flush=True)
    finally:
        model.close()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'rows.json').write_text(json.dumps(rows, indent=1))
    print('done', len(rows))


if __name__ == '__main__':
    main()
