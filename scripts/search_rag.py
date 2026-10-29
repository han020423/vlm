"""정답 종류 없이 임의의 이미지 경로를 받아 참고 DB에서 유사 사진을 검색한다."""
import argparse
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.rag import ReferenceIndex
from src.rag_encoder import MobileCLIPImageEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--index-dir', type=Path, default=PROJECT / 'data/rag_index_mobileclip2_s0_20261013')
    parser.add_argument('--model-dir', type=Path, default=PROJECT / 'models/mobileclip2_s0')
    parser.add_argument('--top-k', type=int, default=3)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output-json', type=Path)
    args = parser.parse_args()
    if args.output_json and args.output_json.exists():
        raise FileExistsError('Use a new output path')
    encoder = MobileCLIPImageEncoder(args.model_dir, args.device)
    index = ReferenceIndex(args.index_dir, encoder.identity)
    started = time.perf_counter()
    embedding, timing = encoder.encode(args.image)
    search_started = time.perf_counter()
    matches = index.search(embedding, args.top_k)
    search_finished = time.perf_counter()
    payload = index.reference_payload(matches)
    finished = time.perf_counter()
    timing.update(cosine_rank_ms=(search_finished - search_started) * 1000,
                  reference_payload_ms=(finished - search_finished) * 1000,
                  retrieval_total_ms=(finished - started) * 1000)
    result = {'image': str(args.image.resolve()), 'references': payload, 'timings': timing,
              'encoder_identity': encoder.identity, 'environment': encoder.environment,
              'model_load_ms': encoder.load_latency_ms, 'cold_query_after_load': True,
              'score_is_probability': False, 'rejection_threshold': None,
              'vlm_used': False, 'jetson_measured': False}
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded, encoding='utf-8')
    print(encoded)


if __name__ == '__main__':
    main()
