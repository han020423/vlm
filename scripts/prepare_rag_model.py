"""Apple 공식 임베딩 가중치를 내려받고 리비전·파일 해시를 고정한다."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=PROJECT / 'models/mobileclip2_s0')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock_file = args.output_dir / 'model_lock.json'
    if lock_file.exists():
        lock = json.loads(lock_file.read_text(encoding='utf-8'))
        checkpoint = args.output_dir / lock['checkpoint_file']
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != lock['checkpoint_sha256']:
            raise ValueError('Existing checkpoint hash does not match its lock')
        print(json.dumps(lock, indent=2))
        return
    repo = 'apple/MobileCLIP2-S0'
    info = HfApi().model_info(repo, files_metadata=True)
    filename = 'mobileclip2_s0.pt'
    if filename not in [f.rfilename for f in info.siblings]:
        raise ValueError(f'Official checkpoint not found in {repo}')
    checkpoint = Path(hf_hub_download(repo, filename, revision=info.sha,
                                     local_dir=args.output_dir))
    lock = {'model_name': 'MobileCLIP2-S0', 'repository': repo, 'revision': info.sha,
            'checkpoint_file': filename, 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'checkpoint_bytes': checkpoint.stat().st_size,
            'source': 'https://huggingface.co/apple/MobileCLIP2-S0',
            'usage_source': 'https://github.com/apple-aiml-research/ml-mobileclip',
            'inference_scope': 'image encoder only; no text embedding; no training'}
    lock_file.write_text(json.dumps(lock, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(lock, indent=2))


if __name__ == '__main__':
    main()
