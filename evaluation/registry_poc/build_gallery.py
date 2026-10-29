"""photo_boxes.json + objects.json으로 amr 형식 등록 갤러리를 만든다(amr registry.add_object·build_index 그대로).

실시간 시험용: amr 노드의 registry_path로 이 폴더를, embedding_model_path로 같은 모델 폴더를 주면 된다.
실행(WSL): python3 build_gallery.py --photos <photo_boxes.json> --objects <objects.json> --model dinov2_small --out <폴더>
"""
import argparse
import json
from pathlib import Path
import shutil

import amr_bridge
from evaluate import MODELS, PADDING


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--photos', type=Path, required=True)
    parser.add_argument('--objects', type=Path, required=True)
    parser.add_argument('--model', choices=list(MODELS), default='dinov2_small')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    embedding, registry, _ = amr_bridge.load()
    objects = json.loads(args.objects.read_text())
    images = {name: [] for name in objects}
    for photo in json.loads(args.photos.read_text())['photos']:
        images[photo['name']].append((photo['source'], photo['box']))
    if args.out.exists():
        shutil.rmtree(args.out)
    for name, items in images.items():
        registry.add_object(args.out, name, objects[name]['category'], objects[name]['description'], items)
    embedder = embedding.Embedder(MODELS[args.model], 'intel:cpu', 2)
    index = registry.build_index(args.out, embedder, PADDING)
    gallery = registry.load_gallery(args.out, embedder.identity, PADDING)
    print(json.dumps(dict(gallery=str(args.out), model=str(MODELS[args.model]), label=embedder.label,
                          gallery_version=index['gallery_version'], rows=len(index['rows']),
                          objects={n: len(v) for n, v in images.items()}, info=gallery.info(embedder.label)), indent=1))


if __name__ == '__main__':
    main()
