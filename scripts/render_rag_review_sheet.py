"""실제 검색 사진을 나란히 배치하여 전체 결과와 Top-1 불일치를 검토한다."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

PROJECT = Path(__file__).resolve().parents[1]
LABELS = {'forklift': '지게차', 'palletjack': '팔레트잭', 'cart': '카트', 'AMR': 'AMR', 'person': '사람'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', type=Path, required=True)
    parser.add_argument('--index-dir', type=Path, default=PROJECT / 'data/rag_index_mobileclip2_s0_20261013')
    parser.add_argument('--manifest', type=Path, default=PROJECT / 'data/rag_reference_draft_20261013/manifest.json')
    args = parser.parse_args()
    data = json.loads((args.result_dir / 'retrieval_results.json').read_text(encoding='utf-8'))
    summary = data['summary']
    rows = sorted([r for r in data['results'] if r['pass'] == 1 and r['input_mode'] == 'crop' and r['role'] == 'query'], key=lambda r: r['query_id'])
    font_path = next(p for p in [Path('C:/Windows/Fonts/malgun.ttf'), Path('/mnt/c/Windows/Fonts/malgun.ttf')] if p.exists())
    font = ImageFont.truetype(str(font_path), 17)
    large = ImageFont.truetype(str(font_path), 25)
    def sheet(selected, filename, title):
        tile_width, row_height = 350, 250
        image = Image.new('RGB', (tile_width * 4, 100 + row_height * len(selected)), '#edf2f7')
        draw = ImageDraw.Draw(image)
        draw.text((15, 12), title, font=large, fill='#152644')
        draw.text((15, 48), f'Top-1 {summary["crop_query_metrics"]["top1_category_hits"]}/10 · Top-3 {summary["crop_query_metrics"]["top3_category_hits"]}/10 · PC RTX 5070 Ti / FP32', font=font, fill='#4c5b70')
        draw.text((15, 74), '왼쪽: 테스트 객체 crop | 오른쪽: 실제 검색 상위 3장 · 점수는 코사인 유사도', font=font, fill='#4c5b70')
        for row_number, row in enumerate(selected):
            y = 100 + row_height * row_number
            color = '#207346' if row['top1_category_hit'] else '#a85a00'
            draw.rectangle((0, y, tile_width * 4, y + 30), fill=color)
            draw.text((10, y + 3), f'{row["query_id"]} · 목표 {LABELS[row["target_class"]]} · ' + ('Top-1 일치' if row['top1_category_hit'] else 'Top-1 불일치 · Top-3에 포함'), font=font, fill='white')
            photos = [(args.manifest.parent / row['input_file'], f'입력 · {LABELS[row["target_class"]]}')]
            photos.extend((args.index_dir / m['image_file'], f'{m["rank"]}위 {m["reference_id"]} {LABELS[m["class_name"]]} · {m["cosine_similarity"]:.4f}') for m in row['matches'])
            for column, (path, label) in enumerate(photos):
                x = tile_width * column
                with Image.open(path) as photo:
                    tile = ImageOps.contain(photo.convert('RGB'), (tile_width - 14, row_height - 65))
                image.paste(tile, (x + (tile_width - tile.width) // 2, y + 34 + (row_height - 65 - tile.height) // 2))
                draw.text((x + 8, y + row_height - 28), label, font=font, fill='#152644')
        image.save(args.result_dir / filename, quality=95)
    sheet(rows, 'retrieval_overview.jpg', 'MobileCLIP2-S0 · 객체 crop 검색 결과 10장')
    sheet([r for r in rows if not r['top1_category_hit']], 'top1_misses.jpg', 'Top-1 불일치 3장 · 상위 참고 이미지 비교')
    print('Rendered retrieval_overview.jpg and top1_misses.jpg')


if __name__ == '__main__':
    main()
