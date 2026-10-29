import sys
from pathlib import Path

import pypdfium2 as pdfium


def main() -> None:
    pdf_path = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    output_dir.mkdir(parents=True, exist_ok=True)
    document = pdfium.PdfDocument(pdf_path)
    for index, page in enumerate(document):
        image = page.render(scale=2).to_pil()
        image.save(output_dir / f"page-{index + 1}.png")
    print(f"rendered_pages={len(document)}")


if __name__ == "__main__":
    main()
