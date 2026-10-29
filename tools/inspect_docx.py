import json
import sys
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph


def paragraph_info(paragraph):
    p_pr = paragraph._p.pPr
    return {
        "style": paragraph.style.name if paragraph.style else None,
        "text": paragraph.text,
        "alignment": str(paragraph.alignment),
        "page_break_before": bool(
            p_pr is not None
            and p_pr.find(qn("w:pageBreakBefore")) is not None
        ),
    }


def main() -> None:
    path = Path(sys.argv[1])
    doc = Document(path)
    payload = {
        "path": str(path),
        "paragraph_count": len(doc.paragraphs),
        "table_count": len(doc.tables),
        "inline_shapes": len(doc.inline_shapes),
        "sections": [
            {
                "page_width": section.page_width,
                "page_height": section.page_height,
                "top_margin": section.top_margin,
                "bottom_margin": section.bottom_margin,
                "left_margin": section.left_margin,
                "right_margin": section.right_margin,
            }
            for section in doc.sections
        ],
        "paragraphs": [paragraph_info(p) for p in doc.paragraphs],
        "tables": [],
        "body_order": [],
    }
    for table_index, table in enumerate(doc.tables):
        table_data = {
            "index": table_index,
            "style": table.style.name if table.style else None,
            "rows": [],
        }
        for row_index, row in enumerate(table.rows):
            table_data["rows"].append(
                {
                    "index": row_index,
                    "cells": [
                        {
                            "text": cell.text,
                            "paragraphs": [paragraph_info(p) for p in cell.paragraphs],
                        }
                        for cell in row.cells
                    ],
                }
            )
        payload["tables"].append(table_data)
    paragraph_index = {id(p._p): i for i, p in enumerate(doc.paragraphs)}
    table_index = {id(t._tbl): i for i, t in enumerate(doc.tables)}
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            paragraph = Paragraph(child, doc)
            payload["body_order"].append(
                {
                    "type": "paragraph",
                    "index": paragraph_index.get(id(child)),
                    "style": paragraph.style.name if paragraph.style else None,
                    "text": paragraph.text,
                    "drawings": len(child.xpath(".//w:drawing")),
                    "page_breaks": len(child.xpath(".//w:br[@w:type='page']")),
                }
            )
        elif child.tag == qn("w:tbl"):
            table = Table(child, doc)
            payload["body_order"].append(
                {
                    "type": "table",
                    "index": table_index.get(id(child)),
                    "rows": len(table.rows),
                    "cols": len(table.columns),
                    "text": " | ".join(cell.text for cell in table.rows[0].cells),
                }
            )
    if len(sys.argv) > 2 and sys.argv[2] == "--summary":
        payload = {
            "paragraph_count": payload["paragraph_count"],
            "table_count": payload["table_count"],
            "inline_shapes": payload["inline_shapes"],
            "sections": payload["sections"],
            "body_order": payload["body_order"],
        }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
