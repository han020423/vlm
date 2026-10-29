import copy
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph
from docx.table import Table
from docx.shared import Inches


def set_paragraph_text(paragraph, text):
    """Replace text while preserving paragraph properties and first-run styling."""
    first_rpr = None
    for run in paragraph.runs:
        if run._r.rPr is not None:
            first_rpr = copy.deepcopy(run._r.rPr)
            break
    for child in list(paragraph._p):
        if child.tag.endswith("}pPr"):
            continue
        paragraph._p.remove(child)
    run = paragraph.add_run(text)
    if first_rpr is not None:
        run._r.insert(0, first_rpr)


def find_paragraph(document, text):
    for paragraph in document.paragraphs:
        if paragraph.text == text:
            return paragraph
    raise ValueError(f"Paragraph not found: {text}")


def clone_paragraph_after(source, text):
    new_p = copy.deepcopy(source._p)
    source._p.addnext(new_p)
    paragraph = Paragraph(new_p, source._parent)
    set_paragraph_text(paragraph, text)
    return paragraph


def clone_paragraph_before(source, template, text):
    new_p = copy.deepcopy(template._p)
    source._p.addprevious(new_p)
    paragraph = Paragraph(new_p, source._parent)
    set_paragraph_text(paragraph, text)
    return paragraph


def clear_cell(cell):
    tc = cell._tc
    tc_pr = tc.tcPr
    for child in list(tc):
        if child is tc_pr:
            continue
        tc.remove(child)
    paragraph = OxmlElement("w:p")
    tc.append(paragraph)


def clone_image_table_after(anchor_paragraph, reference_table, image_path, width_inches):
    new_tbl = copy.deepcopy(reference_table._tbl)
    anchor_paragraph._p.addnext(new_tbl)
    table = Table(new_tbl, anchor_paragraph._parent)
    cell = table.cell(0, 0)
    clear_cell(cell)
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(image_path), width=Inches(width_inches))
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    return table


def find_reference_image_table(document):
    for table in document.tables:
        if len(table.rows) == 1 and len(table.columns) == 1 and table._tbl.xpath(".//w:drawing"):
            return table
    raise ValueError("Reference image table not found")


def find_table_by_first_column(document, label):
    for table in document.tables:
        for row in table.rows:
            if row.cells and row.cells[0].text.strip() == label:
                return table
    raise ValueError(f"Table row not found: {label}")


def update_metric(table, label, value, result=None, note=None):
    for row in table.rows:
        if row.cells[0].text.strip() == label:
            set_paragraph_text(row.cells[1].paragraphs[0], value)
            if result is not None:
                set_paragraph_text(row.cells[2].paragraphs[0], result)
            if note is not None:
                set_paragraph_text(row.cells[3].paragraphs[0], note)
            return
    raise ValueError(f"Metric not found: {label}")


def update_package_version(document, package_name, version):
    for table in document.tables:
        for row in table.rows:
            if len(row.cells) >= 3 and row.cells[1].text.strip() == package_name:
                set_paragraph_text(row.cells[2].paragraphs[0], version)
                return
    raise ValueError(f"Package not found: {package_name}")


def update_section5(document):
    heading_51 = find_paragraph(document, "5.1 현재 확인 결과")
    heading_52 = find_paragraph(document, "5.2 후속 작업")

    body = list(document._element.body)
    start = body.index(heading_51._p) + 1
    end = body.index(heading_52._p)
    section_51 = [Paragraph(el, document._body) for el in body[start:end] if el.tag.endswith("}p")]
    bullets_51 = [p for p in section_51 if p.style.name == "List Paragraph"]
    notes_51 = [p for p in section_51 if p.style.name != "List Paragraph" and p.text]
    if len(bullets_51) < 4 or not notes_51:
        raise ValueError("Unexpected section 5.1 structure")

    note = notes_51[-1]
    new_items = [
        "J4012에 JetPack 5.1.3 기반 VLM 개발환경을 구성하고 PyTorch에서 CUDA GPU가 정상 인식되는 것을 확인하였다.",
        "Qwen2-VL-2B-Instruct 모델로 샘플 이미지 질의응답을 실행하여 장면 설명 결과가 정상 생성되는 것을 확인하였다.",
        "모델 로딩 13.634초, 이미지 추론 15.682초, 생성 속도 1.148 token/s, 최대 CUDA 메모리 5.218 GiB를 측정하였다.",
    ]
    for item in new_items:
        clone_paragraph_before(note, bullets_51[-1], item)
    set_paragraph_text(
        note,
        "단, Nav2 확인 결과는 TurtleBot 기반 시뮬레이션 환경 기준이며 실제 AMR 장비에서 검증한 결과가 아니다. VLM 확인 결과도 샘플 이미지 기준이므로 실제 AMR 카메라 입력과 운용 조건에서 추가 검증이 필요하다.",
    )

    body = list(document._element.body)
    start = body.index(heading_52._p) + 1
    section_52 = [Paragraph(el, document._body) for el in body[start:] if el.tag.endswith("}p")]
    bullets_52 = [p for p in section_52 if p.style.name == "List Paragraph"]
    if len(bullets_52) < 4:
        raise ValueError("Unexpected section 5.2 structure")
    followups = [
        "J4012에 실제 AMR 카메라 입력을 연결하고 현장 영상 기반 VLM 추론을 검증한다.",
        "TOP800B와 J4012 간 Ethernet 데이터 송수신 인터페이스 및 메시지 형식을 정의한다.",
        "실제 AMR 센서 및 모터 드라이버(장비의 센서·모터와 ROS 2를 연결하는 프로그램)를 연동한다.",
        "실제 AMR에서 Nav2 주행 기능을 검증한다.",
        "VLM 응답시간 개선을 위해 입력 해상도, 전력 모드 및 추론 최적화 방안을 검토한다.",
    ]
    for paragraph, text in zip(bullets_52[:4], followups[:4]):
        set_paragraph_text(paragraph, text)
    clone_paragraph_after(bullets_52[3], followups[4])


def main():
    source = Path(sys.argv[1])
    output = Path(sys.argv[2])
    env_image = Path(sys.argv[3])
    inference_image = Path(sys.argv[4])

    document = Document(source)
    reference_image_table = find_reference_image_table(document)

    metrics = find_table_by_first_column(document, "CUDA GPU 인식")
    update_metric(metrics, "모델 로딩", "13.634초", "정상", "프로젝트 내부 캐시 사용")
    update_metric(metrics, "이미지 추론", "15.682초", "정상", "출력 18 token")
    update_metric(metrics, "생성 속도", "1.148 token/s", "측정 완료", "15 W 전력 모드 기준")
    update_package_version(document, "NVIDIA Jetson용 PyTorch", "2.1.0a0+41361538.nv23.06")

    heading_33 = find_paragraph(document, "3.3 VLM 모델 추론 확인")
    caption_template = find_paragraph(document, "[표 3-3] Qwen2-VL-2B 모델 추론 확인 결과")
    caption_env = clone_paragraph_before(
        heading_33,
        caption_template,
        "[그림 3-1] J4012 VLM 패키지 및 CUDA GPU 인식 확인",
    )
    caption_env.paragraph_format.keep_with_next = True
    clone_image_table_after(caption_env, reference_image_table, env_image, 5.95)

    conclusion = find_paragraph(
        document,
        '샘플 이미지에 대한 응답은 "A woman and a dog are sitting on a sandy beach, playing with each other."로 생성되었으며, 이미지의 주요 장면을 정상적으로 설명하였다. 이에 따라 J4012에서 이미지 파일을 입력받아 VLM 추론을 수행하는 기본 개발환경 구성이 완료되었음을 확인하였다.',
    )
    caption_inference = clone_paragraph_before(
        conclusion,
        caption_template,
        "[그림 3-2] Qwen2-VL-2B 샘플 이미지 추론 결과",
    )
    caption_inference.paragraph_format.keep_with_next = True
    clone_image_table_after(caption_inference, reference_image_table, inference_image, 6.20)

    update_section5(document)
    document.save(output)
    print(output)


if __name__ == "__main__":
    main()
