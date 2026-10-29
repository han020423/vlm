import copy
import sys
import zipfile
from pathlib import Path

from lxml import etree


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML_NS = "http://www.w3.org/XML/1998/namespace"
NS = {"w": W_NS}
W = f"{{{W_NS}}}"


def element_text(element) -> str:
    return "".join(element.xpath(".//w:t/text()", namespaces=NS))


def find_paragraph(body, exact_text: str):
    for paragraph in body.findall(f"{W}p"):
        if element_text(paragraph) == exact_text:
            return paragraph
    raise ValueError(f"Paragraph not found: {exact_text}")


def clone_paragraph(source, text: str):
    paragraph = copy.deepcopy(source)
    paragraph_properties = paragraph.find(f"{W}pPr")
    first_run_properties = paragraph.find(f".//{W}rPr")
    for child in list(paragraph):
        if child is not paragraph_properties:
            paragraph.remove(child)
    run = etree.SubElement(paragraph, f"{W}r")
    if first_run_properties is not None:
        run.append(copy.deepcopy(first_run_properties))
    text_element = etree.SubElement(run, f"{W}t")
    if text[:1].isspace() or text[-1:].isspace():
        text_element.set(f"{{{XML_NS}}}space", "preserve")
    text_element.text = text
    return paragraph


def set_cell_text(cell, text: str) -> None:
    paragraphs = cell.findall(f"{W}p")
    if not paragraphs:
        paragraph = etree.SubElement(cell, f"{W}p")
    else:
        paragraph = paragraphs[0]
        for extra in paragraphs[1:]:
            cell.remove(extra)
    paragraph_properties = paragraph.find(f"{W}pPr")
    first_run_properties = paragraph.find(f".//{W}rPr")
    for child in list(paragraph):
        if child is not paragraph_properties:
            paragraph.remove(child)
    run = etree.SubElement(paragraph, f"{W}r")
    if first_run_properties is not None:
        run.append(copy.deepcopy(first_run_properties))
    text_element = etree.SubElement(run, f"{W}t")
    if text[:1].isspace() or text[-1:].isspace():
        text_element.set(f"{{{XML_NS}}}space", "preserve")
    text_element.text = text


def clone_table(source_table, rows):
    table = copy.deepcopy(source_table)
    table_rows = table.findall(f"{W}tr")
    while len(table_rows) > len(rows):
        table.remove(table_rows.pop())
    if len(table_rows) < len(rows):
        template_row = copy.deepcopy(table_rows[-1])
        while len(table_rows) < len(rows):
            new_row = copy.deepcopy(template_row)
            table.append(new_row)
            table_rows.append(new_row)
    for row_element, values in zip(table_rows, rows):
        cells = row_element.findall(f"{W}tc")
        if len(cells) != len(values):
            raise ValueError(f"Expected {len(values)} cells but found {len(cells)}")
        for cell, value in zip(cells, values):
            set_cell_text(cell, value)
    return table


def find_reference_table(body):
    children = list(body)
    for index, child in enumerate(children):
        if child.tag == f"{W}p" and element_text(child).startswith("[표 2-1]"):
            for candidate in children[index + 1 :]:
                if candidate.tag == f"{W}tbl":
                    return candidate
    raise ValueError("Reference table not found")


def build_fragments(body):
    heading2 = find_paragraph(body, "2.2 ROS 2 Jazzy 및 Nav2 구성")
    body_paragraph = find_paragraph(
        body,
        "ROS 2 Jazzy(센서·모터·주행 프로그램을 연결하는 로봇 소프트웨어)와 Nav2(지도에서 목적지까지의 이동 경로를 계산하고 주행을 제어하는 기능)를 설치하였다. 지도 작성, 위치 확인, 바퀴 구동 제어, 데이터 통신, 화면 확인에 필요한 주요 프로그램도 함께 구성했으며, 확인한 버전은 아래와 같다.",
    )
    caption = find_paragraph(body, "[표 2-1] TOP800B 주요 설치 프로그램 및 버전")
    reference_table = find_reference_table(body)

    system_rows = [
        ["구분", "프로그램 / 구성요소", "버전 / 사양", "역할"],
        ["하드웨어", "J4012 / Jetson Orin NX", "16 GB", "VLM GPU 추론 장치"],
        ["운영체제", "Ubuntu", "20.04.6 LTS", "개발용 운영체제"],
        ["NVIDIA 플랫폼", "JetPack", "5.1.3", "Jetson 드라이버 및 GPU 기반 환경"],
        ["시스템 소프트웨어", "L4T", "R35.5.0", "커널 및 보드 지원 패키지"],
        ["GPU 연산", "CUDA", "11.4", "GPU 병렬 연산"],
        ["딥러닝 연산", "cuDNN", "8.6", "신경망 연산 가속"],
        ["추론 최적화", "TensorRT", "8.5.2", "추론 최적화 라이브러리"],
        ["Python", "Python", "3.8.10", "VLM 개발 및 실행 환경"],
        ["저장장치", "NVMe", "116 GB / 여유 88 GB", "가상환경·모델 파일 저장"],
    ]

    package_rows = [
        ["구분", "프로그램 / 구성요소", "버전", "역할"],
        ["추론 프레임워크", "NVIDIA Jetson용 PyTorch", "2.1.0a0+nv23.06", "CUDA GPU 기반 모델 실행"],
        ["모델 라이브러리", "Transformers", "4.46.3", "VLM 및 Processor 로딩"],
        ["모델 로딩", "Accelerate", "0.34.2", "GPU 모델 배치 및 로딩"],
        ["이미지 처리", "Pillow", "10.4.0", "입력 이미지 읽기 및 변환"],
        ["수치 연산", "NumPy", "1.24.4", "배열 및 전처리 연산"],
        ["가상환경", "Python venv", ".venv", "프로젝트 패키지 분리"],
        ["VLM 모델", "Qwen2-VL-2B-Instruct", "약 2B", "이미지와 문장 기반 질의응답"],
    ]

    test_rows = [
        ["검증 항목", "측정값", "결과", "비고"],
        ["CUDA GPU 인식", "Orin", "정상", "torch.cuda.is_available() = True"],
        ["모델 로딩", "12.317초", "정상", "프로젝트 내부 캐시 사용"],
        ["이미지 추론", "18.945초", "정상", "출력 18 token"],
        ["생성 속도", "0.95 token/s", "측정 완료", "15 W 전력 모드 기준"],
        ["최대 CUDA 메모리", "5.218 GiB", "정상", "J4012 16 GB 내 실행"],
        ["패키지 의존성", "pip check", "정상", "충돌 항목 없음"],
    ]

    return [
        clone_paragraph(heading2, "3.1 시스템 및 GPU 환경"),
        clone_paragraph(
            body_paragraph,
            "J4012에는 Jetson Orin NX 16GB 모듈과 Ubuntu 20.04 기반 JetPack 5.1.3 환경이 구성되어 있다. JetPack에 포함된 CUDA·cuDNN·TensorRT 버전을 확인하고, /home/hana/Desktop/vlm 폴더에서 VLM 개발환경을 구성하였다. Docker는 사용하지 않고 Python 가상환경을 적용하였다.",
        ),
        clone_paragraph(caption, "[표 3-1] J4012 시스템 및 GPU 환경"),
        clone_table(reference_table, system_rows),
        clone_paragraph(heading2, "3.2 VLM 개발환경 구성"),
        clone_paragraph(
            body_paragraph,
            "JetPack 5.1.x와 Python 3.8에 맞는 NVIDIA Jetson용 PyTorch를 설치하고 Transformers 기반의 VLM 추론환경을 구성하였다. 모델과 패키지는 프로젝트 폴더 안에서 관리하며, 모델 캐시는 models/huggingface 폴더에 저장하도록 구성하였다. 환경 확인, 이미지 추론 및 결과 저장을 위한 실행 스크립트도 함께 작성하였다.",
        ),
        clone_paragraph(caption, "[표 3-2] J4012 VLM 주요 설치 프로그램 및 모델"),
        clone_table(reference_table, package_rows),
        clone_paragraph(heading2, "3.3 VLM 모델 추론 확인"),
        clone_paragraph(
            body_paragraph,
            "경량 VLM인 Qwen2-VL-2B-Instruct를 이용하여 샘플 이미지 질의응답을 수행하였다. PyTorch에서 Orin GPU와 CUDA 11.4를 정상 인식하였으며, 모델 로딩과 이미지 추론이 오류 없이 완료되는 것을 확인하였다. 측정 결과는 아래와 같다.",
        ),
        clone_paragraph(caption, "[표 3-3] Qwen2-VL-2B 모델 추론 확인 결과"),
        clone_table(reference_table, test_rows),
        clone_paragraph(
            body_paragraph,
            "샘플 이미지에 대한 응답은 \"A woman and a dog are sitting on a sandy beach, playing with each other.\"로 생성되었으며, 이미지의 주요 장면을 정상적으로 설명하였다. 이에 따라 J4012에서 이미지 파일을 입력받아 VLM 추론을 수행하는 기본 개발환경 구성이 완료되었음을 확인하였다.",
        ),
    ]


def main() -> None:
    source = Path(sys.argv[1])
    output = Path(sys.argv[2])
    with zipfile.ZipFile(source, "r") as archive:
        files = {name: archive.read(name) for name in archive.namelist()}

    root = etree.fromstring(files["word/document.xml"])
    body = root.find(f"{W}body")
    section4 = find_paragraph(body, "4. TOP800B-J4012 Ethernet 연동")
    insert_index = list(body).index(section4)
    for offset, fragment in enumerate(build_fragments(body)):
        body.insert(insert_index + offset, fragment)

    files["word/document.xml"] = etree.tostring(
        root, xml_declaration=True, encoding="UTF-8", standalone="yes"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    print(output)


if __name__ == "__main__":
    main()
