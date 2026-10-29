"""현재 장면과 검색 참고 자료를 구분하여 Edge-LLM 다중 이미지 입력을 구성한다."""
import base64
import mimetypes
from pathlib import Path


REFERENCE_INSTRUCTION = (
    'The following images are retrieved REFERENCE EXAMPLES, not observations of the CURRENT SCENE. '
    'Retrieval can be wrong. Use examples only to understand object appearance. '
    'Do not count people/equipment visible only in references as present in the current scene. '
    'Judge visibility and path using the CURRENT SCENE geometry only. '
    'A reference category or similarity score is not proof that it appears in the current scene.'
)


def image_block(path):
    """파일 읽기와 base64 구성을 호출 지연에 포함할 수 있도록 입력 구성 단계에서 수행한다."""
    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0] or 'image/png'
    uri = 'data:' + mime + ';base64,' + base64.b64encode(path.read_bytes()).decode('ascii')
    return {'type': 'image_url', 'image_url': {'url': uri}}


def build_rag_messages(scene_path, prompt, references):
    """종류 정답·평가 메모 없이 현재 장면과 참고 사진·설명·종류 ID만 전달한다."""
    content = [{'type': 'text', 'text': 'CURRENT SCENE. This is the only image to assess.'}, image_block(scene_path)]
    if references:
        content.append({'type': 'text', 'text': REFERENCE_INSTRUCTION})
        for number, ref in enumerate(references, 1):
            text = (f'REFERENCE EXAMPLE {number}: reference_id={ref["reference_id"]}; '
                    f'category_id={ref["object_id"]}; category={ref["class_name"]}. '
                    f'Appearance description: {ref["description"]}')
            content.extend([{'type': 'text', 'text': text}, image_block(ref['image_path'])])
    content.append({'type': 'text', 'text': prompt})
    return [{'role': 'user', 'content': content}]
