"""속도 실험의 입력 전처리와 프롬프트를 기존 기본값과 구분해 보존한다."""

import base64
import hashlib
import io


FAST_V2 = """Inspect this warehouse image using visible evidence only.
Return only p=<state>;e=<state>;r=<state>, without spaces or explanation.
p and e: present, not_observed, unknown.
r: clear, blocked_suspected, unavailable, unknown.
people: present if a person or a recognizable part of a person is visible; not_observed if none is identifiable in assessable regions; unknown if image quality or ambiguous evidence prevents assessment.
equipment: present if recognizable transport equipment is visible, including forklifts, pallet jacks, carts, AMRs or transport vehicles. Recognizable partial equipment counts. Fixed machines, racks, boxes and pallets alone are not transport equipment. not_observed if none is identifiable in assessable regions; unknown if a possible carrier cannot be distinguished reliably.
path: assess the visible onward passage independently of people and equipment presence. clear if an open floor passage visibly continues ahead or alongside objects. blocked_suspected if identifiable people, equipment or cargo obstruct the onward passage and no open continuation is visible. Objects beside an open passage do not establish blockage. Empty foreground floor alone does not establish an open continuation. Do not assume the passage must cross a distant wall or stored goods. unavailable if blur, darkness or occlusion prevents assessment without sufficient evidence of a blocking object; unknown if no passage is identifiable or evidence is ambiguous.
Do not infer hidden objects, movement, intent, physical clearance or safety."""

FAST_COMPACT = """Inspect the warehouse image. Output only p=<state>;e=<state>;r=<state>.
p/e values: present,not_observed,unknown. r values: clear,blocked_suspected,unavailable,unknown.
p: any identifiable person, including partial bodies, counts as present.
e: any identifiable forklift, pallet jack, cart, AMR or transport vehicle, including recognizable partial equipment, counts as present. Fixed machines, racks, boxes and pallets alone do not count. For p/e use not_observed if none is identifiable, unknown if assessment is ambiguous.
r: clear if an open floor passage visibly continues ahead or beside objects; blocked_suspected if identifiable people, equipment or cargo close the onward passage and no open continuation is visible; unavailable if blur, darkness or occlusion prevents assessment without an identifiable blocker; unknown if the passage or evidence is ambiguous. Empty foreground alone is insufficient for clear. Objects beside an open passage do not block it. Do not assume a route through stored goods or a distant wall.
Use only visible evidence. Do not infer hidden objects, movement, distance or safety. No spaces or explanation."""

FAST_KO = """창고 이미지를 보고 화면에서 확인되는 근거만으로 판단하세요.
출력은 공백이나 설명 없이 p=사람상태;e=운반장비상태;r=경로상태 형식으로 작성하세요.
p와 e의 허용값: present, not_observed, unknown.
r의 허용값: clear, blocked_suspected, unavailable, unknown.
사람(p): 사람으로 식별 가능한 신체 일부라도 보이면 present. 확인 가능한 영역에서 사람이 식별되지 않으면 not_observed. 화질이나 모호한 근거 때문에 판단하기 어려우면 unknown.
운반장비(e): 지게차, 핸드파레트, 운반카트, AMR, 운반 차량이 식별되면 present. 가려져 일부만 보여도 운반장비로 식별되면 포함하세요. 고정 설비, 선반, 상자, 팔레트 자체는 제외하세요. 식별되는 운반장비가 없으면 not_observed. 운반장비인지 구분하기 어려우면 unknown.
경로(r): 열린 바닥 통로가 앞으로 또는 물체 옆으로 이어지면 clear. 사람, 운반장비, 적재물이 통로를 막고 그 너머나 옆으로 이어지는 열린 통로가 보이지 않으면 blocked_suspected. 열린 통로 옆의 물체는 차단이 아닙니다. 가까운 바닥 일부가 비어 있는 것만으로 clear로 판단하지 마세요. 통로가 먼 벽이나 적재물을 통과해야 한다고 가정하지 마세요. 흐림, 어두움, 가림 때문에 평가할 수 없고 차단 물체의 근거도 부족하면 unavailable. 통로를 식별할 수 없거나 근거가 모호하면 unknown.
보이지 않는 물체, 이동, 의도, 거리, 실제 통과 가능 여부, 안전 여부를 추측하지 마세요."""


def prompt_settings(name):
    """후보마다 같은 허용값을 사용하고 출력 정답을 미리 지정하지 않는다."""
    from scripts.test_edgellm import output_settings
    original, guide = output_settings(True, "keyed", path_assessment="visible_scene", omit_visibility=True)
    equipment, _ = output_settings(True, "keyed", path_assessment="visible_scene", omit_visibility=True,
                                   prompt_variant="equipment_path_v1")
    mapped = FAST_V2.replace("Return only p=<state>;e=<state>;r=<state>, without spaces or explanation.",
        "Return ONLY three key=value pairs in order: p=people;e=equipment;r=path. Use the state words as values. No spaces or explanation.")
    prompts = {"original": original, "fast_v2": FAST_V2, "fast_compact": FAST_COMPACT,
               "fast_mapped": mapped, "fast_ko": FAST_KO, "equipment_v1": equipment}
    if name not in prompts:
        raise ValueError("지원하지 않는 속도 프롬프트입니다: " + name)
    return prompts[name], guide


def encode_frame(frame, max_edge, method="pil_lanczos"):
    """전체 장면을 유지하며 축소 방식만 명시적으로 바꾸고 실제 입력 해시를 남긴다."""
    height, width = frame.shape[:2]
    if method == "opencv_area":
        import cv2
        ratio = min(1.0, max_edge / max(height, width))
        size = (max(1, round(width*ratio)), max(1, round(height*ratio)))
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if ratio < 1 else frame
        ok, encoded = cv2.imencode(".png", small, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise RuntimeError("PNG 인코딩 실패")
        raw = encoded.tobytes()
    elif method == "pil_lanczos":
        from PIL import Image
        image = Image.fromarray(frame[:, :, ::-1]).convert("RGB")
        image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        size = image.size
        with io.BytesIO() as buffer:
            image.save(buffer, format="PNG")
            raw = buffer.getvalue()
    else:
        raise ValueError("지원하지 않는 전처리입니다: " + method)
    return "data:image/png;base64," + base64.b64encode(raw).decode(), {
        "decoded_size": [width, height], "sent_size": list(size),
        "sent_sha256": hashlib.sha256(raw).hexdigest(), "method": method}


def encode_query_frames(frame, max_edge, method, path_mode):
    """같은 해상도는 한 번만 전처리하고 항목별 실제 입력 정보를 보존한다."""
    from src.fast_queries import query_image_edges
    edges=query_image_edges(path_mode,max_edge)
    if len(set(edges.values()))==1:
        return encode_frame(frame,max_edge,method)
    encoded={edge:encode_frame(frame,edge,method) for edge in sorted(set(edges.values()))}
    uris={field:encoded[edge][0] for field,edge in edges.items()}
    metadata=dict(encoded[max_edge][1],per_field={field:encoded[edge][1] for field,edge in edges.items()},
                  query_image_edges=edges,unique_encoded_images=len(encoded))
    return uris,metadata


def encode_file(path, max_edge, method):
    """원본 파일 해시는 정확도 정답과의 동일성 확인에만 사용한다."""
    raw = path.read_bytes()
    if method == "pil_lanczos":
        from PIL import Image
        with Image.open(io.BytesIO(raw)) as source:
            original_size = source.size
            image = source.convert("RGB")
            image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            with io.BytesIO() as buffer:
                image.save(buffer, format="PNG")
                media = buffer.getvalue()
            metadata = {"decoded_size": list(original_size), "sent_size": list(image.size),
                        "sent_sha256": hashlib.sha256(media).hexdigest(), "method": method}
            uri = "data:image/png;base64," + base64.b64encode(media).decode()
    else:
        import cv2
        import numpy as np
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("이미지 디코딩 실패: " + str(path))
        uri, metadata = encode_frame(frame, max_edge, method)
    metadata["source_sha256"] = hashlib.sha256(raw).hexdigest()
    return uri, metadata
