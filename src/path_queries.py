"""경로의 가까운 차단 대상과 통로 옆 보관물을 구분하는 개발용 후보들이다."""

STATES = {"clear": "clear", "blocked": "blocked_suspected", "unavailable": "unavailable", "unknown": "unknown"}
BOOL = {"yes": "blocked_suspected", "no": "clear", "unavailable": "unavailable", "unknown": "unknown"}

CANDIDATES = {
    "simple_reference": ("""Look at the floor and the space ahead. Is there a visible open passage continuing through the scene, including beside objects?
Answer only yes, no, unavailable, or unknown.
Answer no only when visible people, equipment or cargo obstruct the onward passage and no open continuation is visible.
Use unavailable if blur or darkness prevents assessment, and unknown if the passage is ambiguous.
Do not judge safety or physical clearance.""",
        {"yes": "clear", "no": "blocked_suspected", "unavailable": "unavailable", "unknown": "unknown"}),
    "near_blocker": ("""Is the immediate onward passage in front of the camera obstructed by a nearby person, transport equipment or cargo?
Answer only yes, no, unavailable, or unknown.
An obstacle must occupy the passage, not merely stand beside it. A close person or cart across the passage counts even when a small floor patch is visible behind it.
Do not treat racks, a distant wall, or stored goods at the far boundary of an otherwise open floor area as an obstacle in the passage.
Use unavailable for unreadable images and unknown for ambiguous evidence. Judge visible obstruction, not physical clearance or safety.""", BOOL),
    "floor_connection": ("""Assess the connection from the floor immediately in front of the camera into the onward passage.
Return only clear, blocked, unavailable, or unknown.
blocked: a recognizable person, cart, transport vehicle or cargo interrupts that passage. A small isolated floor patch behind the obstacle does not establish an open connection.
clear: a connected open floor passage is visible from the foreground onward, ahead or to a side. Objects beside that open passage do not block it.
Stored goods or a wall bordering an open floor area do not establish blockage by themselves.
unavailable: image quality prevents assessment. unknown: the passage or evidence is ambiguous.
Use visible evidence only; do not estimate safety or physical clearance.""", STATES),
    "central_obstacle": ("""Is a nearby person, cart, transport vehicle or load visibly occupying and interrupting the main passage directly ahead of the camera?
Answer only yes, no, unavailable, or unknown.
Look at the passage through the lower-middle part of the image. Do not count objects standing beside it or distant storage faces beyond open foreground floor.
Use no when a connected open passage is visible beside the objects. A thin edge gap or disconnected patch of floor behind a close obstacle is insufficient.
Use unavailable if unreadable, unknown if ambiguous. Use visible evidence only.""", BOOL),
    "obstacle_type": ("""What visibly obstructs the immediate onward passage in front of the camera?
Return only one word: person, equipment, cargo, none, unavailable, or unknown.
Choose person/equipment/cargo only for an identifiable object that interrupts the passage, with no clearly connected open continuation from the foreground.
Objects beside an open passage, a distant wall, or stored goods bordering an open floor area do not establish obstruction; choose none.
A small floor patch beyond a nearby obstacle is not an open continuation from the camera.
Use unavailable if image quality prevents assessment, unknown if the evidence is ambiguous. Do not infer safety or hidden objects.""",
        {"person": "blocked_suspected", "equipment": "blocked_suspected", "cargo": "blocked_suspected",
         "none": "clear", "unavailable": "unavailable", "unknown": "unknown"}),
    "passage_examples": ("""Judge visible blockage of the immediate onward passage in this warehouse image.
Return only clear, blocked, unavailable, or unknown.
Examples of the rule:
- A forklift parked beside a continuing open aisle: clear.
- Boxes or racks bordering a broad open floor area: clear.
- A nearby person or cart across the aisle, hiding its continuation: blocked.
- Cargo filling the onward aisle with only an isolated floor patch before it: blocked.
These examples describe the rule, not the contents of this image.
Judge the actual image. Do not assume a route through a distant wall or stored goods. Use unavailable for unreadable images, unknown for ambiguous evidence. Do not judge physical clearance or safety.""", STATES),
    "near_person_cart": ("""Look at the camera's immediate onward travel space. Does a person, mobile carrier or cargo cut across that space rather than stand to its side?
Answer only yes, no, unavailable, or unknown.
Answer yes when an identifiable object covers the passage and its continuation cannot be followed from the foreground. Floor visible only behind a close object is insufficient.
Answer no for an open floor area with objects along its sides or far boundary. Do not require a passage through a wall or storage face.
Use unavailable for unreadable images, unknown for ambiguous evidence. Use visible evidence only.""", BOOL),
}


def path_setting(name):
    """후보의 응답 매핑을 고정하고 이미지 번호나 정답을 입력에 포함하지 않는다."""
    if name not in CANDIDATES:
        raise ValueError("지원하지 않는 경로 후보입니다: " + name)
    prompt, labels = CANDIDATES[name]
    return "path", prompt, labels
