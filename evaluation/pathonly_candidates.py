"""사용자 확정 기준의 경로 오차단·누락을 함께 비교할 고정 문구다."""
from src.fast_queries import PATH_BINARY

BASE=PATH_BINARY[1]
LABELS={'clear':'clear','blocked':'blocked_suspected'}
OLD='A view ending at the face of stored goods, a rack, a workbench or a wall is blocked when no onward or side passage is visible.'
NEAR='A nearby obstacle filling the onward passage is blocked. A distant wall or storage face beyond a continuing open aisle does not by itself make the aisle blocked.'
SIDE='A passage may run sideways across the foreground or turn left or right; it need not lead toward the image center.'

CANDIDATES={
    'baseline':BASE,
    'side_add':BASE.replace('An isolated patch',SIDE+'\nAn isolated patch'),
    'near_replace':BASE.replace(OLD,NEAR),
    'near_side':BASE.replace(OLD,NEAR).replace('An isolated patch',SIDE+'\nAn isolated patch'),
    'border_rule':BASE.replace(OLD,'Distinguish an obstacle across the passage from racks or walls along its border. A visible cross-aisle in front of a wall or rack is clear.'),
    'near_gap':BASE.replace(OLD,NEAR).replace('An isolated patch of empty foreground is insufficient for clear. Inspect the visible floor connection.',
        'An isolated patch of floor before a close obstacle, a thin gap, or floor visible only behind the obstacle is insufficient for clear. Look for a continuous passage around it.'),
    'visual_examples':'''Assess the visible passage in this warehouse image. Return ONLY clear or blocked.
clear: a continuing open aisle, an open floor area, or a visible turn or cross-aisle in front of the camera.
blocked: a nearby person, vehicle, load, rack, workbench or wall interrupts the onward passage without a visible open continuation.
Examples of the rule, not descriptions of this image:
- A wall or storage rack along the side of an open aisle: clear.
- An open aisle continuing toward distant shelves: clear.
- A person or vehicle beside an open aisle: clear.
- Close cargo or a rack ending the passage with only an isolated floor patch in front: blocked.
- Floor glimpsed behind an obstacle without a visible connection around it: blocked.
Judge this image using visible evidence only. Do not infer hidden routes, movement or physical clearance. No explanation.''',
    'floor_first':'''Look first at the visible floor in the lower part of this image, then follow the passage ahead and to either side.
Return ONLY clear or blocked.
clear: the foreground opens into a continuing aisle, a visible turn, or an open cross-aisle. The passage may run horizontally across the image.
blocked: a close person, vehicle, cargo, rack or wall occupies or ends the passage, with no visible continuing aisle around it.
A wall or shelf bordering an aisle is not an obstacle across the aisle. A distant object beyond a long open aisle does not make the visible aisle blocked.
A small empty patch before a nearby obstacle is not a continuing passage. Do not assume a route behind racks or cargo. No explanation.''',
}

def candidates():return [(name,prompt,LABELS) for name,prompt in CANDIDATES.items()]
