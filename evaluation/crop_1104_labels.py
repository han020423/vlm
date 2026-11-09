"""11/04 재생 물체 304개(manifest 순서)의 정답. Claude가 모델 답을 가린 사진으로 정함(사용자 확인 전).

값은 맞다고 인정하는 카테고리 묶음. BAD는 크롭 자체가 나쁜 것(여러 물체 섞임, 불빛·반사, 검은 천처럼 판단 불가)으로, 맞음 없이 따로 센다.
벽 액자는 structure와 item 모두, 사람이 든 가방은 person과 item 모두, 검은 장비 받침은 vehicle과 item 모두 인정한다.
"""
BAD = {4, 8, 13, 14, 23, 57, 95, 99, 172, 178, 266, 274, 286, 289}
PERSON = {104}
VEHICLE = {7, 10, 26, 29, 32, 39, 42, 45, 48, 51, 55, 56, 59, 64, 72, 75, 78, 83, 86, 88, 89, 91, 93, 198, 207, 240, 243, 252}
STRUCTURE = {98, 100, 101, 102, 107, 108, 115, *range(258, 266), *range(267, 272), 287, 290, 291, *range(293, 304)}
FRAME = {105, 106, 109, 110, 111, 113, 114, 117, 118, 119, 120, 141}
CARRIED = {103, 127}
RIG = {277, 280, 283}


def truth(n):
    if n in BAD:
        return None
    if n in PERSON:
        return {'person'}
    if n in VEHICLE:
        return {'vehicle'}
    if n in STRUCTURE:
        return {'structure'}
    if n in FRAME:
        return {'structure', 'item'}
    if n in CARRIED:
        return {'person', 'item'}
    if n in RIG:
        return {'vehicle', 'item'}
    return {'item'}
