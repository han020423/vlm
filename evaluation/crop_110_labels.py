"""110장 FastSAM 잘라낸 물체(selected.json 번호)의 정답. Claude가 사진을 보고 정함(사용자 확인 전).

분류: person / vehicle / cargo / fixed / other. 값은 (분류, 맞다고 인정하는 단어들). 바닥 조각·어두움·흐림·여러 물체가 섞인 것은 넣지 않았다.
"""
P = ('person', {'person'})
V = ('vehicle', {'robot', 'cart'})
C = ('cargo', {'box', 'pallet', 'drum', 'bag', 'bin'})
BOX = ('cargo', {'box'})
PAL = ('cargo', {'pallet'})
BAG = ('cargo', {'bag'})
BIN = ('cargo', {'bin'})
RACK = ('fixed', {'rack', 'shelf'})
DOOR = ('fixed', {'door'})
WALL = ('fixed', {'wall'})
PIL = ('fixed', {'pillar'})
BAR = ('fixed', {'barrier', 'pillar'})
OTH = ('other', {'other', 'machine', 'barrier'})

LABELS = {
    0: V, 2: P, 3: P, 4: P, 5: P, 6: V, 7: V, 8: V, 9: V, 10: V, 11: C, 12: C, 13: PAL, 14: BIN, 15: RACK, 22: DOOR, 27: BOX, 28: V, 30: RACK,
    31: C, 32: P, 33: P, 34: P, 35: P, 36: V, 37: P, 38: C, 39: OTH, 40: BOX, 41: RACK, 42: PIL, 43: C, 45: C, 46: C, 47: V, 49: BOX, 50: C,
    51: BAG, 52: BAG, 53: PAL, 54: RACK, 55: RACK, 56: DOOR, 57: BOX, 58: DOOR, 59: PAL, 61: C, 62: C, 63: C, 64: BOX, 66: C, 67: PAL, 68: PAL, 69: P,
    71: BAR, 73: PAL, 74: P, 75: P, 77: BOX, 78: C, 79: BAR, 80: C, 84: V, 85: BOX, 86: BOX, 87: V, 88: V, 89: C, 90: C,
    95: WALL, 96: OTH, 100: V, 109: OTH, 110: WALL, 115: RACK, 116: WALL, 122: V, 132: RACK,
    140: OTH, 152: OTH, 161: V, 167: C, 170: C, 173: C, 183: DOOR, 187: WALL, 188: C, 191: DOOR, 193: C, 194: C, 195: RACK, 197: BOX,
}
