"""11/04 노트북 실시간 기록: 같은 프레임의 VLM 사람·장비 답과 물체 정보(YOLO·등록 이름)를 사진 정답과 비교한다.

정답은 Claude가 사진 156장을 보고 정함(사용자 확인 전). "사람·운반장비가 사진에 보이는가" 기준, 판별이 어려운 장은 애매로 뺀다.
VLM 결과가 사진 시각과 0.35초 안으로 맞는 장만 센다. 장비 = 등록 our_amr 또는 YOLO AMR·cart·forklift·palletjack.
입력 물체 목록은 VLM이 답한 그 프레임의 object_context(pe_index.json, 시트 스크립트가 만듦).
실행: python evaluation/compare_people_equipment_live.py <pe_index.json> <출력 json>
"""
from collections import Counter
import json
import sys

r = lambda a, b: set(range(a, b + 1))
PERSON = r(65, 70) | r(84, 112)
PERSON_UNCLEAR = r(113, 116)
EQUIP = r(5, 26) | r(29, 42) | r(60, 78) | r(93, 151)
EQUIP_UNCLEAR = r(0, 4) | {27, 28, 92} | r(43, 59)
EQ = {'registered:our_amr', 'AMR', 'cart', 'forklift', 'palletjack'}


def main():
    idx = json.load(open(sys.argv[1]))
    out = {}
    wrong = {}
    for f, truth, unclear, pred in (('people', PERSON, PERSON_UNCLEAR, lambda e: 'person' in e['classes']),
                                    ('equipment', EQUIP, EQUIP_UNCLEAR, lambda e: bool(EQ & set(e['classes'])))):
        c = Counter(); w = {'VLM만 맞음': [], 'obj만 맞음': [], '둘 다 틀림': []}
        for e in idx:
            n = e['n']
            if abs(e['dt']) > .35:
                c['시각 차이 제외'] += 1; continue
            if n in unclear:
                c['애매 제외'] += 1; continue
            gt = n in truth; v = e[f] == 'present'; o = pred(e)
            c['n'] += 1; c['정답 있음'] += gt; c['VLM 맞음'] += v == gt; c['물체 맞음'] += o == gt
            c['VLM 놓침'] += gt and not v; c['물체 놓침'] += gt and not o; c['VLM 오탐'] += v and not gt; c['물체 오탐'] += o and not gt
            c['합침 맞음'] += (v or o) == gt
            if v == gt and o != gt: w['VLM만 맞음'].append(n)
            if o == gt and v != gt: w['obj만 맞음'].append(n)
            if o != gt and v != gt: w['둘 다 틀림'].append(n)
        out[f] = dict(c); wrong[f] = w
        print(f, dict(c)); print('  ', w)
    json.dump(dict(score=out, frames=wrong), open(sys.argv[2], 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
