"""장문 반복 목록을 수동 번역한 구절로 치환해 반복 횟수와 순서를 보존한다."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'.cache/scene_amr_translation'
units=json.loads((CACHE/'units.json').read_text(encoding='utf-8'))
maps={
    50:{'  Other objects: ':'  기타 객체: ', '1 large white door':'큰 흰 문 1개',
        '1 red fire extinguisher':'빨간 소화기 1개','1 black trash bin':'검은 쓰레기통 1개',
        '1 black box':'검은 상자 1개','1 black table':'검은 테이블 1개','1 black chair':'검은 의자 1개','1 black shelf':'검은 선반 1개'},
    173:{'- Objects: ':'- 객체: ',
        'A person in a yellow vest and blue jeans walking on the right side of the passage':'통로 오른쪽을 걷는 노란 조끼와 청바지 차림의 사람',
        'a red forklzeug and a blue hand truck beside the passage':'통로 옆의 빨간 forklzeug와 파란 핸드 트럭',
        'a red forklzeug on the left side of the passage':'통로 왼쪽의 빨간 forklzeug',
        'a blue plastic bin on the right side of the passage':'통로 오른쪽의 파란 플라스틱 통',
        'a red metal cart on the left side of the passage':'통로 왼쪽의 빨간 금속 카트',
        'a red metal cart on the right side of the passage':'통로 오른쪽의 빨간 금속 카트'}
}
output={}
for number,mapping in maps.items():
    text=units[number-1]
    for source,target in mapping.items():
        assert source in text
        text=text.replace(source,target)
    # 미번역 영어는 원문 그대로 보존하는 비표준 객체명만 허용한다.
    import re
    assert not re.search('[A-Za-z]',text.replace('forklzeug','')),text
    output[str(number)]=text+' [원문이 여기서 끊김]'
(CACHE/'ko_repetitions.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('Repeated lists preserved:',list(output))
