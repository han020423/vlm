"""확정 개발110장에서 선택한 작은 출력 보정값을 고정한다.

문장과 허용값, 사람 질문은 기존 이진형과 같다. 두 항목의 애매한 응답에만
동일한 logit_bias를 적용한다. 프레임·장면·정답에 따른 개별 보정은 없다.
"""

REFINED_MODE = "state_refined_v1"
DETAIL_MODE = "state_detail_v1"
WORD_BIASES = {"equipment": {"no": 0.25}, "path": {"clear": 0.3}}
