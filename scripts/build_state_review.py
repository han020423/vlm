"""기존 승인 상태 정답을 보존하고 50장 사람·장비·경로 재검토 화면을 만든다."""
import argparse
from copy import deepcopy
import hashlib
import html
import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
FIELDS = ('people', 'equipment', 'path')
NAMES = {'people': '사람 유무', 'equipment': '운반장비 유무', 'path': '경로'}
OPTIONS = {
    'people': {'present': '사람 있음', 'not_observed': '사람 미관찰', 'unknown': '미판정'},
    'equipment': {'present': '운반장비 있음', 'not_observed': '운반장비 미관찰', 'unknown': '미판정'},
    'path': {'clear': '열림', 'blocked_suspected': '막힘 의심', 'unavailable': '확인 불가', 'unknown': '미판정'},
}

# 전체 원본을 다시 본 검토 지점이다. 모델 출력·검색 순위를 참고하지 않았다.
# 기존 승인값을 자동 수정하지 않고 사용자 화면에서 별도 제안으로만 표시한다.
RECHECK = {
    1: (['path'], '중앙 운반차가 있어도 왼쪽 열린 바닥이 이어지는지 확인. 중앙 대상의 존재와 경로 막힘을 구분.'),
    2: (['path'], '가까운 사람이 중앙을 차지하지만 왼쪽 바닥은 열려 있음. 이 옆 공간을 경로로 인정할지 1번과 같은 기준으로 확인.'),
    3: (['path'], '사람과 상자·선반 뒤로 이어지는 이동 공간이 확인되지 않음. 단순히 가까운 사람이 있다는 이유로 막힘을 선택하지 않음.'),
    4: (['path'], '전경 바닥은 열려 있으나 기둥·장비 뒤의 연속 공간은 제한됨. 문·벽 앞 열린 바닥을 인정한 24·32·34번과 기준을 비교.'),
    6: (['people'], '오른쪽 먼 배경의 작은 몸통·다리 후보를 원본 크기로 확인. 빛 번짐 때문에 미판정인지, 사람으로 식별되는지 선택.'),
    7: (['people'], '암부의 주요 영역을 읽을 수 없어 미판정인지, 읽을 수 있는 영역에서 사람이 미관찰인지 구분.'),
    9: (['equipment'], '금속 적재 케이지의 하부가 바퀴인지 받침인지 확인. 적재 프레임 자체만으로 카트라고 판단하지 않음.'),
    10: (['path'], '앞쪽 선반으로 끝나는 공간과 왼쪽 열린 바닥을 함께 확인. 앞에 선반이 있다는 사실만으로 막힘은 아님.'),
    11: (['people', 'equipment', 'path'], '오른쪽과 안쪽이 매우 어두움. 미관찰과 미판정을 구분하고, 차단 물체가 확인되는지와 공간 자체를 못 읽는지도 구분.'),
    14: (['people'], '왼쪽 배경에서 머리·몸통 형태의 작업자들이 식별됨. 기존 사람 미판정 값을 사람 있음으로 수정하는 것을 제안.'),
    15: (['people', 'equipment'], '어두운 문 왼쪽 프레임·하부가 운반 카트로 식별되는지 원본으로 확인. 사람 유무의 불확실성과 장비 종류의 불확실성은 별개.'),
    17: (['people', 'equipment'], '전경 적재물 밑 운반부와 오른쪽 먼 장비를 각각 확인. 전경 종류가 불명확해도 배경의 운반장비가 식별되면 장비 있음.'),
    20: (['path'], '기존 사용자 확인으로 열림. 사람·적재물 앞까지 보이는 열린 바닥을 충분한 연속 공간으로 인정할지 이번에도 같은 기준으로 확인.'),
    24: (['path'], '카트·적재물과 뒤 벽 앞까지 바닥이 열려 있음. 기존 막힘 의심과 31·32·34번 열림의 차이를 원본에서 확인.'),
    25: (['equipment', 'path'], '사용자가 객체 종류를 빈 목록으로 수정해 확정했으므로 기존 카트 있음 제안을 철회. 사람·장비 상태는 이번 재검토에서 따로 확인. 경로 열림은 기존 사용자 확인값.'),
    26: (['equipment', 'path'], '중앙 금속 프레임의 바퀴/고정 받침 여부 확인. 경로는 기존 사용자 확인으로 열림이며 장비 불확실성과 별도로 판단.'),
    27: (['equipment'], '밖의 트럭·트레일러도 기존 운반장비 범위에 포함됨. 등록 5종의 종류를 모르더라도 식별 가능한 운반 차량이면 장비 있음.'),
    31: (['equipment', 'path'], '왼쪽 가장자리 적재 구조의 이동식 여부도 확인. 경로는 기존 사용자 확인으로 열림; 벽 앞 열린 바닥을 다른 사진에도 같은 기준으로 적용할지 확인.'),
    32: (['path'], '닫힌 문 앞까지 넓은 바닥이 열려 있어 기존 사용자 확인으로 열림. 문이 닫혔다는 사실과 사진 속 바닥 공간의 막힘을 구분.'),
    33: (['equipment'], '왼쪽 뒤 케이지의 하부와 전경 빈 금속 프레임의 받침을 따로 확인. 둘 중 하나라도 운반 카트로 식별되면 장비 있음.'),
    34: (['path'], '셔터 앞 중앙 바닥은 열려 있음. 기존 사용자 확인값을 유지해 보여주며 4·24·32번과 판단 기준을 비교.'),
    35: (['people', 'equipment'], '어두운 원거리 출입구 주변의 작은 대상은 사람/장비 구별이 어려움. 판독할 수 없는 영역 때문에 미판정인지 확인.'),
    38: (['people'], '오른쪽 먼 배경의 부분적인 작업자 형태를 확인. 얼굴·전신이 모두 보여야 사람 있음인 것은 아님.'),
    39: (['people'], '오른쪽 배경 안전조끼 작업자의 머리·몸통을 확인. 작은 크기 자체를 사람 미관찰로 처리하지 않음.'),
    41: (['equipment', 'path'], '커튼 뒤 사람은 식별되지만 운반 프레임 여부와 후속 공간은 불명확. 왼쪽 고정 기계는 운반장비에서 제외.'),
    42: (['path'], '카트 왼쪽/오른쪽 좁은 바닥이 뒤로 이어지는지 확인. 식별 가능한 차단 대상과 실제 보이는 연속 공간을 모두 비교.'),
    45: (['path'], '카트와 작업자 옆 바닥이 뒤까지 이어지는지 확인. 42번 및 열린 옆 공간을 인정한 1·2번과 같은 기준을 적용.'),
    46: (['path'], '가까운 사람이 화면을 크게 가림. 사람 옆 공간이 뒤로 이어지는지 확인해 막힘 의심과 미판정을 구분.'),
    50: (['path'], '중앙 사람·적재물 왼쪽의 역광 바닥이 출입구까지 이어지는지 확인. 종류 식별과 경로 판독은 별도로 선택.'),
}
SUGGESTIONS = {14: {'people': 'present'}}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create(directory):
    destination = directory / 'annotations.json'
    if destination.exists():
        raise FileExistsError('이미 존재하는 재검토 초안은 덮어쓰지 않습니다. --phase render를 사용하세요.')
    source = PROJECT / 'data/evaluation50/annotations_draft.json'
    previous = json.loads(source.read_text(encoding='utf-8'))
    entries = []
    for original in previous['images']:
        n = original['number']; image = source.parent / original['file']
        assert digest(image) == original['image_sha256']
        fields, note = RECHECK.get(n, ([], '전체 원본 재검토에서 기존 사람·장비·경로 값과 다른 명확한 근거는 찾지 못함. 사용자 확인 필요.'))
        entries.append({
            'number': n, 'file': Path(os.path.relpath(image, directory)).as_posix(),
            'image_sha256': original['image_sha256'],
            'expected_states': deepcopy(original['expected_states']),
            'previous_states': deepcopy(original['expected_states']),
            'previous_evidence': deepcopy(original['state_evidence']),
            'previous_review_questions': original.get('review_questions', []),
            'attention_fields': fields, 'rereview_note': note,
            'suggested_states': SUGGESTIONS.get(n, {}),
            'review_status': 'pending_user_rereview', 'approved': False,
        })
    document = {
        'schema_version': 'evaluation50-state-rereview-0.1', 'created_date': '2026-10-14',
        'review_status': 'pending_user_rereview', 'approved_for_evaluation': False,
        'editable_fields': list(FIELDS), 'source_annotations': Path(os.path.relpath(source, directory)).as_posix(),
        'source_annotations_sha256': digest(source),
        'path_definition': deepcopy(previous['path_definition']),
        'field_definitions': deepcopy(previous['field_definitions']),
        'review_policy': '기존 승인값의 별도 재검토. 초기 선택은 기존 값이며 재검토 제안은 자동 반영하지 않는다. 원본 승인 파일·기존 점수는 바꾸지 않는다. 객체 종류 수정과 이번 상태 수정의 사용자 확인 후 새 버전을 확정한다.',
        'annotation_method': '50장 원본 전체 화면을 다시 시각 검토하고 별도 확인 지점을 기록. 6·14·17·25·33번은 개별 원본도 추가 확인. VLM 출력·검색 결과·파일명 라벨을 정답 근거로 사용하지 않음.',
        'images': entries,
    }
    directory.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(document, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def render(directory):
    source = directory / 'annotations.json'
    document = json.loads(source.read_text(encoding='utf-8'))
    cards = []
    for e in document['images']:
        assert digest(directory / e['file']) == e['image_sha256']
        n = e['number']; groups = []
        for field in FIELDS:
            options = ''.join(f'<label><input type="radio" name="{n}-{field}" data-field="{field}" value="{value}" {"checked" if value == e["expected_states"][field] else ""}>{label}</label>' for value, label in OPTIONS[field].items())
            old = OPTIONS[field][e['previous_states'][field]]
            evidence = html.escape(e['previous_evidence'][field])
            groups.append(f'<fieldset><legend>{NAMES[field]} <small>기존 값: {old}</small></legend>{options}<p class="evidence">기존 근거: {evidence}</p></fieldset>')
        suggestions = ' · '.join(f'{NAMES[k]} → {OPTIONS[k][v]}' for k, v in e['suggested_states'].items())
        tag = ' · '.join(NAMES[k] for k in e['attention_fields']) if e['attention_fields'] else '일반 확인'
        suggestions_html = f'<p><b>수정 제안: {suggestions}</b> — 아래 선택에는 자동 반영하지 않았습니다.</p>' if suggestions else ''
        confirmed_kinds_html = ''
        if 'confirmed_object_types' in e:
            kinds_text = ' · '.join(e['confirmed_object_types']) or '등록 5종 미관찰 (빈 목록)'
            confirmed_kinds_html = f'<p><b>사용자 확정 객체 종류:</b> {html.escape(kinds_text)}. 종류 목록과 아래 상태는 별도로 확인합니다.</p>'
        link = html.escape(e['file'], quote=True)
        cards.append(f'<article id="n{n}" data-number="{n}" data-attention="{str(bool(e["attention_fields"])).lower()}"><h2>{n:02d} <span class="tag">{tag}</span></h2><a href="{link}" target="_blank" rel="noopener"><img src="{link}" loading="lazy" alt="{n}번 원본 전체 사진"></a><div class="audit">{confirmed_kinds_html}<p>{html.escape(e["rereview_note"])}</p>{suggestions_html}</div>{"".join(groups)}<p class="visibility">기존 시야 값: {html.escape(e["previous_states"]["visibility"])} · 이번 화면에서는 사람·장비·경로만 수정합니다.</p><label class="note_label">수정 이유 / 경로를 판단한 위치<input class="note" placeholder="예: 왼쪽 바닥이 장비 뒤로 이어져 열림"></label><label class="done_label"><input class="done" type="checkbox"> 이 사진의 세 항목 확인함</label><p class="current"></p></article>')
    navigation = ''.join(f'<a href="#n{e["number"]}">{e["number"]:02d}</a>' for e in document['images'])
    data = json.dumps(document, ensure_ascii=False).replace('<', '\\u003c')
    page = r'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>50장 사람·장비·경로 정답 재검토</title>
<style>body{font-family:"Malgun Gothic",sans-serif;background:#edf2f6;color:#18243b;margin:0}main{max-width:1100px;margin:auto;padding:22px}.intro,article{background:white;border-radius:12px;padding:22px;margin:18px 0}p{line-height:1.65}article{scroll-margin-top:155px}article img{width:100%;max-height:700px;object-fit:contain;background:#f6f7f9}nav{position:sticky;top:0;background:#edf2f6f5;padding:12px;z-index:1}nav a{display:inline-block;padding:5px;color:#184e82}fieldset{border:1px solid #d4dce6;border-radius:8px;margin:12px 0;padding:12px}fieldset label{display:inline-block;margin:8px 18px 8px 0}small,.evidence,.visibility{color:#526579;font-size:14px}.tag{font-size:14px;background:#fff0c9;padding:5px 10px;border-radius:6px}.audit{background:#fff8e6;padding:4px 15px;border-radius:8px}.note_label,.done_label{display:block;margin:15px 0}.note{display:block;width:95%;padding:9px;margin-top:7px}input[type=checkbox],input[type=radio]{width:18px;height:18px;vertical-align:middle;margin-right:7px}.current{font-family:monospace;color:#154d83}button{padding:9px 13px;margin:5px;cursor:pointer}textarea{width:98%;height:200px}article[hidden]{display:none}.notice{font-weight:bold}@media(max-width:600px){main{padding:8px}.intro,article{padding:14px}}</style>
<main><h1>50장 사람·장비·경로 정답 재검토</h1><div class="intro"><p class="notice">초기 선택은 기존 승인 정답입니다. 이번 재검토는 아직 미확정이며, 기존 파일과 점수는 바꾸지 않았습니다.</p><p>원본 사진을 보고 세 항목을 확인하세요. 사진을 누르면 원본 크기로 열립니다. ‘재검토 제안’은 검토할 지점이며 선택값에 자동 반영하지 않았습니다.</p><p><b>사람:</b> 얼굴·전신이 모두 보이지 않아도 사람으로 식별되면 ‘있음’. 읽을 수 있는 영역에서 보이지 않으면 ‘미관찰’, 주요 영역을 읽을 수 없으면 ‘미판정’.</p><p><b>운반장비:</b> 카트·팔레트잭·지게차·AMR·기타 운반 차량이 식별되면 ‘있음’. 종류를 몰라도 운반 차량임이 보이면 ‘있음’. 상자·팔레트·고정 선반·고정 기계는 제외.</p><p><b>경로:</b> 사진에서 열린 이동 공간이 이어지면 ‘열림’. 식별 가능한 대상이 그 공간을 가려 이어지는 열린 경로를 확인하기 어려우면 ‘막힘 의심’. 어둠·흐림·가림 때문에 공간을 읽기 어렵고 차단 대상 근거도 부족하면 ‘확인 불가’. 이동 공간 또는 막힘을 선택할 근거가 부족하면 ‘미판정’.</p><p>문·벽 앞 열린 바닥도 충분한 경로로 인정할지 4·24·31·32·34번을 같은 기준으로 확인하세요. 옆에 열린 공간이 있는 1·2번과 42·45번도 비교하세요. 애매한 경로는 판단한 바닥 위치를 메모하면 기준을 맞추기 쉽습니다.</p><p>모델 예측은 이 화면에 표시하지 않습니다. 체크·선택 변경은 이 브라우저에 저장되며 파일에는 자동 반영되지 않습니다. 수정 사항을 복사해 채팅으로 보내 주세요.</p><button id="copy">수정 사항 표시·복사</button><button id="export">수정안 JSON 다운로드</button><div id="changebox" hidden><textarea id="change_text" readonly></textarea></div><p><a href="annotations.json">재검토 초안 JSON</a></p></div>
<nav><label><input id="attention" type="checkbox"> 재확인 표시 사진만</label> <label><input id="pending" type="checkbox"> 미확인 사진만</label> <b id="progress"></b><div>__NAV__</div></nav>__CARDS__
<script>
const draft=__DATA__, original=structuredClone(draft), fields=['people','equipment','path'];
const key='__STORAGEKEY__'; let saved={},storageAvailable=true;
try{saved=JSON.parse(localStorage.getItem(key)||'{}');}catch(e){storageAvailable=false;}
const articles=[...document.querySelectorAll('article')];
function filter(){for(const a of articles)a.hidden=(document.querySelector('#attention').checked&&a.dataset.attention!=='true')||(document.querySelector('#pending').checked&&a.querySelector('.done').checked);}
function update(a,save=true){const n=Number(a.dataset.number),states={};for(const f of fields)states[f]=a.querySelector('[data-field="'+f+'"]:checked').value;const note=a.querySelector('.note').value,done=a.querySelector('.done').checked;saved[n]={states,note,done};a.querySelector('.current').textContent=JSON.stringify(states);if(save){try{localStorage.setItem(key,JSON.stringify(saved));}catch(e){storageAvailable=false;}}document.querySelector('#progress').textContent='확인 '+articles.filter(x=>x.querySelector('.done').checked).length+'/50'+(storageAvailable?'':' · 브라우저 저장 불가: 수정 내용을 복사해 보관하세요');filter();}
for(const a of articles){const s=saved[a.dataset.number];if(s){for(const f of fields)for(const r of a.querySelectorAll('[data-field="'+f+'"]'))if(s.states&&s.states[f])r.checked=r.value===s.states[f];a.querySelector('.note').value=s.note||'';a.querySelector('.done').checked=!!s.done;}update(a,false);a.querySelectorAll('input').forEach(e=>e.addEventListener('change',()=>update(a)));a.querySelector('.note').addEventListener('input',()=>update(a));}
function changes(){const lines=[];for(const a of articles){const n=Number(a.dataset.number),s=saved[n],old=original.images.find(x=>x.number===n).previous_states,changed=fields.filter(f=>s.states[f]!==old[f]);if(changed.length||s.note)lines.push(n+'번: '+changed.map(f=>f+'='+s.states[f]).join(', ')+(s.note?' / 메모: '+s.note:''));}return (lines.length?lines.join('\n'):'상태 값 수정 없음.')+'\n확인 '+articles.filter(a=>a.querySelector('.done').checked).length+'/50장. 상태 정답 수정안이며 채팅에서 최종 확정 대기.';}
document.querySelector('#copy').onclick=async()=>{const text=changes();document.querySelector('#changebox').hidden=false;document.querySelector('#change_text').value=text;try{await navigator.clipboard.writeText(text);}catch(e){document.querySelector('#change_text').select();}};
document.querySelector('#export').onclick=()=>{const value=structuredClone(original);for(const e of value.images){const s=saved[e.number];for(const f of fields)e.expected_states[f]=s.states[f];e.user_review_note=s.note;e.reviewed_in_browser=s.done;}value.approved_for_evaluation=false;value.review_status='user_edit_proposal_pending_chat_confirmation';value.original_draft_sha256='__DIGEST__';const blob=new Blob([JSON.stringify(value,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='states50_user_edits.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
document.querySelector('#attention').onchange=filter;document.querySelector('#pending').onchange=filter;
</script></main></html>'''
    storage_key = document.get('browser_storage_key', 'state-rereview-' + digest(source))
    page = page.replace('__NAV__', navigation).replace('__CARDS__', ''.join(cards)).replace('__DATA__', data).replace('__DIGEST__', digest(source)).replace('__STORAGEKEY__', storage_key)
    (directory / 'index.html').write_text(page, encoding='utf-8')
    print(json.dumps({'images': len(document['images']), 'attention_numbers': [e['number'] for e in document['images'] if e['attention_fields']],
                      'suggestions': SUGGESTIONS, 'approved_for_evaluation': document['approved_for_evaluation']}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=PROJECT / 'data/evaluation50_state_review_20261014')
    parser.add_argument('--phase', choices=('create', 'render'), default='create')
    args = parser.parse_args()
    if args.phase == 'create':
        create(args.output_dir)
    render(args.output_dir)


if __name__ == '__main__':
    main()
