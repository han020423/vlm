"""직접 본 50장 종류 초안을 저장하고 원본 사진과 사용자 수정 화면을 만든다."""
import argparse
from collections import Counter
import hashlib
import html
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.object_types import load_catalog

# 원본 전체 사진을 번호 순서로 직접 검토한 후보다. 탐지 라벨·모델 응답을 읽지 않는다.
DECISIONS = {
    1: (['cart', 'person', 'unknown'], '노란 롤카트와 작업자들. 주황색 좌석형 운반차는 견인차/팔레트 운반차 등 세부 종류 확인이 필요해 unknown.', True),
    2: (['cart', 'palletjack', 'person', 'unknown'], '전경 작업자, 왼쪽으로 뻗은 낮은 포크의 전동 운반차, 노란/붉은 롤카트. 오른쪽 좌석형 운반차의 등록 종류는 확인 필요.', True),
    3: (['person'], '상자를 들고 있는 작업자. 상자·팔레트·선반은 대상 종류에서 제외.', False),
    4: (['forklift'], '왼쪽과 중앙의 긴 승강 마스트, 오른쪽 붉은 리치형 운반장비.', False),
    5: (['cart', 'forklift', 'palletjack'], '왼쪽 마스트형 지게차, 전경 낮은 포크 운반차, 뒤쪽 바퀴 달린 롤카트. 전경의 높은 보호 프레임을 마스트로 볼지 확인.', True),
    6: (['forklift', 'person'], '붉은 차체/검은 마스트 장비들. 오른쪽 끝 먼 인물 후보는 작고 흐려 확인 필요.', True),
    7: (['forklift'], '어두운 배경의 붉은 차체와 수직 마스트 장비들.', False),
    8: ([], '드럼 적재물·팔레트·고정 선반만 보이며 등록 5종은 미관찰.', False),
    9: ([], '코일을 담은 금속 적재 케이지들. 하부가 바퀴인지 받침인지 불명확해 cart로 확정하지 않음.', True),
    10: ([], '팔레트·상자·선반만 보이며 등록 5종은 미관찰.', False),
    11: (['unknown'], '매우 어두운 내부와 오른쪽 가려진 구조. 주요 영역의 종류 판독을 유보.', True),
    12: (['cart', 'forklift'], '높은 승강 마스트와 붉은 차체 장비들. 왼쪽 뒤 롤카트 후보의 바퀴 확인 필요.', True),
    13: (['cart', 'forklift', 'person', 'unknown'], '왼쪽 마스트형 장비, 중앙 작업자, 바퀴 있는 낮은 운반 프레임. 작업자 옆 주황 장비는 상세 종류가 가려짐.', True),
    14: (['cart', 'person'], '왼쪽 작업자들과 중앙 오른쪽 붉은 롤카트. 문 앞 녹색 표시등 주변 장비는 형태가 가려져 추가 확인.', True),
    15: (['cart', 'unknown'], '문 왼쪽 롤카트 형태가 보이나 바퀴와 주변 대상이 어두워 부분 판독.', True),
    16: (['cart', 'forklift', 'palletjack'], '전경 낮은 두 포크 장비, 왼쪽 마스트형 장비, 뒤 롤카트. 전경 보호 프레임/승강 마스트 구분 확인.', True),
    17: (['forklift', 'unknown'], '전경 적재물 아래 바퀴/운반부는 보이나 차체가 가려져 종류 유보. 오른쪽 먼 마스트 장비도 확인 필요.', True),
    18: (['forklift', 'palletjack', 'person'], '왼쪽 가장자리 작업자, 전경 저상 포크 장비, 뒤 붉은 마스트형 장비. 전경 보호대/마스트 구분 확인.', True),
    19: (['palletjack'], '낮은 포크/롤러와 둥근 조작 핸들의 붉은 전동 팔레트 운반차.', False),
    20: (['person'], '중앙과 오른쪽 작업자들. 상자와 팔레트는 제외.', False),
    21: (['person'], '전경과 배경 작업자들. 적재물 뒤 운반장비는 확인되지 않아 추가하지 않음.', False),
    22: (['forklift', 'palletjack', 'person'], '왼쪽 작업자, 중앙 낮은 붉은 팔레트 운반차, 오른쪽 긴 마스트 장비.', False),
    23: (['palletjack', 'person'], '작업자들 뒤 적재물 아래 낮은 운반부와 붉은 조작 본체.', False),
    24: (['cart'], '중앙의 녹색 손잡이 프레임과 하부 바퀴가 있는 운반 카트.', False),
    25: (['cart'], '오른쪽의 바퀴 달린 적재 케이지. 바닥 금속 막대와 팔레트는 제외.', False),
    26: ([], '팔레트 사이 파란/회색 프레임은 바퀴가 확인되지 않아 cart로 확정하지 않음.', True),
    27: (['palletjack', 'unknown'], '왼쪽 문턱의 손잡이/낮은 포크 후보 확인 필요. 바깥 트럭은 등록 5종 밖의 운반 차량이므로 unknown.', True),
    28: (['forklift'], '오른쪽 붉은 리치형 차량에 긴 승강 마스트와 바퀴가 보임.', False),
    29: (['cart', 'forklift'], '왼쪽 먼 붉은 마스트 장비와 갈색 운반 프레임 후보. 프레임 아래 바퀴 여부 확인.', True),
    30: ([], '포대·팔레트·고정 선반만 보이며 등록 5종은 미관찰.', False),
    31: ([], '적재 상자·판재와 목재 팔레트. 등록 5종은 미관찰.', False),
    32: ([], '상자·팔레트·고정 선반과 벽. 등록 5종은 미관찰.', False),
    33: ([], '전경 회색 빈 적재 프레임과 왼쪽 뒤 케이지의 바닥이 바퀴인지 고정 받침인지 확인 필요.', True),
    34: (['cart'], '오른쪽 붉은 운반함 아래 캐스터 바퀴가 보임.', False),
    35: (['unknown'], '먼 역광 출입구 주변 인물/운반 대상의 종류가 명확하지 않아 유보.', True),
    36: ([], '포장 적재물과 목재 팔레트만 보이며 등록 5종은 미관찰.', False),
    37: (['palletjack'], '통로 양쪽 노란 저상 운반차와 조작부. 높은 승강 마스트의 유무와 세부 종류 확인 필요.', True),
    38: (['palletjack', 'person'], '중앙 오른쪽 붉은 손잡이 팔레트 운반차와 오른쪽 먼 작업자.', False),
    39: (['palletjack', 'person'], '오른쪽 안전조끼 작업자와 뒤 붉은 조작 본체의 저상 운반차들. 금속 케이지 자체는 별도 카트로 추가하지 않음.', False),
    40: (['cart', 'person'], '왼쪽 작업자 일부와 붉은 운반함의 캐스터. 중앙 적재함 자체만으로 AMR를 추정하지 않음.', False),
    41: (['person'], '오른쪽 투명 가림 뒤 작업자의 몸통과 다리. 고정 설비는 종류에서 제외.', False),
    42: (['cart', 'person'], '작업자들과 중앙 왼쪽 붉은 운반함 아래 캐스터 바퀴.', False),
    43: (['person'], '전경의 식별 가능한 사람 다리. 팔레트와 드럼은 제외.', False),
    44: (['person'], '중앙 왼쪽 안전조끼 작업자. 고정 선반·적재물은 제외.', False),
    45: (['cart', 'person'], '작업자들과 중앙 붉은 운반함의 캐스터 바퀴.', False),
    46: (['person'], '전경 안전조끼 작업자. 포장 상자·팔레트는 제외.', False),
    47: (['cart', 'forklift', 'palletjack', 'person'], '왼쪽 지게차와 작업자, 바퀴 달린 케이지. 오른쪽 뒤 손잡이/바퀴 장비가 팔레트잭인지 확인 필요.', True),
    48: (['forklift', 'person'], '출입구의 작업자들, 적재 상자 뒤 검은 승강 마스트. 오른쪽 가려진 고리 손잡이 장비의 종류 추가 여부 확인.', True),
    49: (['cart', 'person', 'unknown'], '작업자들과 붉은 캐스터 운반함. 주황 좌석형 차량은 포크/견인 구조가 가려져 등록 종류 유보.', True),
    50: (['palletjack', 'person'], '작업자 둘과 중앙 적재물 뒤 검은 조작 핸들/낮은 운반부.', False),
}


def create(directory):
    destination = directory / 'annotations.json'
    if destination.exists():
        raise FileExistsError('Existing draft; render it rather than replacing user edits')
    source = PROJECT / 'data/evaluation50/manifest.json'
    manifest = json.loads(source.read_text(encoding='utf-8'))
    catalog = load_catalog(PROJECT / 'data/rag_index_mobileclip2_s0_20261013')
    entries = []
    for image in manifest['images']:
        n = image['number']; kinds, note, attention = DECISIONS[n]
        path = source.parent / image['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == image['image_sha256']
        assert set(kinds) <= set(catalog) | {'unknown'}
        entries.append({'number': n, 'file': Path(os.path.relpath(path, directory)).as_posix(),
                        'image_sha256': image['image_sha256'], 'expected_object_types': kinds,
                        'expected_category_ids': [catalog[k] for k in kinds if k != 'unknown'],
                        'visual_evidence': note, 'needs_attention': attention,
                        'review_status': 'pending_user_review', 'approved': False,
                        'original_whole_image_visually_inspected': True})
    counts = Counter(k for e in entries for k in e['expected_object_types'])
    document = {'schema_version': 'object-types-evaluation50-draft-0.1', 'created_date': '2026-10-14',
                'review_status': 'pending_user_review', 'approved_for_evaluation': False,
                'annotation_method': '50장 원본 전체 사진을 번호별로 직접 검토. YOLO·검색 순위·신규 VLM 응답·파일명/선정 메모를 정답으로 사용하지 않음.',
                'source_manifest': Path(os.path.relpath(source, directory)).as_posix(),
                'source_manifest_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'catalog': catalog,
                'scope': '등록 종류의 이미지 단위 존재 집합. 개체 수·박스·고유 장비 일련번호 정답이 아님.',
                'unknown_policy': 'unknown은 종류 미판정 표시이며 새 객체 종류/개체 존재 증명이 아님. 일부 목표가 가려지거나 미등록 운반 차량이 보이거나 주요 영역 판독이 불충분하면 사용. 알려진 종류와 함께 가능.',
                'empty_policy': '판독 가능한 영역에서 등록 대상 종류 미관찰. 상자·팔레트·고정 선반/설비는 별도 등록하지 않음.',
                'coverage': {k: counts[k] for k in list(catalog) + ['unknown']},
                'coverage_note': 'AMR 확정 양성은 초안에서 0장. 사용자 수정 전에는 이 세트로 AMR 재현율을 평가할 수 없음.',
                'scoring_policy': '사용자 확인 전 초안을 승인 정답으로 채점하지 않음. 승인 후 종류별 누락/오분류/오탐·종류 집합 전체 일치·unknown을 구분하고 기존 4상태는 기존 승인 파일로 따로 평가.',
                'images': entries}
    directory.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(document, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def render(directory):
    annotation = directory / 'annotations.json'
    document = json.loads(annotation.read_text(encoding='utf-8'))
    digest = hashlib.sha256(annotation.read_bytes()).hexdigest()
    cards = []
    names = {'AMR': 'AMR', 'cart': '카트', 'forklift': '지게차', 'palletjack': '팔레트잭', 'person': '사람', 'unknown': '미판정'}
    for e in document['images']:
        path = directory / e['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == e['image_sha256']
        n = e['number']; choices = []
        for k in list(document['catalog']) + ['unknown']:
            checked = 'checked' if k in e['expected_object_types'] else ''
            choices.append(f'<label class="choice"><input type="checkbox" data-kind="{k}" {checked}>{names[k]} <small>{k}</small></label>')
        cards.append(f'<article id="n{n}" data-number="{n}" data-attention="{str(e["needs_attention"]).lower()}"><h2>{n:02d} <span class="badge">{"추가 확인" if e["needs_attention"] else "일반 검토"}</span></h2><a href="{html.escape(e["file"], quote=True)}" target="_blank" title="원본 크기로 열기"><img loading="lazy" src="{html.escape(e["file"], quote=True)}"></a><div class="choices">{"".join(choices)}</div><p class="evidence">{html.escape(e["visual_evidence"])}</p><label>수정 메모 <input class="note" type="text" placeholder="종류 추가·제외 이유가 있으면 기록"></label><label class="reviewed"><input type="checkbox" class="done"> 이 사진 확인함</label><p class="current"></p></article>')
    data = json.dumps(document, ensure_ascii=False).replace('<', '\\u003c')
    navigation = ''.join(f'<a href="#n{e["number"]}">{e["number"]:02d}</a>' for e in document['images'])
    coverage = ' · '.join(f'{names[k]} {v}장' for k, v in document['coverage'].items())
    output = r'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>50장 객체 종류 정답 확인</title><style>body{font-family:"Malgun Gothic",sans-serif;background:#edf2f6;color:#18243b;margin:0}main{max-width:1180px;margin:auto;padding:24px}article,.intro{background:white;border-radius:12px;padding:22px;margin:20px 0}article{scroll-margin-top:150px}article img{width:100%;max-height:680px;object-fit:contain;background:#f5f7fa}.badge{font-size:14px;background:#fff0c9;padding:5px 12px;border-radius:8px}.choices{display:flex;flex-wrap:wrap;gap:12px;margin-top:15px}.choice{padding:9px;background:#eef2f8;border-radius:7px}small{color:#54687a}p{line-height:1.65}.note{width:75%;padding:8px;border:1px solid #c2cad4}.reviewed{display:block;margin-top:15px}.current{font-family:monospace;color:#154d83}nav{position:sticky;top:0;background:#edf2f6f5;padding:12px;z-index:1}nav a{display:inline-block;padding:5px;color:#184e82}button{padding:9px 13px;margin:4px;cursor:pointer}article[hidden]{display:none}textarea{width:100%;height:150px}input[type=checkbox]{width:18px;height:18px;vertical-align:middle}h2{margin-top:0}@media(max-width:600px){main{padding:10px}.note{width:90%}}</style><main><h1>50장 객체 종류 정답 초안 확인</h1><div class="intro"><p><b>사용자 확인 대기 중이며 채점용 승인 정답이 아닙니다.</b> 아래 원본 전체 사진에서 보이는 종류를 모두 선택합니다. 여러 개체가 있어도 같은 종류는 한 번만 표시합니다. 사진을 누르면 원본 크기로 열립니다.</p><p>팔레트·상자·고정 선반은 등록 5종에서 제외합니다. 미판정(unknown)은 종류/판독 불확실성 표시이며 객체 하나를 추가했다는 뜻이 아닙니다. 체크가 전혀 없으면 등록 종류 미관찰입니다.</p><p>AMR는 초안에서 확정 양성 0장입니다. 좌석형 차량·가려진 장비·바퀴가 불명확한 프레임은 노란 확인 표시를 붙였습니다. 모델 예측이나 검색 결과는 이 정답 화면에 표시하지 않았습니다.</p><p>COVERAGE</p><a href="annotations.json">초안 JSON</a><p>체크 변경과 확인 표시는 이 브라우저에 저장됩니다. 파일을 직접 바꾸지는 않습니다. 수정 사항을 복사해 채팅으로 알려주거나 수정안 JSON을 다운로드해 전달할 수 있습니다. 수정안 다운로드만으로 승인되지는 않습니다.</p><button id="export">수정안 JSON 다운로드</button><button id="copy">수정 사항 표시·복사</button><div id="changebox" hidden><textarea id="change_text" readonly></textarea></div></div><nav><label><input id="attention" type="checkbox"> 추가 확인 사진만 보기</label> <span id="progress"></span><div>NAVIGATION</div></nav>CARDS<script>const draft=DATA;const key='object-types-review-DIGEST';const original=structuredClone(draft);let saved={};try{saved=JSON.parse(localStorage.getItem(key)||'{}');}catch(e){}const articles=[...document.querySelectorAll('article')];function update(a,save=true){const n=Number(a.dataset.number),kinds=[...a.querySelectorAll('[data-kind]:checked')].map(e=>e.dataset.kind),note=a.querySelector('.note').value,done=a.querySelector('.done').checked;document.querySelector('#progress').textContent='확인 '+articles.filter(x=>x.querySelector('.done').checked).length+'/50';a.querySelector('.current').textContent='후보: '+JSON.stringify(kinds);saved[n]={kinds,note,done};if(save){try{localStorage.setItem(key,JSON.stringify(saved));}catch(e){}}}for(const a of articles){const s=saved[a.dataset.number];if(s){a.querySelectorAll('[data-kind]').forEach(e=>e.checked=s.kinds.includes(e.dataset.kind));a.querySelector('.note').value=s.note||'';a.querySelector('.done').checked=!!s.done;}update(a,false);a.querySelectorAll('input').forEach(e=>e.addEventListener('change',()=>update(a)));a.querySelector('.note').addEventListener('input',()=>update(a));}function changes(){const lines=[];for(const a of articles){const n=Number(a.dataset.number),s=saved[n],o=original.images.find(x=>x.number===n);if(JSON.stringify(s.kinds)!==JSON.stringify(o.expected_object_types)||s.note)lines.push(n+'번: '+JSON.stringify(s.kinds)+(s.note?' / '+s.note:''));}return lines.length?lines.join('\n'):'종류 수정 없음. '+articles.filter(a=>a.querySelector('.done').checked).length+'/50장 브라우저 확인 표시.';}document.querySelector('#copy').onclick=async()=>{const text=changes();document.querySelector('#changebox').hidden=false;document.querySelector('#change_text').value=text;try{await navigator.clipboard.writeText(text);}catch(e){document.querySelector('#change_text').select();}};document.querySelector('#export').onclick=()=>{const value=structuredClone(original);for(const e of value.images){const s=saved[e.number];e.expected_object_types=s.kinds;e.expected_category_ids=s.kinds.filter(k=>k!=='unknown').map(k=>value.catalog[k]);e.user_review_note=s.note;e.reviewed_in_browser=s.done;}value.approved_for_evaluation=false;value.review_status='user_edit_proposal_pending_chat_confirmation';value.original_draft_sha256='DIGEST';const blob=new Blob([JSON.stringify(value,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='object_types50_user_edits.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};document.querySelector('#attention').onchange=()=>{articles.forEach(a=>a.hidden=document.querySelector('#attention').checked&&a.dataset.attention!=='true');};</script></main></html>'''
    output = output.replace('COVERAGE', coverage).replace('NAVIGATION', navigation).replace('CARDS', ''.join(cards)).replace('DATA', data).replace('DIGEST', digest)
    (directory / 'index.html').write_text(output, encoding='utf-8')
    print(json.dumps({'images': len(document['images']), 'coverage': document['coverage'],
                      'attention_numbers': [e['number'] for e in document['images'] if e['needs_attention']],
                      'approved_for_evaluation': document['approved_for_evaluation']}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=PROJECT / 'data/evaluation50_object_types_draft_20261014')
    parser.add_argument('--phase', choices=['create', 'render'], default='create')
    args = parser.parse_args()
    if args.phase == 'create':
        create(args.output_dir)
    render(args.output_dir)


if __name__ == '__main__':
    main()
