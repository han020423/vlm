"""저장된 2B/4B 응답을 재추론 없이 검토하고 사진 포함 비교 자료를 만든다."""
import base64
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1] / 'results/stop_event_20261105'
KEYS = {'see', 'situation', 'state', 'expected', 'side_path', 'hazard', 'anomaly'}
CHOICES = {
    'state': {'moving', 'stopped', 'being_worked_on', 'unknown'},
    'expected': {'clears_soon', 'stays', 'unknown'},
    'side_path': {'left', 'right', 'none', 'unknown'},
    'hazard': {'none', 'caution', 'stop'},
}
NOTES = {
    'v10': '원본에는 파란 작업대와 청소 장비가 보인다. 2B의 cart(카트)는 근거가 약하고, 4B의 equipment(장비)가 더 신중하다. 4B의 오른쪽 우회 가능 여부까지 이 이미지로 확정할 수는 없다.',
    'v19': '두 모델 모두 지게차를 알아봤다. 2B는 곧 해소(clears_soon), 4B는 유지(stays)로 답했지만 사진 한 장에는 미래 움직임의 근거가 없다.',
    'v33': '정정: 3840px 원본과 사용자 확정 정답을 재확인하니 오른쪽에서 통로를 가로지르는 긴 적재물이 보인다. 앞선 검토의 막힘 근거가 없다는 설명은 잘못됐다. 2B는 왼쪽 테이블에 주목해 원인 물체를 놓치고, 4B는 차단을 말하지만 원인을 파란 팔레트 잭으로 잘못 특정한다. 모델 입력은 512px로 고정돼 있다.',
    'v34': '원본과 기존 정답에는 통로를 가로지르는 긴 적재물이 있다. 2B는 사람을, 4B는 오른쪽 랙을 언급해 핵심 원인 물체를 설명하지 못한다. 4B의 no immediate threat는 hazard 판정이지 별도의 통로 열림 정답은 아니므로 막힘 오답 수에 자동 합산하지 않는다. 단일 사진만으로 사람 움직임을 확정할 수 없다.',
    'v38': '전경의 포장된 물체는 양쪽 모두 언급한다. 2B가 덧붙인 근처 지게차는 사진에서 확인되지 않는다. 4B의 곧 해소(clears_soon)에도 시간적 근거가 없다.',
    'v48': '전방에 벽과 전기함이 있고 양옆에 랙이 보인다. 4B의 빈 통로·즉각적인 장애물 없음·곧 해소 설명은 전방 공간이 끝난다는 단서를 충분히 반영하지 못한다. 2B도 왼쪽 우회 가능성을 확정할 근거는 부족하다.',
    'v60': '전경이 강하게 흐려져 있다. 2B는 플랫폼 위 로봇까지 특정하지만 확인 근거가 약하다. 4B는 붉은 구조물로 더 넓게 표현한다. 두 모델 모두 막힘 원인과 주행 가능성을 확정하기에는 정보가 부족하다.',
}


def inspect(row):
    obj = row.get('parsed') or {}
    errors = []
    missing = sorted(KEYS - obj.keys())
    if missing:
        errors.append('missing:' + ','.join(missing))
    for key in ('see', 'situation'):
        if key in obj and not isinstance(obj[key], str):
            errors.append('type:' + key)
    for key, choices in CHOICES.items():
        if key in obj and obj[key] not in choices:
            errors.append('enum:' + key)
    if 'anomaly' in obj and type(obj['anomaly']) is not bool:
        errors.append('type:anomaly')
    words = len(re.findall(r'\S+', obj.get('situation', '')))
    try:
        json.loads(row['raw'])
        raw_json_only = True
    except ValueError:
        raw_json_only = False
    return dict(id=row['id'], variant=row['variant'], missing=missing,
                raw_json_only=raw_json_only,
                errors=errors, situation_words=words, over_15_words=words > 15,
                typed_schema_ok=not errors)


def summarize(rows):
    checks = [inspect(r) for r in rows]
    return dict(n=len(rows), old_status=dict(Counter(r['status'] for r in rows)),
                raw_json_only=sum(c['raw_json_only'] for c in checks),
                typed_schema_ok=sum(c['typed_schema_ok'] for c in checks),
                all_format_rules_ok=sum(c['raw_json_only'] and c['typed_schema_ok'] and not c['over_15_words'] for c in checks),
                anomaly_types=dict(Counter(type((r.get('parsed') or {}).get('anomaly')).__name__ for r in rows)),
                missing_keys=dict(Counter(k for c in checks for k in c['missing'])),
                situation_over_15=sum(c['over_15_words'] for c in checks),
                median_ms=round(statistics.median(r['ms'] for r in rows), 1),
                distributions={k:dict(Counter(json.dumps((r.get('parsed') or {}).get(k), ensure_ascii=False) for r in rows)) for k in CHOICES.keys() | {'anomaly'}},
                checks=checks)


def main():
    source_hashes, groups, summaries = {}, {}, {}
    for dataset, folder in [('video', ROOT/'video'), ('desk', ROOT)]:
        for model in ['2b', '4b']:
            path = folder/f'rows_{model}.json'
            source_hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
            rows = json.loads(path.read_text(encoding='utf-8'))
            for variant in sorted({r['variant'] for r in rows}):
                key = f'{dataset}/{model}/{variant}'
                groups[key] = [r for r in rows if r['variant'] == variant]
                summaries[key] = summarize(groups[key])
    summary = dict(source_hashes=source_hashes, summaries=summaries,
                   manual_notes=NOTES,
                   limitation='사진에 대한 수동 검토 의견이며 사용자 확정 정답률이 아니다. 실제 정지 장면 검증과 Jetson 시간 측정은 포함하지 않는다. 기존 rows_2b_shared_gpu.json은 시간 비교에서 제외했다.')
    (ROOT/'output_audit_20261105.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    parts = ['''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>2B·4B 출력 분석</title>
<style>body{font:16px/1.65 system-ui,sans-serif;max-width:1180px;margin:32px auto;padding:0 20px;color:#202020}table{border-collapse:collapse;width:100%;margin:16px 0}td,th{border:1px solid #ccc;padding:9px;text-align:left;vertical-align:top}img{max-width:512px;width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.5 monospace}section{border-top:1px solid #bbb;margin-top:30px;padding-top:18px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:22px}.note{background:#f3f3f3;padding:12px}summary{cursor:pointer}@media(max-width:700px){.pair{grid-template-columns:1fr}}</style>
<h1>2B·4B 출력 분석</h1><p>2026-11-05 저장 응답 재검토. 모델을 다시 실행하거나 프롬프트·운영 코드를 바꾸지 않았다.</p>
<p><b>4B는 문장이 더 짧지만 형식 일관성과 판단 정확성의 우위는 확인되지 않았다.</b> 2B 역시 반복적인 정지 설명과 이상 상황 편향이 커서 그대로 상황 판단기로 쓰기 어렵다.</p>
<p>창고 단일 사진 20건을 주 비교 대상으로 삼았다. 3장 입력은 6건이고, 별도 책상 자료는 17장면×2조건=34건이다. 입력 수와 자료가 다른 결과를 합산해 정확도로 표시하지 않는다.</p>
<p>state/expected/side_path/hazard/anomaly의 확정 정답이 없어 아래 숫자는 출력 분포·형식 준수율이다. 개발 PC 시간은 Jetson 시간과 다르다.</p>
<h2>형식 재검증</h2><p>기존 검사기는 응답에서 중괄호 부분을 추출해 JSON 파싱과 필수 키 존재만 확인했다. 새 검토는 원문 자체가 JSON인지, 문자열·선택지·anomaly의 실제 boolean 자료형과 situation 15단어 제한도 확인했다. 단어 수는 공백 기준이다. 2B 단일 사진 20건 중 4건은 코드펜스를 포함했고 3장 사진 6건은 모두 코드펜스를 포함했다. 4B는 두 조건 모두 원문이 JSON이었다.</p>
<table><tr><th>자료/모델/조건</th><th>건수</th><th>기존 ok</th><th>키·자료형·선택지 준수</th><th>15단어 초과</th><th>개발 PC 중앙값</th></tr>''']
    for key, s in summaries.items():
        parts.append(f"<tr><td>{key}</td><td>{s['n']}</td><td>{s['old_status'].get('ok',0)}</td><td>{s['typed_schema_ok']}</td><td>{s['situation_over_15']}</td><td>{s['median_ms']} ms</td></tr>")
    parts.append('''</table><p>책상 시간은 이전 실행의 동시 GPU 점유 이력이 있어 모델 속도 비교 근거로 삼지 않는다. 창고 단일 사진 시간은 GPU 분리 후 다시 잰 rows_2b.json과 rows_4b.json을 사용했다.</p>
<p>4B는 창고 20건 중 11건에서 anomaly를 boolean 대신 문자열로 반환했다. 책상에서는 28/34건이 최상위 필수 키를 빠뜨렸다. 그중 25건은 see 대신 object_번호를 사용하고, 3건은 물체별 중첩 구조로 바꿨다. 문자열 응답은 그 자체로 유효한 JSON이지만 기대한 자료형과 다르다.</p>
<h2>내용 판단</h2><p>2B의 expected=unknown 19/20은 단일 이미지로 미래 움직임을 판단할 수 없다는 점에서 합리적인 유보일 수 있다. 4B의 stays/clears_soon이 많다고 정확도가 높다고 해석할 수 없다. 두 모델 모두 state=stopped 20/20이며, 질문에 로봇이 멈췄다고 주어졌다. state가 로봇인지 원인 물체인지도 명시되지 않아 대상 해석이 섞일 수 있다.</p>
<p>2B는 anomaly=true 20/20, hazard=caution 19/20. 4B는 anomaly=false 19/20(문자열과 boolean을 의미상 합산), side_path=none 18/20. 이 분포는 대상 자료의 영향도 받으므로 모델 일반 성향으로 단정할 수 없다.</p>
<h2>같은 사진의 원문 응답</h2><p>see=보이는 물체, situation=상황 설명, state=움직임 상태, expected=곧 해소/유지/모름, side_path=옆 통로, hazard=위험 분류, anomaly=이상 여부. 아래 회색 문장은 사진을 직접 본 검토 의견이다.</p>''')
    one = {m:{r['id']:r for r in groups[f'video/{m}/one']} for m in ['2b','4b']}
    for id_, a in one['2b'].items():
        image_path = ROOT/'video/images'/f'{id_}_00.png'
        encoded = base64.b64encode(image_path.read_bytes()).decode()
        parts.append(f'<section><h3>{id_}</h3><img src="data:image/png;base64,{encoded}" alt="{id_} 원본 입력">')
        if id_ in NOTES:
            parts.append('<p class="note">'+html.escape(NOTES[id_])+'</p>')
        parts.append('<div class="pair">')
        for m in ['2b','4b']:
            parts.append(f'<div><b>{m.upper()}</b><pre>'+html.escape(one[m][id_]['raw'])+'</pre></div>')
        parts.append('</div></section>')
    parts.append('<h2>추가 조건의 원문</h2>')
    for key, rows in groups.items():
        if key.endswith('/one'):
            continue
        parts.append('<details><summary>'+key+'</summary>')
        for r in rows:
            parts.append('<h4>'+r['id']+'</h4><pre>'+html.escape(r['raw'])+'</pre>')
        parts.append('</details>')
    parts.append('<h2>다음 비교에서 바꿀 점</h2><p>실제 정지 기록을 사용하고, 관측 대상 물체를 명확히 지정한다. 로봇 상태를 이미 알고 있다면 VLM에 다시 묻지 않는다. 미래 해소 여부는 연속 영상에 근거가 있을 때만 판단하게 한다. 문장 설명 품질과 분류 필드 정확도, 출력 형식은 별도로 평가한다. 현재 자료만으로 4B의 Jetson 도입을 결정하지 않는다.</p></html>')
    (ROOT/'output_comparison_20261105.html').write_text(''.join(parts), encoding='utf-8')
    print(json.dumps({k:{f:v for f,v in s.items() if f not in ('checks','distributions')} for k,s in summaries.items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
