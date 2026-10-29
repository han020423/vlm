"""원문의 문장 경계를 보존해 Codex 수동 번역을 결합한다. VLM을 호출하지 않는다."""
import argparse
import hashlib
import json
from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/scene_analysis_en_20261016'
CACHE=ROOT/'.cache/scene_translation'
CACHE.mkdir(exist_ok=True)

def load_rows():
    final=OUT/'results.json'
    if final.exists():
        return json.loads(final.read_text(encoding='utf-8'))['predictions']
    rows=[]
    for line in (ROOT/'.cache/scene_en_run_20261016.log').read_text(encoding='utf-8').splitlines():
        if line.startswith('SCENE '):
            try:
                rows.append(json.loads(line[line.index('{'):]))
            except json.JSONDecodeError:
                pass
    return rows

def segments(text):
    # 구분 공백과 제목을 남겨 내용을 생략하거나 요약하지 않는다.
    result=[]
    for line in text.splitlines(keepends=True):
        match=re.match(r'^(Scene:|Passage:)(\s*)',line)
        if match:
            result.append(('literal',{'Scene:':'장면:','Passage:':'통로:'}[match[1]]+match[2]))
            line=line[match.end():]
        for chunk in re.split(r'((?<=[.!?])\s+|\r?\n)',line):
            if not chunk:
                continue
            result.append(('literal' if chunk.isspace() else 'sentence',chunk))
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--start',type=int,default=1)
    parser.add_argument('--end',type=int,default=80)
    parser.add_argument('--build',action='store_true')
    args=parser.parse_args()
    rows=load_rows()
    sentences=[];seen={}
    for row in rows:
        for kind,chunk in segments(row.get('response','')):
            if kind=='sentence' and chunk not in seen:
                seen[chunk]=str(len(sentences)+1);sentences.append(chunk)
    (CACHE/'units.json').write_text(json.dumps(sentences,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'{len(rows)} responses, {len(sentences)} unique translation units')
    if not args.build:
        for i,text in enumerate(sentences,1):
            if args.start<=i<=args.end:
                print(f'{i}: {text}')
        return
    translated={}
    for path in sorted(CACHE.glob('ko_*.json')):
        batch=json.loads(path.read_text(encoding='utf-8'))
        assert not set(batch)&set(translated),path
        translated.update(batch)
    missing=[str(i) for i in range(1,len(sentences)+1) if str(i) not in translated]
    assert not missing,missing
    assert len(rows)==110
    items={}
    for row in rows:
        raw=row['response']
        text=''.join(chunk if kind=='literal' else translated[seen[chunk]] for kind,chunk in segments(raw))
        items[f'{row["dataset"]}:{row["image_number"]}']={
            'source_sha256':hashlib.sha256(raw.encode()).hexdigest(),'text':text}
    result=dict(translator='assistant',is_model_output=False,source_language='English',target_language='Korean',
        note='영어 원문을 문장별로 번역한 뒤 원래 순서로 결합. 반복·추측·오류를 정답에 맞춰 수정하지 않음. forklzeug 등 비표준 단어는 원문 표기 유지.',items=items)
    (OUT/'translations_ko.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    units=[{'id':i,'source':s,'translation':translated[str(i)]} for i,s in enumerate(sentences,1)]
    (OUT/'translation_units_ko.json').write_text(json.dumps(units,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Built 110 translations')

if __name__=='__main__':
    main()
