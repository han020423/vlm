"""원문을 문장 단위로 보존하여 Codex 번역을 결합한다. 모델 호출은 하지 않는다."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/scene_amr_20261016'
CACHE = ROOT / '.cache/scene_amr_translation'
CACHE.mkdir(exist_ok=True)

def rows():
    if (OUT / 'results.json').exists():
        return json.loads((OUT / 'results.json').read_text(encoding='utf-8'))['predictions']
    result = []
    log = ROOT / '.cache/scene_amr_run.log'
    if log.exists():
        for line in log.read_text(encoding='utf-8').splitlines():
            if line.startswith('SCENE '):
                try:
                    result.append(json.loads(line[line.index('{'):]))
                except json.JSONDecodeError:
                    pass
    return result

def segments(text):
    result = []
    for line in text.splitlines(keepends=True):
        match = re.match(r'^(Objects:|Passage:)(\s*)', line)
        if match:
            result.append(('literal', {'Objects:':'객체:', 'Passage:':'통로:'}[match[1]] + match[2]))
            line = line[match.end():]
        for chunk in re.split(r'((?<=[.!?])\s+|\r?\n)', line):
            if chunk:
                result.append(('literal' if chunk.isspace() else 'sentence', chunk))
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, default=1)
    parser.add_argument('--end', type=int, default=80)
    parser.add_argument('--build', action='store_true')
    args = parser.parse_args()
    predictions = rows()
    units = []; seen = {}
    for row in predictions:
        for kind, chunk in segments(row.get('response', '')):
            if kind == 'sentence' and chunk not in seen:
                seen[chunk] = str(len(units) + 1)
                units.append(chunk)
    (CACHE / 'units.json').write_text(json.dumps(units, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'{len(predictions)} responses, {len(units)} unique units')
    if not args.build:
        for i, unit in enumerate(units, 1):
            if args.start <= i <= args.end:
                print(f'{i}: {unit}')
        return
    translated = {}
    for path in sorted(CACHE.glob('ko_*.json')):
        batch = json.loads(path.read_text(encoding='utf-8'))
        assert not set(batch) & set(translated), path
        translated.update(batch)
    assert len(predictions) == 110
    assert set(translated) == set(map(str, range(1, len(units) + 1)))
    items = {}
    for row in predictions:
        raw = row['response']
        items[f'{row["dataset"]}:{row["image_number"]}'] = dict(
            source_sha256=hashlib.sha256(raw.encode()).hexdigest(),
            text=''.join(chunk if kind == 'literal' else translated[seen[chunk]] for kind, chunk in segments(raw)))
    doc = dict(translator='assistant', is_model_output=False, source_language='English', target_language='Korean',
        note='Codex가 영어 원문을 번역. 반복·추측·객체 오인도 수정하지 않고 보존. 한국어는 Jetson VLM 출력 아님.', items=items)
    (OUT / 'translations_ko.json').write_text(json.dumps(doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (OUT / 'translation_units_ko.json').write_text(json.dumps([
        dict(id=i, source=unit, translation=translated[str(i)]) for i, unit in enumerate(units, 1)
    ], ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('110 translations built')

if __name__ == '__main__':
    main()
