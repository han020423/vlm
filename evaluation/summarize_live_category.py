"""live_replay_category.sh 결과 요약(Jetson python3). 실행: python3 evaluation/summarize_live_category.py results/vlm_live_category_20261105"""
from collections import Counter
import json
from pathlib import Path
import re
import statistics as st
import sys


def spread(values):
    v = sorted(values)
    return f'평균 {st.mean(v):.0f} P95 {v[int(.95 * (len(v) - 1))]:.0f} 최대 {v[-1]:.0f}ms' if v else '없음'


d = Path(sys.argv[1])
rows = [json.loads(line) for line in (d / 'vlm/responses.jsonl').open()]
ok = [r for r in rows if r.get('success')]
print('요청', len(rows), '성공', len(ok), '오류', Counter(str(r.get('error'))[:70] for r in rows if not r.get('success')).most_common(3))
print('서로 다른 사진', len({r['input_sha256'] for r in rows}))
print('추론', spread([r['inference_ms'] for r in ok]))
print('대기', spread([r['queue_ms'] for r in ok if r.get('queue_ms') is not None]))
print('Jetson 전체', spread([r['jetson_total_ms'] for r in ok if r.get('jetson_total_ms') is not None]))
count = Counter(len((r.get('amr_queries') or {}).get('named', [])) for r in ok)
print('프레임당 물체 수', sorted(count.items()))
print('카테고리', Counter(n['category'] for r in ok for n in (r.get('amr_queries') or {}).get('named', [])))
print('경로', Counter((r.get('amr_queries') or {}).get('path') for r in ok))
print('물체 상태', Counter((r.get('amr_queries') or {}).get('objects_status') for r in ok))
summary = json.loads((d / 'replay.json').read_text())
print('재생', {k: v for k, v in summary.items() if not isinstance(v, (list, dict))})
print('지연', {k: v for k, v in summary.get('latency', summary).items() if 'ms' in k and not isinstance(v, (list, dict))} if isinstance(summary.get('latency', summary), dict) else None)
s = (d / 'tegrastats.log').read_text()
tj = [float(x) for x in re.findall(r'tj@([\d.]+)C', s)]
ram = [int(x) for x in re.findall(r'RAM (\d+)/', s)]
gpu = [int(x) for x in re.findall(r'GR3D_FREQ (\d+)%', s)]
power = [int(x) for x in re.findall(r'VDD_IN (\d+)mW', s)]
print('Tj 최대', max(tj), 'RAM 최대 MB', max(ram), 'GPU 평균 %', round(st.mean(gpu)), '전력 평균/최대 mW', round(st.mean(power)), max(power))
