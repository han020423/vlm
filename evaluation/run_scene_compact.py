"""최상 속도형을 바꾸지 않고 핵심 두 줄 설명만 별도 측정한다."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import evaluation.run_scene_analysis as runner
runner.OUT=ROOT/'results/scene_compact_20261016'
runner.FREEZE=ROOT/'data/scene_compact_20261016/freeze.json'
if __name__=='__main__':
    runner.main()
