"""확정110장에 AMR 통로 중심 두 줄 영문 설명을 시험한다."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluation.run_scene_analysis as runner

runner.OUT = ROOT / 'results/scene_amr_20261016'
runner.FREEZE = ROOT / 'data/scene_amr_20261016/freeze.json'

if __name__ == '__main__':
    runner.main()
