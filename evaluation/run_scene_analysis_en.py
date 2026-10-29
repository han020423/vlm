"""한국어 시험과 같은 영상·조건에서 응답 언어만 영어로 비교한다."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import evaluation.run_scene_analysis as runner

runner.OUT=ROOT/'results/scene_analysis_en_20261016'
runner.FREEZE=ROOT/'data/scene_analysis_en_20261016/freeze.json'

if __name__=='__main__':
    runner.main()
