"""同じ確定110장에 작은 경로 문구 변경만 비교한다."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import evaluation.explore_pathonly as runner
from evaluation.pathonly_candidates2 import candidates
runner.OUT=ROOT/'results/pathonly_20261016/explore2'
runner.FREEZE=ROOT/'data/pathonly_20261016/explore2_freeze.json'
runner.candidates=candidates
if __name__=='__main__':runner.main()
