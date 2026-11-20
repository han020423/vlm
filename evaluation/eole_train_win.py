"""Windows에서 eole train 실행(11/19). eole는 체크포인트마다 step_N 파일을 model 폴더로 심볼릭 링크하는데,
Windows 일반 권한에서는 WinError 1314로 학습이 멈춘다. 그 링크는 쓰지 않으므로 만들지 않게 하고 eole를 그대로 돌린다.
실행: python evaluation/eole_train_win.py train -config <config.yaml>
"""
from eole.bin.main import main
from eole.models.model_saver import TrainingModelSaver

TrainingModelSaver._make_symlink = lambda self, item: None

if __name__ == '__main__':
    main()
