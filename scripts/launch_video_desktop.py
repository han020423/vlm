"""SSH에서도 실제 로그인한 Jetson 데스크톱 환경을 찾아 영상·터미널을 띄운다."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fast_queries import PATH_MODES


def desktop_environment():
    """고정 DISPLAY 번호 대신 현재 사용자의 GNOME 세션 환경만 읽는다."""
    keys = {"DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"}
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            if process.stat().st_uid != os.getuid() or (process/"comm").read_text().strip() != "gnome-shell":
                continue
            entries = (process/"environ").read_bytes().decode(errors="replace").split("\0")
            values = {entry.split("=", 1)[0]: entry.split("=", 1)[1]
                      for entry in entries if "=" in entry and entry.split("=", 1)[0] in keys}
            if values.get("DISPLAY"):
                return dict(os.environ, **values)
        except OSError:
            continue
    raise RuntimeError("로그인한 GNOME 데스크톱을 찾을 수 없습니다. Jetson 모니터에서 로그인하세요.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--fast-state", action="store_true", help="속도·상태 정확도 비교에서 선택한 별도 실행 설정")
    parser.add_argument("--sentence", action="store_true", help="같은 모델로 영어 문장 설명을 생성합니다.")
    parser.add_argument("--event-json", action="store_true", help="10월15일 영어 summary 포함 이벤트 JSON 실험을 재현합니다.")
    parser.add_argument("--state-summary", action="store_true", help="세 상태와 20단어 이내 영어 summary를 함께 생성합니다.")
    parser.add_argument("--append-summary", action="store_true", help="--fast-state 상태는 보존하고 설명만 추가합니다.")
    parser.add_argument("--start-seconds", type=float, default=0)
    parser.add_argument("--duration", type=float, default=0)
    parser.add_argument("--path-mode", choices=PATH_MODES, help="속도 실행의 경로 후보를 명시해 비교합니다.")
    parser.add_argument("--video", type=Path, help="다른 평가 영상을 동일 실시간 실행기로 재생합니다.")
    args = parser.parse_args()
    if args.append_summary and (not args.fast_state or args.path_mode not in (None, "path512_v2")):
        parser.error("--append-summary는 --fast-state의 기존 path512_v2 설정에만 추가합니다.")
    if args.state_summary and (args.event_json or args.sentence or args.fast_state or args.path_mode):
        parser.error("--state-summary는 다른 출력 모드와 함께 사용하지 않습니다.")
    if args.event_json and (args.sentence or args.fast_state or args.path_mode):
        parser.error("--event-json은 다른 출력 모드와 함께 사용하지 않습니다.")
    if args.sentence and (args.fast_state or args.path_mode):
        parser.error("--sentence와 상태 판정 옵션은 함께 사용하지 않습니다.")
    if min(args.start_seconds, args.duration) < 0:
        parser.error("시작 시각과 실행 시간은 음수일 수 없습니다.")
    if args.path_mode and not args.fast_state:
        parser.error("--path-mode에는 --fast-state가 필요합니다.")
    output = args.output_dir or ROOT/"results/video_live"/datetime.now().strftime("desktop_%Y%m%d_%H%M%S_%f")
    output = output.resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        parser.error("프로젝트 안의 새 결과 폴더를 지정하세요.")
    environment = desktop_environment()
    log = ROOT/".cache/video_desktop_runtime.log"
    launcher = "scripts/run_video_fast.sh" if args.fast_state else "scripts/run_video_vlm.sh"
    command = ("cd "+shlex.quote(str(ROOT))+"; set -o pipefail; bash "+launcher+" --output-dir "
        +shlex.quote(str(output))+" --start-seconds "+str(args.start_seconds)+" --duration "+str(args.duration)
        +(" --path-mode "+shlex.quote(args.path_mode) if args.path_mode else "")
        +(" --video "+shlex.quote(str(args.video.resolve())) if args.video else "")
        +(" --state-mode sentence --preprocess opencv_area --transport shared_memory" if args.sentence else "")
        +(" --state-mode event_json --preprocess pil_lanczos --transport shared_memory" if args.event_json else "")
        +(" --state-mode state_summary --preprocess pil_lanczos --transport shared_memory" if args.state_summary else "")
        +(" --append-summary" if args.append_summary else "")
        +" 2>&1 | tee "+shlex.quote(str(log))
        +'; echo; read -rp "종료했습니다. Enter로 터미널을 닫으세요."')
    subprocess.run(["gnome-terminal", "--geometry=125x18+0+760", "--title=Qwen3-VL-2B AWQ - Live Video",
                    "--", "bash", "-lc", command], env=environment, check=True)
    record = {"output_dir": str(output), "terminal_log": str(log), "display": environment["DISPLAY"]}
    (ROOT/".cache/video_desktop_launch.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
