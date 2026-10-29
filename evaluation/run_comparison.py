"""6개 후보를 같은 CUDA 런타임·F16·입력·사용자 문법 조건으로 순차 비교한다."""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
from evaluation.run_gguf_benchmark import GGUF_MODELS, file_sha256
from evaluation.run_benchmark import find_images


def run_logged(command, path):
    """자식 CLI의 원본 로그와 종료 코드를 보존하며 실행 중 진행을 전달한다."""
    with path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   universal_newlines=True, cwd=str(PROJECT_DIR))
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return process.wait()


def verify_conditions(documents):
    """같은 표에 넣기 전에 실제 메타데이터·Prompt·입력 해시·서버 설정을 대조한다."""
    baseline = None
    for directory, document in documents:
        if document["dtype"] != "F16" or document["runtime"] != "llama.cpp CUDA":
            raise ValueError("런타임 또는 정밀도 통일 실패")
        if document["grammar_transport"] != "user_gbnf" or document["grammar_transport_requested"] != "user-gbnf":
            raise ValueError("문법 전달 방식 통일 실패")
        if not document["semantic_grammar"] or not document["warmup_enabled"]:
            raise ValueError("문법 강제 또는 준비 추론 조건 불일치")
        constants = {"image_max_edge": 512, "context_size": 4096, "threads": 4,
                     "image_min_tokens": 256, "image_max_tokens": 768, "temperature": 0, "seed": 1,
                     "cache_prompt": False, "semantic_profile": "minimal", "forward_view_assumed": True,
                     "cublas_compute_type": "f32"}
        if any(document.get(key) != value for key, value in constants.items()):
            raise ValueError("공통 실행 규약과 다른 설정입니다.")
        if document["generation"]["max_new_tokens"] != 128 or not document.get("server_binary_sha256"):
            raise ValueError("생성 상한 또는 서버 바이너리 확인 실패")
        if file_sha256(directory / "user_grammar.gbnf") != document["grammar_sha256"]:
            raise ValueError("사용 문법 해시 불일치")
        command = json.loads((directory / "server_command.json").read_text(encoding="utf-8"))
        server_environment = json.loads((directory / "server_environment.json").read_text(encoding="utf-8"))
        if server_environment != {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}:
            raise ValueError("실제 서버의 cuBLAS 연산 조건이 다릅니다.")
        def option(key):
            return command[command.index(key) + 1]
        if option("--gpu-layers") != "all" or option("--flash-attn") != "off":
            raise ValueError("GPU 실행 또는 연산 설정 불일치")
        current = {
            "metadata": {key: document[key] for key in ("runtime_commit", "server_binary_sha256", "prompt", "image_max_edge",
                         "context_size", "image_min_tokens", "image_max_tokens", "threads", "temperature", "seed",
                         "cache_prompt", "reasoning_format", "semantic_profile", "forward_view_assumed", "grammar_sha256",
                         "cublas_compute_type")},
            "generation": document["generation"],
            "server": {key: option(key) for key in ("--ctx-size", "--parallel", "--threads", "--flash-attn",
                                                    "--image-min-tokens", "--image-max-tokens")},
            "images": [(Path(row["image"]).name, row["image_sha256"], row["image_preprocessing"]["transmitted_sha256"],
                        row["image_preprocessing"]["effective_size"]) for row in document["predictions"]
                       if row["inference_success"]],
        }
        if len(current["images"]) != len(document["predictions"]):
            raise ValueError("추론 실패가 있어 완전한 동일 조건 결과로 처리할 수 없습니다.")
        if baseline is None:
            baseline = current
        elif current != baseline:
            raise ValueError("실제 실행 조건·이미지·Prompt·문법 불일치")
    return baseline


def main():
    """환경을 바꾸지 않고 공통 옵션을 명시하며 실패·미판정을 정상으로 치환하지 않는다."""
    parser = argparse.ArgumentParser(description="6개 후보 공통 GGUF 조건 비교")
    parser.add_argument("--dataset", type=Path, default=PROJECT_DIR / "data")
    parser.add_argument("--image-manifest", type=Path, default=PROJECT_DIR / "data/representative_images.json")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=sorted(GGUF_MODELS),
                        default=["lfm25_450m", "smolvlm500m", "qwen35_08b", "qwen", "qwen3vl2b", "cosmos2_2b"])
    args = parser.parse_args()
    if len(args.models) != len(set(args.models)):
        parser.error("모델 목록에 중복이 있습니다.")
    images = find_images(args.dataset, args.image_manifest)
    if not images:
        parser.error("비교 이미지가 없습니다.")
    if args.output_root.exists():
        parser.error("기존 결과 폴더는 덮어쓰지 않습니다. 새 --output-root를 지정하세요.")
    if subprocess.run(["pgrep", "-x", "llama-server"], stdout=subprocess.PIPE).returncode != 1:
        parser.error("다른 llama-server가 실행 중이거나 프로세스 조회에 실패했습니다.")
    power = subprocess.check_output(["/usr/sbin/nvpmodel", "-q"], text=True, stderr=subprocess.STDOUT)
    if "25W" not in power:
        parser.error("이 비교는 기존 25W 설정에서 실행해야 합니다. 전력 모드를 자동 변경하지 않습니다.")
    args.output_root.mkdir(parents=True)
    environment = {"started_at": datetime.now().astimezone().isoformat(), "power_mode": "25W (mode 3)",
                   "power_before": power, "models": args.models,
                   "image_sha256": {str(path): file_sha256(path) for path in images},
                   "runs": [], "conditions_verified": False,
                   "limitations": ["모델 고유 인코더·토크나이저·템플릿·내부 이미지 토큰 수는 서로 다릅니다.",
                                   "모델별 이미지당 1회 측정이며 장기·현장 성능이나 최종 정확도가 아닙니다.",
                                   "25W는 설정 모드이며 실제 소비전력을 측정한 값이 아닙니다."]}
    metadata_path = args.output_root / "environment.json"
    documents = []
    for model in args.models:
        power_now = subprocess.check_output(["/usr/sbin/nvpmodel", "-q"], text=True, stderr=subprocess.STDOUT)
        if "25W" not in power_now:
            raise RuntimeError("시험 중 전력 모드가 변경되었습니다.")
        command = [sys.executable, str(PROJECT_DIR / "evaluation/run_gguf_benchmark.py"), "--model", model,
                   "--dataset", str(args.dataset.resolve()), "--image-manifest", str(args.image_manifest.resolve()),
                   "--semantic", "--semantic-profile", "minimal", "--forward-view", "--semantic-grammar",
                   "--grammar-transport", "user-gbnf", "--weight-format", "f16", "--image-max-edge", "512",
                   "--cublas-compute-type", "f32",
                   "--max-new-tokens", "128", "--context-size", "4096", "--threads", "4",
                   "--image-min-tokens", "256", "--image-max-tokens", "768", "--warmup",
                   "--output-root", str(args.output_root.resolve() / "models")]
        started = time.perf_counter()
        code = run_logged(command, args.output_root / (model + ".log"))
        environment["runs"].append({"model": model, "command": command, "exit_code": code,
                                    "wall_seconds": time.perf_counter() - started, "power_before": power_now})
        metadata_path.write_text(json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8")
        directory = args.output_root / "models" / model
        document = json.loads((directory / "predictions.json").read_text(encoding="utf-8"))
        documents.append((directory, document))
        code = run_logged([sys.executable, str(PROJECT_DIR / "evaluation/evaluate_results.py"),
                           "--predictions", str(directory / "predictions.json"), "--output-dir", str(directory / "review")],
                          args.output_root / (model + "_review.log"))
        if code:
            raise RuntimeError("비교 주석 평가 기록 실패")
    try:
        environment["common_conditions"] = verify_conditions(documents)
        environment["conditions_verified"] = True
    finally:
        environment["completed_at"] = datetime.now().astimezone().isoformat()
        metadata_path.write_text(json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8")
    for path, digest in environment["image_sha256"].items():
        if file_sha256(path) != digest:
            raise RuntimeError("시험 중 입력 원본 변경 발견")
    if run_logged([sys.executable, str(PROJECT_DIR / "evaluation/summarize_benchmark.py"), "--input-root",
                   str(args.output_root), "--output-dir", str(args.output_root / "summary")], args.output_root / "summary.log"):
        raise RuntimeError("통합 결과 요약 실패")
    print("공통 실행 조건 대조 완료:", args.output_root, flush=True)


if __name__ == "__main__":
    main()
