"""Windows PC의 원본 탐지 데이터에서 평가 이미지를 선별하고 검토용 미리보기를 만든다.

탐지 라벨은 후보 추출에만 사용하며 시멘틱·경로 정답으로 변환하지 않는다.
원본 이미지 바이트를 보존하고 미리보기만 축소한다.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "loco": ("final_five_class/loco_reviewed_v1/test.txt", ("AMR", "cart", "forklift", "palletjack", "person")),
    "addverb": ("addverb_v2_grouped/test.txt", ("AMR", "cart", "forklift", "ladder", "pallet", "palletjack", "person")),
}


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preview(entries, directory, prefix):
    """번호·출처를 붙인 연락 시트만 생성하며 추론용 원본은 가공하지 않는다."""
    directory.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 17)
    for offset in range(0, len(entries), 20):
        part = entries[offset:offset + 20]
        sheet = Image.new("RGB", (1600, ((len(part) + 3) // 4) * 260), "white")
        draw = ImageDraw.Draw(sheet)
        for index, entry in enumerate(part):
            x, y = index % 4 * 400, index // 4 * 260
            with Image.open(entry["source_path"]) as image:
                tile = ImageOps.contain(image.convert("RGB"), (392, 218))
            sheet.paste(tile, (x + (400 - tile.width) // 2, y + 2))
            label = f'{entry.get("number", entry.get("id"))} / {entry["source"]}'
            note = entry.get("selection_note") or ", ".join(entry.get("detection_classes", [])) or "라벨 없음·장면 검토 필요"
            draw.text((x + 6, y + 220), label, font=font, fill="black")
            draw.text((x + 6, y + 241), note[:27], font=font, fill="black")
        sheet.save(directory / f"{prefix}_{offset // 20 + 1:02d}.jpg", quality=95)


def candidates(source_root, output):
    """출처·객체 조합별로 후보를 고르게 뽑고 유사 프레임을 축소된 영상 해시로 억제한다."""
    if output.exists():
        raise FileExistsError("기존 후보 목록을 덮어쓰지 않습니다.")
    old = json.loads((ROOT / "data/representative_images.json").read_text(encoding="utf-8"))
    original_hashes = {digest(ROOT / "data" / p["file"]) for p in old["images"]}
    groups = defaultdict(list)
    for source, (split, classes) in SOURCES.items():
        for line in (source_root / split).read_text(encoding="utf-8-sig").splitlines():
            path = Path(line.strip())
            if not path.is_file():
                raise FileNotFoundError(path)
            label_path = Path(str(path).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt")
            rows = label_path.read_text(encoding="utf-8").splitlines() if label_path.exists() else []
            counts = Counter(classes[int(row.split()[0])] for row in rows if row.strip())
            group = "person+equipment" if "person" in counts and any(k in counts for k in ("AMR", "cart", "forklift", "palletjack")) else (
                "person" if "person" in counts else next((k for k in ("AMR", "forklift", "palletjack", "cart") if k in counts), "other"))
            groups[source, group].append({"source": source, "source_path": str(path), "source_split": split,
                                         "detection_classes": sorted(counts), "detection_counts": dict(counts),
                                         "candidate_group": group})
    rng = random.Random(20261013)
    chosen, exact, hashes = [], set(original_hashes), defaultdict(list)
    for (source, group), entries in sorted(groups.items()):
        rng.shuffle(entries)
        quota = 16 if source == "loco" and group == "other" else 12 if source == "loco" else 8
        accepted = 0
        for entry in entries:
            path = Path(entry["source_path"])
            sha = digest(path)
            if sha in exact:
                continue
            with Image.open(path) as image:
                thumbnail = image.convert("L").resize((9, 8))
                values = list(thumbnail.get_flattened_data() if hasattr(thumbnail, "get_flattened_data") else thumbnail.getdata())
                dhash = sum(int(values[r * 9 + c] > values[r * 9 + c + 1]) << (r * 8 + c) for r in range(8) for c in range(8))
                size = list(image.size)
            if any((dhash ^ h).bit_count() < 5 for h in hashes[source]):
                continue
            entry.update(id=f"C{len(chosen) + 1:03d}", image_sha256=sha, original_size=size)
            chosen.append(entry); exact.add(sha); hashes[source].append(dhash); accepted += 1
            if accepted == quota:
                break
    save_json(output, {"purpose": "시각 검토용 후보이며 이벤트 정답 아님", "images": chosen})
    preview(chosen, ROOT / "results/image_selection_20261013", "candidates")
    print("후보 수:", len(chosen), "출처별:", dict(Counter(e["source"] for e in chosen)))


def finalize(candidate_file, selection_file, output):
    """검토한 선택 목록만 복사하고 출처·선정 메모·원본 동일성을 남긴다."""
    if output.exists():
        raise FileExistsError("기존 평가 세트를 덮어쓰지 않습니다.")
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    candidate_map = {p["id"]: p for p in json.loads(candidate_file.read_text(encoding="utf-8"))["images"]}
    old = json.loads((ROOT / "data/representative_images.json").read_text(encoding="utf-8"))["images"]
    entries = []
    for number in selection["retain_original_numbers"]:
        item = next(p for p in old if p["number"] == number)
        entries.append({**item, "source": "aihub" if "aihub" in item["file"] else "addverb" if "addverb" in item["file"] else "loco",
                        "original_number": number, "source_path": str(ROOT / "data" / item["file"]),
                        "original_dataset_path": item["source_path"], "origin": "retained"})
        entries[-1]["selection_note"] = selection.get("retained_notes", {}).get(str(number), item["selection_note"])
    for entry in selection["additional_images"]:
        entries.append({**candidate_map[entry["id"]], "selection_note": entry["selection_note"], "origin": "additional"})
    if len(entries) != 50 or len({digest(Path(p["source_path"])) for p in entries}) != 50:
        raise ValueError("50장 고유 이미지가 필요합니다.")
    output.mkdir(parents=True)
    (output / "images").mkdir()
    for index, entry in enumerate(entries, 1):
        source = Path(entry["source_path"])
        destination = output / "images" / f"{index:02d}_{entry['source']}_{source.name}"
        sha = digest(source)
        shutil.copy2(source, destination)
        if digest(destination) != sha:
            raise ValueError("원본 복사 해시가 다릅니다.")
        entry.update(number=index, file=destination.relative_to(output).as_posix(), image_sha256=sha,
                     review_status="visual_selection_not_semantic_ground_truth")
    save_json(output / "manifest.json", {"description": "얼굴 블러 허용·AIHub 넓은 영역 블러 제외, 기존 11+추가 39장. 선정 메모는 정답 아님.",
              "excluded_original_numbers": selection["excluded_original_numbers"], "images": entries})
    preview(entries, output, "preview")
    print("50장 복사·해시 확인 완료:", output)
    print("출처별:", dict(Counter(e["source"] for e in entries)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("candidates", "finalize"), required=True)
    parser.add_argument("--source-root", type=Path, default=ROOT.parent / "amr_detection/data/processed")
    parser.add_argument("--candidates", type=Path, default=ROOT / "results/image_selection_20261013/candidates.json")
    parser.add_argument("--selection", type=Path, default=ROOT / "data/evaluation50_selection.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/evaluation50")
    args = parser.parse_args()
    for path in (args.candidates, args.output_dir):
        if not path.resolve().is_relative_to(ROOT):
            parser.error("출력은 VLM 프로젝트 내부에만 저장합니다.")
    args.candidates.parent.mkdir(parents=True, exist_ok=True)
    if args.phase == "candidates":
        candidates(args.source_root, args.candidates)
    else:
        finalize(args.candidates, args.selection, args.output_dir)


if __name__ == "__main__":
    main()
