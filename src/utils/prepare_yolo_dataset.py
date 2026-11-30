"""Validate annotated images and prepare an 80/20 YOLO dataset split."""

from __future__ import annotations

import argparse
import math
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
CLASS_COUNT = 2
VALIDATION_FRACTION = 0.2
DEFAULT_SEED = 42


@dataclass(frozen=True)
class ImageLabelPair:
    image_path: Path
    label_path: Path
    relative_path: Path


def parse_arguments() -> argparse.Namespace:
    """Parse paths to the source images and their YOLO annotation files."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=(
            "Validate YOLO bounding-box annotations and copy image/label pairs "
            "into an 80/20 train/validation split."
        )
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        required=True,
        help="Directory containing source images (subdirectories are supported).",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        required=True,
        help="Directory containing matching YOLO .txt files and subdirectories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/yolo_dataset"),
        help="Dataset output directory (default: data/yolo_dataset).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Shuffle seed for a reproducible split (default: {DEFAULT_SEED}).",
    )
    arguments = parser.parse_args()

    for argument_name in ("images_dir", "labels_dir", "output_dir"):
        path = getattr(arguments, argument_name)
        if not path.is_absolute():
            setattr(arguments, argument_name, project_root / path)

    return arguments


def validate_label_file(label_path: Path) -> str | None:
    """Return a problem description if a label file is empty or not valid YOLO."""
    try:
        contents = label_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as error:
        return f"cannot read label file ({error})"

    annotation_lines = [
        (line_number, line.split())
        for line_number, line in enumerate(contents.splitlines(), start=1)
        if line.strip()
    ]
    if not annotation_lines:
        return "empty annotation file"

    for line_number, fields in annotation_lines:
        if len(fields) != 5:
            return f"line {line_number} must contain class_id, x_center, y_center, width, height"

        try:
            class_id = int(fields[0])
            x_center, y_center, width, height = (float(value) for value in fields[1:])
        except ValueError:
            return f"line {line_number} contains a non-numeric value"

        if not 0 <= class_id < CLASS_COUNT:
            return f"line {line_number} has a class_id outside [0, {CLASS_COUNT - 1}]"
        if not all(math.isfinite(value) for value in (x_center, y_center, width, height)):
            return f"line {line_number} contains a non-finite coordinate"
        if not 0 <= x_center <= 1 or not 0 <= y_center <= 1:
            return f"line {line_number} has a center coordinate outside [0, 1]"
        if not 0 < width <= 1 or not 0 < height <= 1:
            return f"line {line_number} has a width or height outside (0, 1]"

    return None


def find_valid_pairs(images_dir: Path, labels_dir: Path) -> tuple[list[ImageLabelPair], list[str]]:
    """Find source images and report missing or invalid corresponding labels."""
    image_paths = sorted(
        path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    pairs: list[ImageLabelPair] = []
    problems: list[str] = []

    if not image_paths:
        problems.append(f"No supported images found in {images_dir}")
        return pairs, problems

    for image_path in image_paths:
        relative_path = image_path.relative_to(images_dir)
        label_path = labels_dir / relative_path.with_suffix(".txt")
        if not label_path.is_file():
            problems.append(f"[MISSING] {image_path}: expected {label_path}")
            continue

        issue = validate_label_file(label_path)
        if issue:
            problems.append(f"[INVALID] {label_path}: {issue}")
            continue

        pairs.append(ImageLabelPair(image_path, label_path, relative_path))

    return pairs, problems


def split_pairs(
    pairs: list[ImageLabelPair], seed: int
) -> tuple[list[ImageLabelPair], list[ImageLabelPair]]:
    """Shuffle pairs deterministically and reserve approximately 20% for validation."""
    shuffled_pairs = pairs.copy()
    random.Random(seed).shuffle(shuffled_pairs)

    validation_count = math.floor(len(shuffled_pairs) * VALIDATION_FRACTION + 0.5)
    if len(shuffled_pairs) > 1:
        validation_count = max(1, validation_count)

    split_index = len(shuffled_pairs) - validation_count
    return shuffled_pairs[:split_index], shuffled_pairs[split_index:]


def copy_split(pairs: list[ImageLabelPair], split: str, output_dir: Path) -> None:
    """Copy each image and label to matching relative paths in its split."""
    for pair in pairs:
        image_destination = output_dir / split / "images" / pair.relative_path
        label_destination = output_dir / split / "labels" / pair.relative_path.with_suffix(".txt")
        image_destination.parent.mkdir(parents=True, exist_ok=True)
        label_destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pair.image_path, image_destination)
        shutil.copy2(pair.label_path, label_destination)


def clear_existing_split_files(output_dir: Path) -> None:
    """Remove prior generated images and labels so reruns cannot leave stale pairs."""
    for split in ("train", "val"):
        image_dir = output_dir / split / "images"
        label_dir = output_dir / split / "labels"

        if image_dir.exists():
            for path in image_dir.rglob("*"):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    path.unlink()
        if label_dir.exists():
            for path in label_dir.rglob("*.txt"):
                path.unlink()


def is_within(path: Path, parent: Path) -> bool:
    """Return whether path resolves to parent or one of its descendants."""
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def main() -> int:
    """Validate inputs and create the YOLO dataset structure and split."""
    arguments = parse_arguments()

    if any(
        is_within(arguments.output_dir, source_dir)
        or is_within(source_dir, arguments.output_dir)
        for source_dir in (arguments.images_dir, arguments.labels_dir)
    ):
        print(
            "ERROR: The output directory must not overlap either source directory.",
            file=sys.stderr,
        )
        return 1

    for directory in (
        arguments.output_dir / "train" / "images",
        arguments.output_dir / "train" / "labels",
        arguments.output_dir / "val" / "images",
        arguments.output_dir / "val" / "labels",
    ):
        directory.mkdir(parents=True, exist_ok=True)

    for source_dir in (arguments.images_dir, arguments.labels_dir):
        if not source_dir.is_dir():
            print(f"ERROR: Source directory does not exist: {source_dir}", file=sys.stderr)
            return 1

    pairs, problems = find_valid_pairs(arguments.images_dir, arguments.labels_dir)
    if problems:
        print("Annotation check failed; no files were copied:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        print(
            f"Valid pairs: {len(pairs)}; reported issues: {len(problems)}",
            file=sys.stderr,
        )
        return 1

    train_pairs, validation_pairs = split_pairs(pairs, arguments.seed)
    clear_existing_split_files(arguments.output_dir)
    copy_split(train_pairs, "train", arguments.output_dir)
    copy_split(validation_pairs, "val", arguments.output_dir)

    print(f"Dataset prepared at: {arguments.output_dir}")
    print(f"Train: {len(train_pairs)} image/label pairs")
    print(f"Validation: {len(validation_pairs)} image/label pairs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
