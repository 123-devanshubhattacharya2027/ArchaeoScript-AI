"""Preflight and train the ArchaeoScript YOLOv8 symbol detector."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
DEFAULT_DATA = PROJECT_ROOT / "data" / "yolo_dataset" / "data.yaml"


def parse_arguments() -> argparse.Namespace:
    """Parse training options."""
    parser = argparse.ArgumentParser(description="Train the ArchaeoScript YOLOv8 detector.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="YOLO dataset YAML file.")
    parser.add_argument("--model", default="yolov8n.pt", help="Pretrained model or weights path.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("runs/detect"),
        help="Directory for training runs (default: runs/detect).",
    )
    parser.add_argument(
        "--name",
        default="archaeoscript_yolo",
        help="Training run name (default: archaeoscript_yolo).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the dataset and initialize the model without training.",
    )
    arguments = parser.parse_args()

    if not arguments.data.is_absolute():
        arguments.data = PROJECT_ROOT / arguments.data
    if not arguments.project.is_absolute():
        arguments.project = PROJECT_ROOT / arguments.project

    return arguments


def _class_names(config: dict[str, Any]) -> list[str]:
    """Return and validate the class names from a YOLO data configuration."""
    names = config.get("names")
    if isinstance(names, dict):
        values = list(names.values())
    elif isinstance(names, list):
        values = names
    else:
        raise ValueError("data.yaml must define class names as a list or mapping.")

    if not values or any(not isinstance(name, str) or not name.strip() for name in values):
        raise ValueError("data.yaml class names must be non-empty strings.")
    return values


def validate_dataset(data_file: Path) -> dict[str, Any]:
    """Load the YOLO YAML and ensure both image splits are present and non-empty."""
    if not data_file.is_file():
        raise ValueError(f"Dataset YAML does not exist: {data_file}")

    try:
        config = yaml.safe_load(data_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"Could not read dataset YAML {data_file}: {error}") from error

    if not isinstance(config, dict):
        raise ValueError(f"Dataset YAML must contain a mapping: {data_file}")
    _class_names(config)

    dataset_root_value = config.get("path", str(data_file.parent))
    if not isinstance(dataset_root_value, str):
        raise ValueError("The dataset 'path' setting must be a string.")
    dataset_root = Path(dataset_root_value)
    if not dataset_root.is_absolute():
        dataset_root = PROJECT_ROOT / dataset_root

    for split in ("train", "val"):
        split_value = config.get(split)
        if not isinstance(split_value, str) or not split_value.strip():
            raise ValueError(f"Dataset YAML must define a non-empty '{split}' path.")

        image_dir = Path(split_value)
        if not image_dir.is_absolute():
            image_dir = dataset_root / image_dir
        if not image_dir.is_dir():
            raise ValueError(f"{split} image directory does not exist: {image_dir}")

        images = [
            path
            for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not images:
            raise ValueError(f"{split} image directory contains no supported images: {image_dir}")

        print(f"{split}: {len(images)} images found in {image_dir}")

    return config


def select_device() -> int | str:
    """Select the first CUDA device when available, otherwise use CPU."""
    return 0 if torch.cuda.is_available() else "cpu"


def main() -> int:
    """Validate the dataset and initialize/train the detector."""
    os.chdir(PROJECT_ROOT)
    arguments = parse_arguments()
    if arguments.epochs < 1 or arguments.imgsz < 1 or arguments.batch < 1:
        print("ERROR: epochs, imgsz, and batch must be positive integers.", file=sys.stderr)
        return 2

    try:
        validate_dataset(arguments.data)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    device = select_device()
    print(f"Using {'CUDA device 0' if device == 0 else 'CPU'}.")
    print(f"Initializing model: {arguments.model}")
    model = YOLO(arguments.model)

    if arguments.dry_run:
        print("Dry run passed: dataset configuration is valid and the model initialized.")
        return 0

    model.train(
        data=str(arguments.data),
        epochs=arguments.epochs,
        imgsz=arguments.imgsz,
        batch=arguments.batch,
        project=str(arguments.project),
        name=arguments.name,
        device=device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
