"""Run YOLO symbol detection and save annotated image previews."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
DEFAULT_TRAINED_WEIGHTS = (
    PROJECT_ROOT
    / "runs"
    / "detect"
    / "archaeoscript_yolo"
    / "weights"
    / "best.pt"
)
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "yolo_dataset" / "val" / "images"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "detections"


def parse_arguments() -> argparse.Namespace:
    """Parse inference and preview options."""
    parser = argparse.ArgumentParser(description="Preview YOLO symbol detections.")
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Image file or directory to run inference on.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="Trained weights path; defaults to best.pt or pretrained yolov8n.pt.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for annotated previews (default: outputs/detections).",
    )
    arguments = parser.parse_args()

    for argument_name in ("source", "weights", "output_dir"):
        path = getattr(arguments, argument_name)
        if path is not None and not path.is_absolute():
            setattr(arguments, argument_name, PROJECT_ROOT / path)

    return arguments


def validate_source(source: Path) -> None:
    """Ensure the inference source is an image or a directory containing images."""
    if source.is_file():
        if source.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image file: {source}")
        return
    if not source.is_dir():
        raise ValueError(f"Image source does not exist: {source}")

    if not any(
        path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        for path in source.rglob("*")
    ):
        raise ValueError(f"Image source contains no supported images: {source}")


def resolve_weights(weights: Path | None) -> str:
    """Prefer a trained checkpoint, with pretrained YOLOv8n as the default fallback."""
    if weights is not None:
        if weights.is_file():
            return str(weights)
        if weights.parent == PROJECT_ROOT and weights.name == "yolov8n.pt":
            return "yolov8n.pt"
        raise ValueError(f"Weights file does not exist: {weights}")

    if DEFAULT_TRAINED_WEIGHTS.is_file():
        return str(DEFAULT_TRAINED_WEIGHTS)

    print(
        f"Trained weights not found at {DEFAULT_TRAINED_WEIGHTS}; using yolov8n.pt.",
        file=sys.stderr,
    )
    return "yolov8n.pt"


def main() -> int:
    """Run inference and save rendered bounding-box previews."""
    arguments = parse_arguments()
    if arguments.imgsz < 1 or not 0 <= arguments.conf <= 1:
        print("ERROR: imgsz must be positive and conf must be between 0 and 1.", file=sys.stderr)
        return 2

    try:
        validate_source(arguments.source)
        weights = resolve_weights(arguments.weights)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Loading model: {weights}")
    model = YOLO(weights)
    model.predict(
        source=str(arguments.source),
        imgsz=arguments.imgsz,
        conf=arguments.conf,
        device=device,
        save=True,
        project=str(arguments.output_dir.parent),
        name=arguments.output_dir.name,
        exist_ok=True,
    )
    print(f"Annotated previews saved to: {arguments.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
