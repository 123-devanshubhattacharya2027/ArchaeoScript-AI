"""FastAPI application for ArchaeoScript image analysis."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal
from uuid import uuid4

import cv2
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.schemas import AnalysisResponse, DetectionItem, EngineReadiness, HealthResponse
from src.preprocessing.enhance_edges import process_image_stages
from src.preprocessing.preprocess import apply_clahe_gray


PROJECT_VERSION = "0.1.0"
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
UPLOADS_DIR = PROJECT_ROOT / "outputs" / "uploads"
PREVIEWS_DIR = PROJECT_ROOT / "outputs" / "api_previews"

app = FastAPI(
    title="ArchaeoScript AI API",
    description="Image preprocessing and placeholder analysis endpoints for ancient scripts.",
    version=PROJECT_VERSION,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def build_health_response() -> HealthResponse:
    """Report API health and the current placeholder state of both engines."""
    return HealthResponse(
        status="ok",
        version=PROJECT_VERSION,
        engine_a=EngineReadiness(
            name="Indus Pattern Recognition",
            ready=False,
            mode="placeholder",
        ),
        engine_b=EngineReadiness(
            name="Brahmi OCR",
            ready=False,
            mode="placeholder",
        ),
    )


def placeholder_detections(script_type: Literal["indus", "brahmi"]) -> list[DetectionItem]:
    """Return clearly marked mock detections until the inference engines are connected."""
    if script_type == "indus":
        return [
            DetectionItem(
                label="indus_sign",
                confidence=0.82,
                bbox=(0.12, 0.18, 0.48, 0.78),
                similarity_score=0.91,
            )
        ]

    return [
        DetectionItem(
            label="brahmi_char",
            confidence=0.86,
            bbox=(0.2, 0.16, 0.52, 0.81),
        )
    ]


@app.get("/", response_model=HealthResponse)
@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Return API status and readiness information for both script engines."""
    return build_health_response()


@app.post("/api/v1/analyze", response_model=AnalysisResponse)
async def analyze_image(
    file: UploadFile = File(...),
    script_type: Literal["indus", "brahmi"] = Form(...),
) -> AnalysisResponse:
    """Save an upload temporarily, preprocess it, and return placeholder detections."""
    original_filename = Path(file.filename or "").name
    extension = Path(original_filename).suffix.lower()
    if not original_filename or extension not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported image extension. Use JPG, JPEG, PNG, WEBP, or BMP.",
        )

    request_id = uuid4().hex
    upload_path = UPLOADS_DIR / f"{request_id}{extension}"
    preview_path = PREVIEWS_DIR / f"{request_id}_enhanced.png"

    try:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
        with upload_path.open("wb") as saved_file:
            while chunk := await file.read(1024 * 1024):
                saved_file.write(chunk)

        image_bgr = cv2.imread(str(upload_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise HTTPException(status_code=400, detail="Uploaded file is not a readable image.")

        try:
            clahe_gray = apply_clahe_gray(image_bgr)
            denoised, _, _ = process_image_stages(clahe_gray)
        except cv2.error as error:
            raise HTTPException(status_code=422, detail="Image preprocessing failed.") from error

        if not cv2.imwrite(str(preview_path), denoised):
            raise HTTPException(status_code=500, detail="Could not save the processed preview.")
    except OSError as error:
        raise HTTPException(status_code=500, detail="Could not store or process the uploaded image.") from error
    finally:
        await file.close()
        upload_path.unlink(missing_ok=True)

    return AnalysisResponse(
        status="success",
        script_type=script_type,
        filename=original_filename,
        processed_preview_path=preview_path.relative_to(PROJECT_ROOT).as_posix(),
        detections=placeholder_detections(script_type),
        is_mock=True,
    )


if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
