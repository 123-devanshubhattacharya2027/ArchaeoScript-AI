"""Pydantic response models for the ArchaeoScript API."""

from typing import Literal

from pydantic import BaseModel, Field


class EngineReadiness(BaseModel):
    name: str
    ready: bool
    mode: Literal["placeholder"]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    engine_a: EngineReadiness
    engine_b: EngineReadiness


class DetectionItem(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: tuple[float, float, float, float] | None = Field(
        default=None,
        description="Normalized bounding box in x_min, y_min, x_max, y_max order.",
    )
    similarity_score: float | None = Field(default=None, ge=0.0, le=1.0)


class AnalysisResponse(BaseModel):
    status: Literal["success"]
    script_type: Literal["indus", "brahmi"]
    filename: str
    processed_preview_path: str
    detections: list[DetectionItem]
    is_mock: bool = True
