"""Pydantic v2 request and response schemas for the KBO CV API."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

_SAFE_UPLOAD_URL_RE = re.compile(r"^/static/uploads/[A-Za-z0-9._-]+\.(png|jpg|jpeg|webp)$")


class DetectionItem(BaseModel):
    """Single normalized ``[0, 1]`` detection returned to the Canvas overlay UI."""

    class_id: int = Field(ge=0)
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)
    in_ui_zone: bool = False

    @model_validator(mode="after")
    def validate_box_order(self) -> DetectionItem:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError("Box coordinates must satisfy x2 >= x1 and y2 >= y1.")
        return self


class PredictResponse(BaseModel):
    """Response payload for ``POST /api/predict``."""

    id: str
    original_filename: str
    image_url: str
    model_version: Literal["v1", "v2"]
    backend_name: str
    backend_mode: str
    width: int
    height: int
    ui_mask_applied: bool
    role_refiner_applied: bool
    detections: list[DetectionItem]


class CompareResponse(BaseModel):
    """Side-by-side comparison payload for ``POST /api/compare``."""

    id: str
    original_filename: str
    image_url: str
    width: int
    height: int
    v1_backend: str
    v2_backend: str
    v1_detections: list[DetectionItem]
    v2_detections: list[DetectionItem]
    v1_ui_fp_count: int
    v2_ui_fp_count: int
    delta_total: int
    delta_ui_fp: int


class SaveExperimentRequest(BaseModel):
    """Payload for persisting an experiment result to SQLite."""

    id: str = Field(min_length=1, max_length=64)
    original_filename: str = Field(min_length=1, max_length=255)
    image_url: str = Field(min_length=1, max_length=512)
    model_version: Literal["v1", "v2"]
    detections: list[DetectionItem] = Field(default_factory=list, max_length=1000)

    @field_validator("image_url")
    @classmethod
    def validate_image_url(cls, value: str) -> str:
        if ".." in value or not _SAFE_UPLOAD_URL_RE.match(value):
            raise ValueError("image_url must reference a stored image under /static/uploads/.")
        return value


class SavedExperimentResponse(BaseModel):
    """Persisted experiment row returned from SQLite."""

    id: str
    original_filename: str
    image_url: str
    model_version: str
    detection_count: int
    detections: list[DetectionItem]
    created_at: str


class JobStatusResponse(BaseModel):
    """Async video job status and progress snapshot."""

    job_id: str
    original_filename: str
    status: Literal["queued", "running", "completed", "failed"]
    progress: int = Field(ge=0, le=100)
    message: str
    video_url: str | None = None
    summary: list[dict[str, int | str]] = Field(default_factory=list)
    created_at: str
    updated_at: str


class SampleItem(BaseModel):
    """Built-in sample KBO test frame metadata."""

    name: str
    url: str


class HealthResponse(BaseModel):
    """Service health and loaded backend mode summary."""

    status: str
    version: str
    v1_backend: str
    v1_mode: str
    v2_backend: str
    v2_mode: str
