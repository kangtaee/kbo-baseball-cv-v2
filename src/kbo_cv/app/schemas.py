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
    inference_ms: float = 0.0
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


class PitchClipRelease(BaseModel):
    """Normalized release mechanics for a single pitch clip."""

    throwing_hand: Literal["right", "left"]
    release_frame_index: int
    release_time_sec: float
    release_x: float
    release_y: float
    arm_slot_deg: float
    peak_wrist_speed: float


class PitchClipSegment(BaseModel):
    """Segment bounds within the source broadcast video."""

    start_frame: int = 0
    end_frame: int = 0
    start_sec: float
    end_sec: float
    duration_sec: float


class PitchClipSummary(BaseModel):
    """Summary metadata and release analysis for one selected pitch clip."""

    label: str
    matchup: str
    segment: PitchClipSegment
    valid_pose_frames: int
    total_frames: int
    release: PitchClipRelease


class PitchDeltas(BaseModel):
    """Differences between Clip B and Clip A release metrics."""

    delta_release_x: float
    delta_release_y: float
    delta_arm_slot_deg: float
    delta_peak_wrist_speed: float


class PitchDemoMedia(BaseModel):
    """Available server-hosted media URLs for the Pitch Lab demo."""

    comparison_png_url: str | None = None
    clip_a_url: str | None = None
    clip_b_url: str | None = None
    ghost_overlay_url: str | None = None


class PitchDemoResponse(BaseModel):
    """Verified KBO broadcast outing summary for the Pitch Biomechanics Lab."""

    source_title: str
    source_channel: str
    source_url: str
    video_width: int
    video_height: int
    video_fps: float
    video_duration_sec: float
    total_frames: int
    detector_model: str
    pose_model: str
    total_pitch_segments_found: int
    background_mse: float
    clip_a: PitchClipSummary
    clip_b: PitchClipSummary
    deltas_b_minus_a: PitchDeltas
    media: PitchDemoMedia


class AblationEntry(BaseModel):
    """Controlled ablation evaluation result on DS_V2/test."""

    experiment: str
    description: str
    map50: float
    mean_precision: float
    mean_recall: float
    cls_err: int
    bg_fp: int
    ui_bg_fp: int
    missed_fn: int


class BenchmarkEntry(BaseModel):
    """Hardware latency/FPS benchmark entry."""

    model_name: str
    runtime: str
    precision: str
    device: str
    mean_ms: float
    p50_ms: float
    p95_ms: float
    fps: float


class DataHygieneSummary(BaseModel):
    """Verified v1 to DS_V2 data quality audit summary."""

    total_images: int
    train_images: int
    val_images: int
    test_images: int
    atomic_groups: int
    v1_leaked_frames: int
    v1_leakage_pct: float
    v2_leaked_frames: int
    v2_leakage_pct: float
    invalid_labels_removed: int
    collisions_resolved: int


class OpsBenchmarksResponse(BaseModel):
    """Consolidated Model Ops telemetry and verified benchmark results."""

    dataset_hygiene: DataHygieneSummary
    ablation: list[AblationEntry]
    benchmarks: list[BenchmarkEntry]
