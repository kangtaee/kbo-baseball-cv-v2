"""Environment-driven application configuration."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

DEFAULT_ALLOWED_IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
DEFAULT_ALLOWED_VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".mkv"})


class AppSettings(BaseModel):
    """Runtime settings for the KBO Baseball CV v2 FastAPI application."""

    app_name: str = "KBO Baseball CV v2"
    app_version: str = "0.2.0"
    db_path: Path = Path("outputs/kbo_cv.db")
    storage_dir: Path = Path("outputs/web_storage")
    templates_dir: Path = Path("templates")
    samples_dir: Path = Path("dataset/images/test")
    frontend_dist_dir: Path = Path("frontend/dist")
    pitch_demo_dir: Path = Path("outputs/pitch_demo")
    docs_assets_dir: Path = Path("docs/assets")
    v1_weights_path: Path | None = None
    v2_weights_path: Path | None = None
    max_image_bytes: int = 15 * 1024 * 1024
    max_video_bytes: int = 200 * 1024 * 1024
    max_workers: int = 2
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:8000", "http://localhost:8000"]
    )

    @classmethod
    def from_env(cls) -> AppSettings:
        """Build settings from ``KBO_*`` environment variables."""
        v1_env = os.environ.get("KBO_V1_WEIGHTS")
        v2_env = os.environ.get("KBO_V2_WEIGHTS")
        origins_env = os.environ.get("KBO_ALLOWED_ORIGINS")
        allowed_origins = (
            [o.strip() for o in origins_env.split(",") if o.strip()]
            if origins_env
            else ["http://127.0.0.1:8000", "http://localhost:8000"]
        )
        return cls(
            db_path=Path(os.environ.get("KBO_DB_PATH", "outputs/kbo_cv.db")),
            storage_dir=Path(os.environ.get("KBO_STORAGE_DIR", "outputs/web_storage")),
            templates_dir=Path(os.environ.get("KBO_TEMPLATES_DIR", "templates")),
            samples_dir=Path(os.environ.get("KBO_SAMPLES_DIR", "dataset/images/test")),
            frontend_dist_dir=Path(os.environ.get("KBO_FRONTEND_DIST_DIR", "frontend/dist")),
            pitch_demo_dir=Path(os.environ.get("KBO_PITCH_DEMO_DIR", "outputs/pitch_demo")),
            docs_assets_dir=Path(os.environ.get("KBO_DOCS_ASSETS_DIR", "docs/assets")),
            v1_weights_path=Path(v1_env) if v1_env else None,
            v2_weights_path=Path(v2_env) if v2_env else None,
            allowed_origins=allowed_origins,
        )
