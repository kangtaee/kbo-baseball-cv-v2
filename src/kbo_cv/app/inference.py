"""Streaming upload validation and pluggable detector backends."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Protocol

from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError

from kbo_cv.app.config import DEFAULT_ALLOWED_IMAGE_EXTS, DEFAULT_ALLOWED_VIDEO_EXTS
from kbo_cv.app.schemas import DetectionItem
from kbo_cv.constants import CLASS_NAMES, DEFAULT_UI_ZONES

logger = logging.getLogger(__name__)

_CHUNK_BYTES = 1024 * 1024
_MAX_IMAGE_PIXELS = 25_000_000
_EXT_TO_PIL_FORMATS: dict[str, frozenset[str]] = {
    ".png": frozenset({"PNG"}),
    ".jpg": frozenset({"JPEG"}),
    ".jpeg": frozenset({"JPEG"}),
    ".webp": frozenset({"WEBP"}),
}


class UploadValidationError(Exception):
    """Raised when an uploaded file fails size, type, or integrity validation."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class DetectorBackend(Protocol):
    """Protocol implemented by detection backends serving the web app."""

    name: str
    mode: str

    def predict_image(self, image_path: Path, conf: float = 0.25) -> list[DetectionItem]:
        """Return normalized detections for ``image_path``."""


def is_center_in_ui_zone(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    ui_zones: dict[str, tuple[float, float, float, float]] | None = None,
) -> bool:
    zones = DEFAULT_UI_ZONES if ui_zones is None else ui_zones
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    return any(zx1 <= cx <= zx2 and zy1 <= cy <= zy2 for zx1, zy1, zx2, zy2 in zones.values())


class FallbackDemoDetector:
    """Safe no-weight fallback detector so the app starts cleanly without GPU weights."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.mode = "demo_no_weights"

    def predict_image(self, image_path: Path, conf: float = 0.25) -> list[DetectionItem]:
        return []


class UltralyticsDetector:
    """Lazy-loading Ultralytics detector supporting ``.pt`` and ``.onnx`` weights."""

    def __init__(self, weights_path: Path, name: str) -> None:
        from ultralytics import YOLO

        self.name = name
        self.mode = "onnx" if weights_path.suffix.lower() == ".onnx" else "pytorch"
        self._model = YOLO(str(weights_path))

    def predict_image(self, image_path: Path, conf: float = 0.25) -> list[DetectionItem]:
        results = self._model.predict(source=str(image_path), conf=conf, verbose=False)
        if not results or results[0].boxes is None or results[0].boxes.cls is None:
            return []
        boxes = results[0].boxes
        items: list[DetectionItem] = []
        for cls_idx, score, xyxyn in zip(
            boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxyn.tolist(), strict=True
        ):
            cid = int(cls_idx)
            cname = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else f"class_{cid}"
            x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in xyxyn)
            items.append(
                DetectionItem(
                    class_id=cid,
                    class_name=cname,
                    confidence=round(float(score), 4),
                    x1=round(x1, 5),
                    y1=round(y1, 5),
                    x2=round(x2, 5),
                    y2=round(y2, 5),
                    in_ui_zone=is_center_in_ui_zone(x1, y1, x2, y2),
                )
            )
        return items


def load_detector(weights_path: Path | None, label: str) -> DetectorBackend:
    """Load an Ultralytics detector when weights exist, otherwise return a fallback."""
    if weights_path is not None and weights_path.exists():
        try:
            return UltralyticsDetector(
                weights_path=weights_path,
                name=f"{label}:{weights_path.name}",
            )
        except Exception as exc:
            logger.warning("Failed to load %s weights from %s: %s", label, weights_path, exc)
    return FallbackDemoDetector(name=f"{label}:fallback")


def _validate_extension(filename: str, allowed_exts: frozenset[str], kind: str) -> str:
    if not filename:
        raise UploadValidationError("Filename is required.", status_code=400)
    ext = Path(filename).suffix.lower()
    if ext not in allowed_exts:
        raise UploadValidationError(
            f"Unsupported {kind} file type. Allowed: {sorted(allowed_exts)}",
            status_code=400,
        )
    return ext


async def _stream_to_path(
    upload: UploadFile,
    dest_path: Path,
    max_bytes: int,
    kind: str,
) -> int:
    total = 0
    try:
        with open(dest_path, "wb") as out_file:
            while True:
                chunk = await upload.read(_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise UploadValidationError(
                        f"{kind.capitalize()} exceeds max allowed size ({max_bytes} bytes).",
                        status_code=413,
                    )
                out_file.write(chunk)
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise

    if total == 0:
        dest_path.unlink(missing_ok=True)
        raise UploadValidationError(f"Uploaded {kind} is empty.", status_code=400)
    return total


def _verify_and_reencode_image(raw_path: Path, final_path: Path, ext: str) -> tuple[int, int]:
    """Validate format, pixel cap, decode pixels, and re-encode cleanly."""
    expected_formats = _EXT_TO_PIL_FORMATS[ext]
    try:
        with Image.open(raw_path) as img:
            if img.format not in expected_formats:
                raise UploadValidationError(
                    "Uploaded image content does not match file extension.",
                    status_code=400,
                )
            width, height = img.size
            if width * height > _MAX_IMAGE_PIXELS:
                raise UploadValidationError(
                    f"Image resolution exceeds max allowed ({_MAX_IMAGE_PIXELS} pixels).",
                    status_code=413,
                )
            rgb = img.convert("RGB")
            save_fmt = "JPEG" if ext in (".jpg", ".jpeg") else img.format
            rgb.save(final_path, format=save_fmt)
            return width, height
    except UploadValidationError:
        raw_path.unlink(missing_ok=True)
        final_path.unlink(missing_ok=True)
        raise
    except Image.DecompressionBombError as exc:
        raw_path.unlink(missing_ok=True)
        final_path.unlink(missing_ok=True)
        raise UploadValidationError("Image exceeds decompression safety limit.", status_code=413) from exc  # noqa: E501
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raw_path.unlink(missing_ok=True)
        final_path.unlink(missing_ok=True)
        raise UploadValidationError("Uploaded file is not a valid image.", status_code=400) from exc
    finally:
        raw_path.unlink(missing_ok=True)


def _has_valid_video_magic(path: Path, ext: str) -> bool:
    with open(path, "rb") as f:
        header = f.read(16)
    if ext in (".mp4", ".mov"):
        return len(header) >= 8 and header[4:8] == b"ftyp"
    if ext == ".avi":
        return len(header) >= 12 and header[0:4] == b"RIFF" and header[8:12] == b"AVI "
    if ext == ".mkv":
        return len(header) >= 4 and header[0:4] == b"\x1a\x45\xdf\xa3"
    return False


async def stream_and_validate_image(
    upload: UploadFile,
    dest_dir: Path,
    max_bytes: int,
) -> tuple[str, Path, int, int]:
    """Stream, validate extension/size/format/pixels, and re-encode an uploaded image."""
    ext = _validate_extension(upload.filename or "", DEFAULT_ALLOWED_IMAGE_EXTS, "image")
    uid = uuid.uuid4().hex
    dest_dir.mkdir(parents=True, exist_ok=True)
    raw_path = dest_dir / f"{uid}.upload.tmp"
    final_path = dest_dir / f"{uid}{ext}"
    await _stream_to_path(upload, raw_path, max_bytes=max_bytes, kind="image")
    width, height = _verify_and_reencode_image(raw_path, final_path, ext)
    return uid, final_path, width, height


async def stream_and_validate_video(
    upload: UploadFile,
    dest_dir: Path,
    max_bytes: int,
) -> tuple[str, Path]:
    """Stream and validate extension, size, and container magic bytes for a video."""
    ext = _validate_extension(upload.filename or "", DEFAULT_ALLOWED_VIDEO_EXTS, "video")
    uid = uuid.uuid4().hex
    dest_dir.mkdir(parents=True, exist_ok=True)
    save_path = dest_dir / f"{uid}{ext}"
    await _stream_to_path(upload, save_path, max_bytes=max_bytes, kind="video")
    if not _has_valid_video_magic(save_path, ext):
        save_path.unlink(missing_ok=True)
        raise UploadValidationError(
            "Uploaded video content does not match a valid container header.",
            status_code=400,
        )
    return uid, save_path
