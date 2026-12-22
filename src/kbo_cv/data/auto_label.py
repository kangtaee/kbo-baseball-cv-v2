"""Foundation-model pseudo-labeling pipeline with NMS and UI-zone suppression."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field

from kbo_cv.constants import DEFAULT_UI_ZONES, IMAGE_EXTENSIONS

PROMPT_TO_CLASS_ID: dict[str, int] = {
    "umpire": 0,
    "judge": 0,
    "referee": 0,
    "batter": 1,
    "hitter": 1,
    "catcher": 2,
    "pitcher": 3,
    "infielder": 4,
    "fielder": 4,
    "outfielder": 5,
    "runner": 6,
    "baserunner": 6,
}


class RawDetection(BaseModel):
    """Normalized ``[0, 1]`` detection returned by a teacher detector."""

    cls_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    model_config = {"frozen": True}

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)


class AutoLabelStats(BaseModel):
    """Summary statistics from a pseudo-labeling pass."""

    images_processed: int
    total_raw_detections: int
    total_kept_detections: int
    suppressed_ui_detections: int
    suppressed_nms_detections: int
    manifest_path: str
    per_image: dict[str, list[RawDetection]] = Field(default_factory=dict)


class TeacherDetector(Protocol):
    """Protocol implemented by foundation or student pseudo-labeling detectors."""

    def predict(self, image_path: Path) -> list[RawDetection]:
        """Return normalized detections for a single image."""


def _det_iou(a: RawDetection, b: RawDetection) -> float:
    iw = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    ih = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0.0 else 0.0


def nms_detections(
    detections: list[RawDetection],
    iou_threshold: float = 0.50,
    class_aware: bool = True,
) -> list[RawDetection]:
    """Run pure-Python greedy Non-Maximum Suppression returning a new list."""
    ordered = sorted(detections, key=lambda d: d.conf, reverse=True)
    kept: list[RawDetection] = []
    for candidate in ordered:
        suppress = False
        for prev in kept:
            if class_aware and prev.cls_id != candidate.cls_id:
                continue
            if _det_iou(candidate, prev) >= iou_threshold:
                suppress = True
                break
        if not suppress:
            kept.append(candidate)
    return kept


def filter_ui_zone_detections(
    detections: list[RawDetection],
    ui_zones: dict[str, tuple[float, float, float, float]] | None = None,
) -> list[RawDetection]:
    """Drop detections whose centers fall inside static broadcast UI overlay zones."""
    zones = DEFAULT_UI_ZONES if ui_zones is None else ui_zones
    kept: list[RawDetection] = []
    for det in detections:
        in_zone = any(
            x1 <= det.cx <= x2 and y1 <= det.cy <= y2 for x1, y1, x2, y2 in zones.values()
        )
        if not in_zone:
            kept.append(det)
    return kept


class UltralyticsTeacherAdapter:
    """Lazy-loading Ultralytics wrapper conforming to ``TeacherDetector``."""

    def __init__(self, weights_path: Path, conf: float = 0.15, imgsz: int = 640) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is required for UltralyticsTeacherAdapter. Install with `.[cv]`."
            ) from exc
        self._model = YOLO(str(weights_path))
        self._conf = conf
        self._imgsz = imgsz

    def predict(self, image_path: Path) -> list[RawDetection]:
        results = self._model.predict(
            source=str(image_path),
            conf=self._conf,
            imgsz=self._imgsz,
            verbose=False,
        )
        if not results or results[0].boxes is None or results[0].boxes.cls is None:
            return []
        boxes = results[0].boxes
        out: list[RawDetection] = []
        for cls_idx, conf, xyxyn in zip(
            boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxyn.tolist(), strict=True
        ):
            x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in xyxyn)
            out.append(
                RawDetection(cls_id=int(cls_idx), x1=x1, y1=y1, x2=x2, y2=y2, conf=float(conf))
            )
        return out


def _to_yolo_line(det: RawDetection) -> str:
    return f"{det.cls_id} {det.cx:.6f} {det.cy:.6f} {det.width:.6f} {det.height:.6f}"


def run_auto_labeling(
    image_dir: Path,
    out_label_dir: Path,
    teacher: TeacherDetector,
    conf_threshold: float = 0.25,
    iou_nms: float = 0.50,
    suppress_ui_zones: bool = True,
    ui_zones: dict[str, tuple[float, float, float, float]] | None = None,
) -> AutoLabelStats:
    """Generate YOLO pseudo-labels and an Active Learning manifest for ``image_dir``."""
    out_label_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(
        p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    total_raw = 0
    total_kept = 0
    suppressed_ui = 0
    suppressed_nms = 0
    per_image: dict[str, list[RawDetection]] = {}

    for image_path in images:
        raw = [d for d in teacher.predict(image_path) if d.conf >= conf_threshold]
        total_raw += len(raw)

        after_ui = filter_ui_zone_detections(raw, ui_zones=ui_zones) if suppress_ui_zones else raw
        suppressed_ui += len(raw) - len(after_ui)

        kept = nms_detections(after_ui, iou_threshold=iou_nms)
        suppressed_nms += len(after_ui) - len(kept)
        total_kept += len(kept)

        per_image[image_path.name] = kept
        lines = [_to_yolo_line(d) for d in kept]
        text = ("\n".join(lines) + "\n") if lines else ""
        (out_label_dir / f"{image_path.stem}.txt").write_text(text, encoding="utf-8")

    manifest_path = out_label_dir / "auto_label_manifest.json"
    manifest_payload = {
        "conf_threshold": conf_threshold,
        "iou_nms": iou_nms,
        "suppress_ui_zones": suppress_ui_zones,
        "images": {name: [d.model_dump() for d in dets] for name, dets in per_image.items()},
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    return AutoLabelStats(
        images_processed=len(images),
        total_raw_detections=total_raw,
        total_kept_detections=total_kept,
        suppressed_ui_detections=suppressed_ui,
        suppressed_nms_detections=suppressed_nms,
        manifest_path=str(manifest_path),
        per_image=per_image,
    )
