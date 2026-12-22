"""Dynamic team-uniform anchor refiner for runner vs infielder disambiguation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel

from kbo_cv.constants import DEFAULT_UI_ZONES, IMAGE_EXTENSIONS

BATTER_CLS = 1
CATCHER_CLS = 2
PITCHER_CLS = 3
INFIELDER_CLS = 4
RUNNER_CLS = 6

_DEFENSE_ANCHOR_CLASSES = frozenset({PITCHER_CLS, CATCHER_CLS})
_OFFENSE_ANCHOR_CLASSES = frozenset({BATTER_CLS})


class DetectionBox(BaseModel):
    """Immutable normalized ``[0, 1]`` detection box."""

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


class TeamColorAnchors(BaseModel):
    """Learned defense and offense jersey RGB anchors for a broadcast clip/game."""

    defense_rgb: tuple[float, float, float] | None = None
    offense_rgb: tuple[float, float, float] | None = None
    defense_count: int = 0
    offense_count: int = 0

    model_config = {"frozen": True}

    @property
    def is_ready(self) -> bool:
        return self.defense_rgb is not None and self.offense_rgb is not None


def rgb_to_perceptual_lab(rgb: np.ndarray | tuple[float, float, float]) -> np.ndarray:
    """Convert sRGB ``[0, 255]`` values to a perceptual CIE Lab-like 3-vector.

    Pure NumPy implementation (zero OpenCV dependency) using D65 illuminant.
    """
    arr = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)

    # sRGB to XYZ (D65)
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = linear @ matrix.T
    ref = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    scaled = xyz / ref

    delta = 6.0 / 29.0
    f = np.where(
        scaled > delta**3,
        np.cbrt(np.maximum(scaled, 0.0)),
        scaled / (3.0 * delta**2) + 4.0 / 29.0,
    )
    l_chan = 116.0 * f[..., 1] - 16.0
    a_chan = 500.0 * (f[..., 0] - f[..., 1])
    b_chan = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([l_chan, a_chan, b_chan], axis=-1)


def extract_torso_color(
    image_rgb: np.ndarray,
    box: DetectionBox,
    min_foreground_pixels: int = 8,
) -> np.ndarray | None:
    """Extract the median jersey RGB color from the upper-torso crop of ``box``.

    Filters out grass-green and infield-dirt background pixels when sufficient
    foreground pixels remain.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image array (H, W, 3), got shape={image_rgb.shape}")
    h, w, _ = image_rgb.shape
    bw = box.width
    bh = box.height
    if bw <= 0.0 or bh <= 0.0:
        return None

    x1 = max(0, min(w - 1, int(round((box.x1 + 0.20 * bw) * w))))
    x2 = max(x1 + 1, min(w, int(round((box.x1 + 0.80 * bw) * w))))
    y1 = max(0, min(h - 1, int(round((box.y1 + 0.18 * bh) * h))))
    y2 = max(y1 + 1, min(h, int(round((box.y1 + 0.55 * bh) * h))))

    crop = image_rgb[y1:y2, x1:x2, :].reshape(-1, 3).astype(np.float64)
    if crop.shape[0] == 0:
        return None

    r, g, b = crop[:, 0], crop[:, 1], crop[:, 2]
    is_grass = (g > r * 1.15) & (g > b * 1.15) & (g > 50.0)
    is_dirt = (r > g * 1.18) & (g > b * 1.18) & (r > 65.0) & (r < 190.0)
    fg = crop[~(is_grass | is_dirt)]
    sample = fg if fg.shape[0] >= min_foreground_pixels else crop
    return np.median(sample, axis=0)


def _blend_anchor(
    existing_rgb: tuple[float, float, float] | None,
    existing_count: int,
    new_colors: list[np.ndarray],
) -> tuple[tuple[float, float, float] | None, int]:
    if not new_colors:
        return existing_rgb, existing_count
    batch_mean = np.mean(np.stack(new_colors, axis=0), axis=0)
    batch_n = len(new_colors)
    if existing_rgb is None or existing_count == 0:
        return (float(batch_mean[0]), float(batch_mean[1]), float(batch_mean[2])), batch_n

    prev = np.asarray(existing_rgb, dtype=np.float64)
    total_n = existing_count + batch_n
    merged = (prev * existing_count + batch_mean * batch_n) / total_n
    return (float(merged[0]), float(merged[1]), float(merged[2])), total_n


def build_team_anchors(
    image_rgb: np.ndarray,
    detections: list[DetectionBox],
    anchor_conf: float = 0.65,
    existing: TeamColorAnchors | None = None,
) -> TeamColorAnchors:
    """Update defense/offense uniform anchors using high-confidence role detections."""
    defense_samples: list[np.ndarray] = []
    offense_samples: list[np.ndarray] = []

    for det in detections:
        if det.conf < anchor_conf:
            continue
        if det.cls_id in _DEFENSE_ANCHOR_CLASSES:
            color = extract_torso_color(image_rgb, det)
            if color is not None:
                defense_samples.append(color)
        elif det.cls_id in _OFFENSE_ANCHOR_CLASSES:
            color = extract_torso_color(image_rgb, det)
            if color is not None:
                offense_samples.append(color)

    prev = existing if existing is not None else TeamColorAnchors()
    def_rgb, def_n = _blend_anchor(prev.defense_rgb, prev.defense_count, defense_samples)
    off_rgb, off_n = _blend_anchor(prev.offense_rgb, prev.offense_count, offense_samples)
    return TeamColorAnchors(
        defense_rgb=def_rgb,
        offense_rgb=off_rgb,
        defense_count=def_n,
        offense_count=off_n,
    )


def refine_detections(
    image_rgb: np.ndarray,
    detections: list[DetectionBox],
    anchors: TeamColorAnchors,
    margin_threshold: float = 12.0,
    max_conf_to_flip: float = 0.85,
    suppress_ui_zones: bool = False,
    ui_zones: dict[str, tuple[float, float, float, float]] | None = None,
) -> list[DetectionBox]:
    """Return refined detections using team-uniform anchors and optional UI suppression."""
    zones = DEFAULT_UI_ZONES if ui_zones is None else ui_zones
    def_lab = (
        rgb_to_perceptual_lab(anchors.defense_rgb) if anchors.defense_rgb is not None else None
    )
    off_lab = (
        rgb_to_perceptual_lab(anchors.offense_rgb) if anchors.offense_rgb is not None else None
    )

    refined: list[DetectionBox] = []
    for det in detections:
        if suppress_ui_zones:
            in_ui = any(
                x1 <= det.cx <= x2 and y1 <= det.cy <= y2 for x1, y1, x2, y2 in zones.values()
            )
            if in_ui:
                continue

        if (
            det.cls_id in (INFIELDER_CLS, RUNNER_CLS)
            and det.conf < max_conf_to_flip
            and def_lab is not None
            and off_lab is not None
        ):
            torso_rgb = extract_torso_color(image_rgb, det)
            if torso_rgb is not None:
                torso_lab = rgb_to_perceptual_lab(torso_rgb)
                dist_def = float(np.linalg.norm(torso_lab - def_lab))
                dist_off = float(np.linalg.norm(torso_lab - off_lab))
                if det.cls_id == RUNNER_CLS and (dist_off - dist_def) >= margin_threshold:
                    refined.append(det.model_copy(update={"cls_id": INFIELDER_CLS}))
                    continue
                if det.cls_id == INFIELDER_CLS and (dist_def - dist_off) >= margin_threshold:
                    refined.append(det.model_copy(update={"cls_id": RUNNER_CLS}))
                    continue

        refined.append(det.model_copy())

    return refined


def _load_yolo_preds(path: Path) -> list[DetectionBox]:
    if not path.exists():
        return []
    boxes: list[DetectionBox] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 6:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, w, h, conf = (float(parts[i]) for i in range(1, 6))
        boxes.append(
            DetectionBox(
                cls_id=cls_id,
                x1=max(0.0, cx - 0.5 * w),
                y1=max(0.0, cy - 0.5 * h),
                x2=min(1.0, cx + 0.5 * w),
                y2=min(1.0, cy + 0.5 * h),
                conf=conf,
            )
        )
    return boxes


def _format_yolo_pred(box: DetectionBox) -> str:
    return f"{box.cls_id} {box.cx:.6f} {box.cy:.6f} {box.width:.6f} {box.height:.6f} {box.conf:.6f}"


def refine_yolo_prediction_dir(
    image_dir: Path,
    pred_dir: Path,
    out_dir: Path,
    anchor_conf: float = 0.65,
    margin_threshold: float = 12.0,
    max_conf_to_flip: float = 0.85,
    suppress_ui_zones: bool = False,
) -> dict[str, int]:
    """Build clip-level anchors and refine all YOLO prediction ``.txt`` files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    image_map: dict[str, Path] = {}
    for p in sorted(image_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            if p.stem in image_map:
                raise ValueError(
                    f"Duplicate image stem {p.stem!r}: {image_map[p.stem].name} and {p.name}"
                )
            image_map[p.stem] = p
    pred_files = sorted(pred_dir.glob("*.txt"))

    anchors = TeamColorAnchors()
    loaded: dict[str, tuple[Path, list[DetectionBox]]] = {}
    for pred_path in pred_files:
        img_path = image_map.get(pred_path.stem)
        if img_path is None:
            continue
        with Image.open(img_path) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        dets = _load_yolo_preds(pred_path)
        anchors = build_team_anchors(arr, dets, anchor_conf=anchor_conf, existing=anchors)
        loaded[pred_path.name] = (img_path, dets)

    flipped = 0
    suppressed = 0
    total_out = 0
    for pred_name, (img_path, dets) in loaded.items():
        with Image.open(img_path) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        # Keep index alignment to count flips even when UI-zone boxes are suppressed
        unfiltered = refine_detections(
            arr,
            dets,
            anchors=anchors,
            margin_threshold=margin_threshold,
            max_conf_to_flip=max_conf_to_flip,
            suppress_ui_zones=False,
        )
        if suppress_ui_zones:
            kept_pairs = [
                (orig, ref)
                for orig, ref in zip(dets, unfiltered, strict=True)
                if not any(
                    x1 <= ref.cx <= x2 and y1 <= ref.cy <= y2
                    for x1, y1, x2, y2 in DEFAULT_UI_ZONES.values()
                )
            ]
            new_dets = [ref for _, ref in kept_pairs]
            flipped += sum(1 for orig, ref in kept_pairs if orig.cls_id != ref.cls_id)
        else:
            new_dets = unfiltered
            flipped += sum(1 for orig, ref in zip(dets, new_dets, strict=True) if orig.cls_id != ref.cls_id)  # noqa: E501

        suppressed += len(dets) - len(new_dets)
        total_out += len(new_dets)
        lines = [_format_yolo_pred(d) for d in new_dets]
        text = ("\n".join(lines) + "\n") if lines else ""
        (out_dir / pred_name).write_text(text, encoding="utf-8")

    return {
        "files_processed": len(loaded),
        "defense_anchor_samples": anchors.defense_count,
        "offense_anchor_samples": anchors.offense_count,
        "suppressed_ui": suppressed,
        "flipped_roles": flipped,
        "total_predictions_out": total_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Refine runner/infielder predictions via team color."
    )
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--anchor-conf", type=float, default=0.65)
    parser.add_argument("--margin", type=float, default=12.0)
    parser.add_argument("--max-conf-to-flip", type=float, default=0.85)
    parser.add_argument("--suppress-ui-zones", action="store_true")
    args = parser.parse_args(argv)

    stats = refine_yolo_prediction_dir(
        image_dir=args.image_dir,
        pred_dir=args.pred_dir,
        out_dir=args.out_dir,
        anchor_conf=args.anchor_conf,
        margin_threshold=args.margin,
        max_conf_to_flip=args.max_conf_to_flip,
        suppress_ui_zones=args.suppress_ui_zones,
    )
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
