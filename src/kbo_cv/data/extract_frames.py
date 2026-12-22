"""Broadcast video frame sampling with perceptual dHash deduplication."""

from __future__ import annotations

import argparse
import math
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from kbo_cv.data.leakage_audit import hamming_distance

_SAFE_GAME_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class FrameRecord(BaseModel):
    """Metadata for a retained deduplicated video frame."""

    filename: str
    frame_index: int
    timestamp_sec: float
    dhash: int
    game_id: str
    stadium: str = "unknown"
    broadcaster: str = "unknown"


class ExtractionManifest(BaseModel):
    """Manifest produced after sampling and deduplicating frames from a video."""

    video_path: str
    game_id: str
    stadium: str
    broadcaster: str
    sampled_count: int
    retained_count: int
    dropped_duplicates: int
    frames: list[FrameRecord] = Field(default_factory=list)


def compute_dhash_from_array(image_rgb: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash directly from an RGB uint8 numpy array."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError(
            f"Expected RGB uint8 array (H, W, 3), got shape={image_rgb.shape}, "
            f"dtype={image_rgb.dtype}"
        )
    if hash_size < 2:
        raise ValueError(f"hash_size must be >= 2, got {hash_size}")

    gray = Image.fromarray(image_rgb, mode="RGB").convert("L").resize(
        (hash_size + 1, hash_size),
        resample=Image.Resampling.BILINEAR,
    )
    pixels = np.asarray(gray, dtype=np.int16)
    diff = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    value = 0
    for bit in diff:
        value = (value << 1) | int(bit)
    return value


def deduplicate_frame_arrays(
    frames: Iterable[tuple[int, float, np.ndarray]],
    min_hamming: int = 6,
    hash_size: int = 8,
) -> tuple[list[tuple[int, float, np.ndarray, int]], int]:
    """Keep visually distinct frames based on minimum dHash Hamming distance.

    Returns ``(retained_items, dropped_count)``.
    """
    retained: list[tuple[int, float, np.ndarray, int]] = []
    seen_hashes: list[int] = []
    dropped = 0

    for frame_idx, ts_sec, img_rgb in frames:
        dhash = compute_dhash_from_array(img_rgb, hash_size=hash_size)
        if any(hamming_distance(dhash, prev) < min_hamming for prev in seen_hashes):
            dropped += 1
            continue
        seen_hashes.append(dhash)
        retained.append((frame_idx, ts_sec, img_rgb.copy(), dhash))

    return retained, dropped


def extract_video_frames(
    video_path: Path,
    out_dir: Path,
    game_id: str,
    stadium: str = "unknown",
    broadcaster: str = "unknown",
    sample_fps: float = 1.0,
    min_hamming: int = 6,
    max_frames: int | None = None,
) -> ExtractionManifest:
    """Sample frames from a broadcast video via OpenCV and save unique PNG frames."""
    if sample_fps <= 0.0:
        raise ValueError(f"sample_fps must be > 0, got {sample_fps}")
    if not _SAFE_GAME_ID_RE.match(game_id) or ".." in game_id:
        raise ValueError(f"Invalid game_id {game_id!r}; use only alphanumerics, '.', '_', '-'.")
    if max_frames is not None and max_frames < 0:
        raise ValueError(f"max_frames must be >= 0, got {max_frames}")

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for video frame extraction. Install with `pip install .[cv]`."
        ) from exc

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    records: list[FrameRecord] = []
    seen_hashes: list[int] = []
    sampled_count = 0
    dropped = 0
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        native_fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 30.0
        stride = max(1, int(round(native_fps / sample_fps)))
        idx = 0
        while True:
            if max_frames is not None and sampled_count >= max_frames:
                break
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                sampled_count += 1
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                dhash = compute_dhash_from_array(frame_rgb)
                if any(hamming_distance(dhash, prev) < min_hamming for prev in seen_hashes):
                    dropped += 1
                else:
                    seen_hashes.append(dhash)
                    ts_sec = idx / native_fps
                    ts_ms = int(round(ts_sec * 1000.0))
                    filename = f"{game_id}_{idx:06d}_{ts_ms:09d}.png"
                    Image.fromarray(frame_rgb, mode="RGB").save(out_dir / filename)
                    records.append(
                        FrameRecord(
                            filename=filename,
                            frame_index=idx,
                            timestamp_sec=round(ts_sec, 4),
                            dhash=dhash,
                            game_id=game_id,
                            stadium=stadium,
                            broadcaster=broadcaster,
                        )
                    )
            idx += 1
    finally:
        cap.release()

    manifest = ExtractionManifest(
        video_path=str(video_path),
        game_id=game_id,
        stadium=stadium,
        broadcaster=broadcaster,
        sampled_count=sampled_count,
        retained_count=len(records),
        dropped_duplicates=dropped,
        frames=records,
    )
    (out_dir / "frames_manifest.json").write_text(
        manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract deduplicated frames from a KBO video.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--game-id", required=True)
    parser.add_argument("--stadium", default="unknown")
    parser.add_argument("--broadcaster", default="unknown")
    parser.add_argument("--sample-fps", type=float, default=1.0)
    parser.add_argument("--min-hamming", type=int, default=6)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args(argv)

    manifest = extract_video_frames(
        video_path=args.video,
        out_dir=args.out_dir,
        game_id=args.game_id,
        stadium=args.stadium,
        broadcaster=args.broadcaster,
        sample_fps=args.sample_fps,
        min_hamming=args.min_hamming,
        max_frames=args.max_frames,
    )
    print(
        f"Sampled={manifest.sampled_count} retained={manifest.retained_count} "
        f"dropped={manifest.dropped_duplicates} out={args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
