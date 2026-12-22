"""Release-aligned Ghost Overlay blending and safe FFmpeg H.264 transcoding."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def align_and_blend_clips(
    clip_a: list[np.ndarray],
    release_idx_a: int,
    clip_b: list[np.ndarray],
    release_idx_b: int,
    alpha: float = 0.5,
    window_before: int = 15,
    window_after: int = 10,
) -> list[np.ndarray]:
    """Align two RGB frame lists at their release frames and alpha-blend them."""
    if not clip_a or not clip_b:
        raise ValueError("Both clip_a and clip_b must be non-empty.")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if window_before < 0 or window_after < 0:
        raise ValueError("window_before and window_after must be >= 0")

    if not (0 <= release_idx_a < len(clip_a) and 0 <= release_idx_b < len(clip_b)):
        raise ValueError("release_idx_a and release_idx_b must be within clip bounds.")

    for label, clip in (("clip_a", clip_a), ("clip_b", clip_b)):
        for frame in clip:
            if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
                raise ValueError(
                    f"Expected RGB uint8 frames in {label}, got shape={frame.shape}, "
                    f"dtype={frame.dtype}"
                )

    target_h, target_w = clip_a[0].shape[:2]
    blended: list[np.ndarray] = []

    for offset in range(-window_before, window_after + 1):
        idx_a = release_idx_a + offset
        idx_b = release_idx_b + offset
        if not (0 <= idx_a < len(clip_a) and 0 <= idx_b < len(clip_b)):
            continue

        frame_a = clip_a[idx_a]
        frame_b = clip_b[idx_b]
        if frame_a.shape[:2] != (target_h, target_w):
            frame_a = np.asarray(
                Image.fromarray(frame_a, mode="RGB").resize(
                    (target_w, target_h), resample=Image.Resampling.BILINEAR
                ),
                dtype=np.uint8,
            )
        if frame_b.shape[:2] != (target_h, target_w):
            frame_b = np.asarray(
                Image.fromarray(frame_b, mode="RGB").resize(
                    (target_w, target_h), resample=Image.Resampling.BILINEAR
                ),
                dtype=np.uint8,
            )

        mixed = frame_a.astype(np.float32) * (1.0 - alpha) + frame_b.astype(np.float32) * alpha
        blended.append(np.clip(mixed, 0.0, 255.0).astype(np.uint8))

    return blended


def transcode_to_h264(
    input_path: Path,
    output_path: Path,
    timeout_sec: float = 300.0,
) -> Path:
    """Transcode a video to browser-compatible H.264 MP4 with ``faststart``.

    Uses an explicit argv list, ``shell=False``, restricted file-only protocols,
    and an explicit timeout to prevent command injection, SSRF, and worker stalls.
    """
    resolved_in = input_path.resolve()
    resolved_out = output_path.resolve()
    if not resolved_in.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")
    if resolved_in == resolved_out:
        raise ValueError("input_path and output_path must be different files.")
    if resolved_in.name.startswith("-") or resolved_out.name.startswith("-"):
        raise ValueError("Video filenames must not start with '-'.")
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary not found on PATH; cannot transcode to H.264.")

    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-protocol_whitelist",
        "file",
        "-i",
        str(resolved_in),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(resolved_out),
    ]
    subprocess.run(
        cmd,
        check=True,
        shell=False,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    return resolved_out
