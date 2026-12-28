"""Release-aligned Ghost Overlay blending and safe FFmpeg H.264 transcoding."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from kbo_cv.pitch_analysis.pose_release import ReleaseAnalysis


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


def _validate_rgb_uint8(frame: np.ndarray, name: str) -> None:
    if (
        frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or frame.shape[0] == 0
        or frame.shape[1] == 0
    ):
        raise ValueError(
            f"Expected non-empty RGB uint8 array for {name}, "
            f"got shape={frame.shape}, dtype={frame.dtype}"
        )


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _truncate_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    max_width: int,
) -> str:
    if draw.textlength(text, font=font) <= max_width:
        return text
    ellipsis = "..."
    if draw.textlength(ellipsis, font=font) >= max_width:
        return ""
    trimmed = text
    while trimmed and draw.textlength(trimmed + ellipsis, font=font) > max_width:
        trimmed = trimmed[:-1]
    return trimmed + ellipsis


def render_release_comparison_image(
    frame_a: np.ndarray,
    release_a: ReleaseAnalysis,
    frame_b: np.ndarray,
    release_b: ReleaseAnalysis,
    blended_release: np.ndarray,
    panel_width: int = 480,
) -> np.ndarray:
    """Render a 3-panel Pitch A | Ghost Overlay | Pitch B comparison RGB image.

    Pure NumPy/Pillow implementation; does not mutate any input arrays.
    """
    if panel_width < 240:
        raise ValueError(f"panel_width must be >= 240, got {panel_width}")

    _validate_rgb_uint8(frame_a, "frame_a")
    _validate_rgb_uint8(frame_b, "frame_b")
    _validate_rgb_uint8(blended_release, "blended_release")

    panel_h = max(1, round(frame_a.shape[0] * (panel_width / frame_a.shape[1])))
    bar_h = 46
    divider_w = 4
    total_w = 3 * panel_width + 2 * divider_w
    total_h = bar_h + panel_h

    canvas = Image.new("RGB", (total_w, total_h), color=(15, 23, 42))
    canvas_draw = ImageDraw.Draw(canvas)
    title_font = _load_font(15)
    sub_font = _load_font(12)

    dx = release_b.release_x - release_a.release_x
    dy = release_b.release_y - release_a.release_y
    d_arm = release_b.arm_slot_deg - release_a.arm_slot_deg

    panels = [
        (
            frame_a,
            "Pitch A",
            (
                f"rel={release_a.release_frame_index} ({release_a.release_time_sec:.2f}s) | "
                f"{release_a.throwing_hand} | arm={release_a.arm_slot_deg:.1f} deg"
            ),
            (56, 189, 248),
        ),
        (
            blended_release,
            "Ghost Overlay (50/50)",
            f"dX={dx:+.2f} | dY={dy:+.2f} | dArm={d_arm:+.1f} deg",
            (250, 204, 21),
        ),
        (
            frame_b,
            "Pitch B",
            (
                f"rel={release_b.release_frame_index} ({release_b.release_time_sec:.2f}s) | "
                f"{release_b.throwing_hand} | arm={release_b.arm_slot_deg:.1f} deg"
            ),
            (52, 211, 153),
        ),
    ]

    max_text_w = panel_width - 20
    for idx, (frame, title, subtitle, accent) in enumerate(panels):
        x0 = idx * (panel_width + divider_w)
        resized = Image.fromarray(frame, mode="RGB").resize(
            (panel_width, panel_h), resample=Image.Resampling.BILINEAR
        )
        canvas.paste(resized, (x0, bar_h))

        header = Image.new("RGB", (panel_width, bar_h), color=(15, 23, 42))
        hdraw = ImageDraw.Draw(header)
        hdraw.rectangle([0, bar_h - 3, panel_width - 1, bar_h - 1], fill=accent)
        safe_title = _truncate_text(hdraw, title, title_font, max_text_w)
        safe_sub = _truncate_text(hdraw, subtitle, sub_font, max_text_w)
        hdraw.text((10, 6), safe_title, fill=accent, font=title_font)
        hdraw.text((10, 25), safe_sub, fill=(226, 232, 240), font=sub_font)
        canvas.paste(header, (x0, 0))

        if idx < 2:
            div_x = x0 + panel_width
            canvas_draw.rectangle([div_x, 0, div_x + divider_w - 1, total_h - 1], fill=(51, 65, 85))

    return np.asarray(canvas, dtype=np.uint8)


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
