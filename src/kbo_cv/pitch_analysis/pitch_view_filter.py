"""Center-field broadcast pitch-view detector and contiguous clip segmenter."""

from __future__ import annotations

from pydantic import BaseModel

from kbo_cv.models.role_refiner import BATTER_CLS, CATCHER_CLS, PITCHER_CLS, DetectionBox


class PitchSegment(BaseModel):
    """A contiguous broadcast pitch-view clip segment."""

    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    duration_sec: float


def is_pitch_view_frame(
    detections: list[DetectionBox],
    min_conf: float = 0.35,
) -> bool:
    """Return True when detections match a center-field KBO pitch broadcast shot.

    Requires confident ``pitcher``, ``catcher``, and ``batter`` detections where
    the pitcher appears foreground/center relative to the catcher/batter cluster.
    """
    best_by_cls: dict[int, DetectionBox] = {}
    for det in detections:
        if det.conf < min_conf:
            continue
        if det.cls_id in (PITCHER_CLS, CATCHER_CLS, BATTER_CLS):
            prev = best_by_cls.get(det.cls_id)
            if prev is None or det.conf > prev.conf:
                best_by_cls[det.cls_id] = det

    if len(best_by_cls) < 3:
        return False

    pitcher = best_by_cls[PITCHER_CLS]
    catcher = best_by_cls[CATCHER_CLS]
    batter = best_by_cls[BATTER_CLS]

    # Batter and catcher should be reasonably close horizontally at home plate
    if abs(catcher.cx - batter.cx) > 0.35:
        return False

    # In center-field broadcast view, pitcher height is prominent and separated from plate
    plate_cx = 0.5 * (catcher.cx + batter.cx)
    if abs(pitcher.cx - plate_cx) < 0.04:
        return False

    return pitcher.height >= 0.12


def extract_pitch_segments(
    frame_flags: list[bool],
    fps: float,
    min_duration_sec: float = 1.5,
    max_gap_frames: int = 5,
) -> list[PitchSegment]:
    """Group boolean pitch-view frame flags into segments, bridging short gaps."""
    if fps <= 0.0:
        raise ValueError(f"fps must be > 0, got {fps}")
    if not frame_flags:
        return []

    # Copy flags and bridge short False runs surrounded by True frames
    bridged = list(frame_flags)
    n = len(bridged)
    idx = 0
    while idx < n:
        if bridged[idx]:
            idx += 1
            continue
        gap_start = idx
        while idx < n and not bridged[idx]:
            idx += 1
        gap_len = idx - gap_start
        if gap_start > 0 and idx < n and gap_len <= max_gap_frames:
            for j in range(gap_start, idx):
                bridged[j] = True

    segments: list[PitchSegment] = []
    start: int | None = None
    for i, flag in enumerate(bridged):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            end = i - 1
            dur = (end - start + 1) / fps
            if dur >= min_duration_sec:
                segments.append(
                    PitchSegment(
                        start_frame=start,
                        end_frame=end,
                        start_sec=round(start / fps, 3),
                        end_sec=round((end + 1) / fps, 3),
                        duration_sec=round(dur, 3),
                    )
                )
            start = None

    if start is not None:
        end = n - 1
        dur = (end - start + 1) / fps
        if dur >= min_duration_sec:
            segments.append(
                PitchSegment(
                    start_frame=start,
                    end_frame=end,
                    start_sec=round(start / fps, 3),
                    end_sec=round((end + 1) / fps, 3),
                    duration_sec=round(dur, 3),
                )
            )

    return segments
