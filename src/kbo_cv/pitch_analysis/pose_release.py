"""Scale/translation-invariant 2D pitcher pose normalization & release detection."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel

COCO_KEYPOINTS: dict[str, int] = {
    "l_shoulder": 5,
    "r_shoulder": 6,
    "l_elbow": 7,
    "r_elbow": 8,
    "l_wrist": 9,
    "r_wrist": 10,
    "l_hip": 11,
    "r_hip": 12,
}

_REQUIRED_INDICES = tuple(COCO_KEYPOINTS.values())


class NormalizedPose(BaseModel):
    """Upper-body keypoints normalized to hip-midpoint origin and torso length=1.0."""

    frame_index: int
    points: dict[str, tuple[float, float]]
    scale_px: float

    model_config = {"frozen": True}


class ReleaseAnalysis(BaseModel):
    """Estimated pitcher ball-release frame and mechanics summary."""

    throwing_hand: Literal["right", "left"]
    release_frame_index: int
    release_time_sec: float
    release_x: float
    release_y: float
    arm_slot_deg: float
    peak_wrist_speed: float


def normalize_keypoints(
    keypoints_xyc: np.ndarray,
    frame_index: int = 0,
    min_conf: float = 0.30,
) -> NormalizedPose | None:
    """Normalize COCO-17 ``(17, 3)`` keypoints ``(x, y, conf)`` to hip-centered coords.

    Image ``y`` increases downward, so normalized ``y`` is flipped to increase upward
    (higher release point => larger ``release_y``).
    """
    arr = np.asarray(keypoints_xyc, dtype=np.float64)
    if arr.shape != (17, 3):
        raise ValueError(f"Expected keypoints shape (17, 3), got {arr.shape}")

    if not np.isfinite(arr[list(_REQUIRED_INDICES), :3]).all():
        return None
    for idx in _REQUIRED_INDICES:
        if arr[idx, 2] < min_conf:
            return None

    l_hip = arr[COCO_KEYPOINTS["l_hip"], :2]
    r_hip = arr[COCO_KEYPOINTS["r_hip"], :2]
    l_sh = arr[COCO_KEYPOINTS["l_shoulder"], :2]
    r_sh = arr[COCO_KEYPOINTS["r_shoulder"], :2]

    hip_mid = 0.5 * (l_hip + r_hip)
    sh_mid = 0.5 * (l_sh + r_sh)
    torso_len = float(np.linalg.norm(sh_mid - hip_mid))
    if not (math.isfinite(torso_len) and torso_len >= 1e-3):
        return None

    points: dict[str, tuple[float, float]] = {}
    for name, idx in COCO_KEYPOINTS.items():
        dx = float((arr[idx, 0] - hip_mid[0]) / torso_len)
        dy = float(-(arr[idx, 1] - hip_mid[1]) / torso_len)
        points[name] = (dx, dy)

    return NormalizedPose(frame_index=frame_index, points=points, scale_px=round(torso_len, 4))


def _hand_activity_score(poses: list[NormalizedPose], prefix: str) -> float:
    wrist_key = f"{prefix}_wrist"
    path_len = 0.0
    max_y = -1e9
    for prev, curr in zip(poses, poses[1:], strict=False):
        wx0, wy0 = prev.points[wrist_key]
        wx1, wy1 = curr.points[wrist_key]
        path_len += math.hypot(wx1 - wx0, wy1 - wy0)
        max_y = max(max_y, wy1)
    if len(poses) == 1:
        max_y = poses[0].points[wrist_key][1]
    return path_len + 0.5 * max_y


def detect_throwing_hand(poses: list[NormalizedPose]) -> Literal["right", "left"]:
    """Infer pitcher handedness from wrist travel distance and peak elevation."""
    if not poses:
        raise ValueError("poses must not be empty")
    right_score = _hand_activity_score(poses, "r")
    left_score = _hand_activity_score(poses, "l")
    return "right" if right_score >= left_score else "left"


def detect_release_frame(
    poses: list[NormalizedPose],
    fps: float = 30.0,
    throwing_hand: Literal["right", "left"] | None = None,
) -> ReleaseAnalysis:
    """Estimate release frame using throwing-wrist speed, arm extension, and elevation."""
    if not poses:
        raise ValueError("poses must not be empty")
    if fps <= 0.0:
        raise ValueError(f"fps must be > 0, got {fps}")

    if throwing_hand not in (None, "right", "left"):
        raise ValueError(f"Invalid throwing_hand: {throwing_hand!r}")
    hand = detect_throwing_hand(poses) if throwing_hand is None else throwing_hand
    prefix = "r" if hand == "right" else "l"
    sh_key = f"{prefix}_shoulder"
    wr_key = f"{prefix}_wrist"

    best_score = -1e9
    best_idx = 0
    best_speed = 0.0

    for i, pose in enumerate(poses):
        wx, wy = pose.points[wr_key]
        sx, sy = pose.points[sh_key]
        extension = math.hypot(wx - sx, wy - sy)

        if i == 0:
            speed = 0.0
        else:
            prev_wx, prev_wy = poses[i - 1].points[wr_key]
            dt = max(1, pose.frame_index - poses[i - 1].frame_index) / fps
            speed = math.hypot(wx - prev_wx, wy - prev_wy) / dt

        # Combined heuristic: high wrist speed + above-shoulder elevation + full arm extension
        elevation_bonus = max(0.0, wy - sy)
        score = speed + 2.5 * elevation_bonus + 1.5 * extension
        if score > best_score:
            best_score = score
            best_idx = i
            best_speed = speed

    rel_pose = poses[best_idx]
    wx, wy = rel_pose.points[wr_key]
    sx, sy = rel_pose.points[sh_key]
    arm_slot_deg = math.degrees(math.atan2(wy - sy, abs(wx - sx) + 1e-6))

    return ReleaseAnalysis(
        throwing_hand=hand,
        release_frame_index=rel_pose.frame_index,
        release_time_sec=round(rel_pose.frame_index / fps, 4),
        release_x=round(wx, 4),
        release_y=round(wy, 4),
        arm_slot_deg=round(arm_slot_deg, 2),
        peak_wrist_speed=round(best_speed, 4),
    )
