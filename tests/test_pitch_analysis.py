import numpy as np
import pytest

from kbo_cv.models.role_refiner import BATTER_CLS, CATCHER_CLS, PITCHER_CLS, DetectionBox
from kbo_cv.pitch_analysis.overlay import align_and_blend_clips
from kbo_cv.pitch_analysis.pitch_view_filter import extract_pitch_segments, is_pitch_view_frame
from kbo_cv.pitch_analysis.pose_release import (
    COCO_KEYPOINTS,
    detect_release_frame,
    detect_throwing_hand,
    normalize_keypoints,
)


def _make_pose_array(
    r_wrist_xy: tuple[float, float],
    l_wrist_xy: tuple[float, float] = (80.0, 120.0),
    scale: float = 1.0,
    offset: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    arr = np.zeros((17, 3), dtype=np.float64)
    arr[:, 2] = 0.95
    base = {
        "l_hip": (90.0, 150.0),
        "r_hip": (110.0, 150.0),
        "l_shoulder": (88.0, 100.0),
        "r_shoulder": (112.0, 100.0),
        "l_elbow": (82.0, 120.0),
        "r_elbow": (122.0, 110.0),
        "l_wrist": l_wrist_xy,
        "r_wrist": r_wrist_xy,
    }
    for name, (x, y) in base.items():
        arr[COCO_KEYPOINTS[name], 0] = x * scale + offset[0]
        arr[COCO_KEYPOINTS[name], 1] = y * scale + offset[1]
    return arr


def test_is_pitch_view_frame_and_segment_bridging() -> None:
    pitch_dets = [
        DetectionBox(cls_id=PITCHER_CLS, x1=0.35, y1=0.30, x2=0.47, y2=0.75, conf=0.90),
        DetectionBox(cls_id=CATCHER_CLS, x1=0.60, y1=0.35, x2=0.70, y2=0.65, conf=0.85),
        DetectionBox(cls_id=BATTER_CLS, x1=0.66, y1=0.30, x2=0.75, y2=0.68, conf=0.88),
    ]
    assert is_pitch_view_frame(pitch_dets) is True
    assert is_pitch_view_frame(pitch_dets[:2]) is False

    # 30 fps, short gap of 3 False frames gets bridged; trailing tiny run dropped
    flags = [True] * 25 + [False] * 3 + [True] * 30 + [False] * 10 + [True] * 5
    segs = extract_pitch_segments(flags, fps=30.0, min_duration_sec=1.5, max_gap_frames=5)
    assert len(segs) == 1
    assert segs[0].start_frame == 0
    assert segs[0].end_frame == 57


def test_normalize_keypoints_is_zoom_and_translation_invariant() -> None:
    p1 = normalize_keypoints(_make_pose_array((130.0, 60.0), scale=1.0, offset=(0.0, 0.0)))
    p2 = normalize_keypoints(_make_pose_array((130.0, 60.0), scale=2.5, offset=(400.0, 120.0)))
    assert p1 is not None and p2 is not None
    assert p1.points["r_wrist"][0] == pytest.approx(p2.points["r_wrist"][0], abs=1e-6)
    assert p1.points["r_wrist"][1] == pytest.approx(p2.points["r_wrist"][1], abs=1e-6)
    assert p1.points["r_wrist"][1] > p1.points["r_shoulder"][1]

    bad_kpts = _make_pose_array((130.0, 60.0))
    bad_kpts[COCO_KEYPOINTS["r_wrist"], 0] = float("nan")
    assert normalize_keypoints(bad_kpts) is None


def test_detect_throwing_hand_and_release_frame() -> None:
    wrist_path = [
        (120.0, 130.0),
        (135.0, 120.0),
        (148.0, 95.0),
        (158.0, 52.0),  # peak speed + elevation -> release (frame 3)
        (145.0, 80.0),
        (125.0, 115.0),
    ]
    poses = []
    for idx, r_xy in enumerate(wrist_path):
        pose = normalize_keypoints(_make_pose_array(r_xy), frame_index=idx)
        assert pose is not None
        poses.append(pose)

    assert detect_throwing_hand(poses) == "right"
    analysis = detect_release_frame(poses, fps=30.0)
    assert analysis.release_frame_index == 3
    assert analysis.arm_slot_deg > 30.0


def test_align_and_blend_clips_resizes_and_is_immutable() -> None:
    clip_a = [np.full((60, 80, 3), 200, dtype=np.uint8) for _ in range(10)]
    clip_b = [np.full((40, 50, 3), 100, dtype=np.uint8) for _ in range(12)]
    orig_a = clip_a[5].copy()

    blended = align_and_blend_clips(
        clip_a,
        release_idx_a=5,
        clip_b=clip_b,
        release_idx_b=7,
        alpha=0.5,
        window_before=2,
        window_after=2,
    )
    assert len(blended) == 5
    assert blended[0].shape == (60, 80, 3)
    assert int(blended[2][30, 40, 0]) == 150
    assert np.array_equal(clip_a[5], orig_a)
