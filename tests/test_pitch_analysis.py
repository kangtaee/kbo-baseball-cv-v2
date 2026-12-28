import numpy as np
import pytest

from kbo_cv.models.role_refiner import BATTER_CLS, CATCHER_CLS, PITCHER_CLS, DetectionBox
from kbo_cv.pitch_analysis.overlay import align_and_blend_clips, render_release_comparison_image
from kbo_cv.pitch_analysis.pitch_view_filter import extract_pitch_segments, is_pitch_view_frame
from kbo_cv.pitch_analysis.pose_release import (
    COCO_KEYPOINTS,
    ReleaseAnalysis,
    detect_release_frame,
    detect_throwing_hand,
    normalize_keypoints,
    select_pitcher_keypoints,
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


def test_detect_release_frame_rejects_fast_follow_through() -> None:
    wrist_path = [
        (120.0, 130.0),
        (135.0, 120.0),
        (145.0, 92.0),
        (152.0, 58.0),  # frame 3: true above-shoulder release
        (125.0, 115.0),
        (40.0, 195.0),  # frame 5: fast below-shoulder follow-through
    ]
    poses = []
    for idx, r_xy in enumerate(wrist_path):
        pose = normalize_keypoints(_make_pose_array(r_xy), frame_index=idx)
        assert pose is not None
        poses.append(pose)

    analysis = detect_release_frame(poses, fps=30.0)
    assert analysis.release_frame_index == 3
    assert analysis.arm_slot_deg > 0.0
    assert analysis.release_y > 1.0

    # Submarine fallback: all wrists well below shoulder (-0.5 torso lengths)
    sub_wrists = [(130.0, 160.0), (145.0, 155.0), (160.0, 150.0)]
    sub_poses = []
    for idx, r_xy in enumerate(sub_wrists):
        pose = normalize_keypoints(_make_pose_array(r_xy), frame_index=idx)
        assert pose is not None
        sub_poses.append(pose)
    sub_analysis = detect_release_frame(sub_poses, fps=30.0, throwing_hand="right")
    assert sub_analysis.throwing_hand == "right"
    assert sub_analysis.release_frame_index in (0, 1, 2)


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


def test_select_pitcher_keypoints_matches_pitcher_box_and_is_immutable() -> None:
    batter_kpts = _make_pose_array((30.0, 40.0))
    pitcher_kpts = _make_pose_array((155.0, 58.0))
    person_boxes = np.array(
        [
            [200.0, 100.0, 260.0, 240.0],  # index 0: batter (should NOT be selected)
            [100.0, 100.0, 180.0, 260.0],  # index 1: pitcher
        ],
        dtype=np.float64,
    )
    keypoints = np.stack([batter_kpts, pitcher_kpts], axis=0)

    selected = select_pitcher_keypoints(
        person_boxes,
        keypoints,
        pitcher_box_xyxy=(104.0, 102.0, 178.0, 255.0),
        min_iou=0.20,
    )
    assert selected is not None
    assert np.allclose(selected, pitcher_kpts)

    selected[0, 0] = 999.0
    assert keypoints[1, 0, 0] != 999.0

    # Below IoU threshold -> None
    assert (
        select_pitcher_keypoints(
            person_boxes,
            keypoints,
            pitcher_box_xyxy=(400.0, 400.0, 450.0, 480.0),
            min_iou=0.20,
        )
        is None
    )

    # Empty inputs -> None
    assert (
        select_pitcher_keypoints(
            np.empty((0, 4), dtype=np.float64),
            np.empty((0, 17, 3), dtype=np.float64),
            pitcher_box_xyxy=(10.0, 10.0, 50.0, 50.0),
        )
        is None
    )

    # Non-finite candidate box skipped
    nan_boxes = np.array([[np.nan, 10.0, 50.0, 50.0]], dtype=np.float64)
    assert (
        select_pitcher_keypoints(
            nan_boxes,
            pitcher_kpts[None, ...],
            pitcher_box_xyxy=(10.0, 10.0, 50.0, 50.0),
        )
        is None
    )

    # Malformed zero-sized arrays must fail shape validation
    with pytest.raises(ValueError, match="person_boxes_xyxy shape"):
        select_pitcher_keypoints(
            np.empty((1, 0), dtype=np.float64),
            np.empty((2, 17, 0), dtype=np.float64),
            pitcher_box_xyxy=(10.0, 10.0, 50.0, 50.0),
        )

    with pytest.raises(ValueError, match="Mismatched counts"):
        select_pitcher_keypoints(
            person_boxes,
            keypoints[:1],
            pitcher_box_xyxy=(100.0, 100.0, 180.0, 260.0),
        )

    with pytest.raises(ValueError, match="Invalid pitcher_box_xyxy"):
        select_pitcher_keypoints(
            person_boxes,
            keypoints,
            pitcher_box_xyxy=(100.0, 100.0, 90.0, 260.0),
        )

    with pytest.raises(ValueError, match="min_iou"):
        select_pitcher_keypoints(
            person_boxes,
            keypoints,
            pitcher_box_xyxy=(100.0, 100.0, 180.0, 260.0),
            min_iou=1.5,
        )


def test_render_release_comparison_image_layout_and_immutability() -> None:
    frame_a = np.full((180, 320, 3), (30, 80, 140), dtype=np.uint8)
    frame_b = np.full((240, 426, 3), (140, 60, 40), dtype=np.uint8)
    blended = np.full((180, 320, 3), (85, 70, 90), dtype=np.uint8)
    orig_a = frame_a.copy()

    rel_a = ReleaseAnalysis(
        throwing_hand="right",
        release_frame_index=12,
        release_time_sec=0.4,
        release_x=0.62,
        release_y=1.45,
        arm_slot_deg=54.2,
        peak_wrist_speed=14.1,
    )
    rel_b = ReleaseAnalysis(
        throwing_hand="right",
        release_frame_index=18,
        release_time_sec=0.6,
        release_x=0.58,
        release_y=1.52,
        arm_slot_deg=57.8,
        peak_wrist_speed=15.0,
    )

    out = render_release_comparison_image(frame_a, rel_a, frame_b, rel_b, blended, panel_width=240)
    assert out.dtype == np.uint8
    assert out.shape == (46 + 135, 3 * 240 + 8, 3)
    assert np.array_equal(frame_a, orig_a)

    with pytest.raises(ValueError, match="panel_width"):
        render_release_comparison_image(frame_a, rel_a, frame_b, rel_b, blended, panel_width=200)

    with pytest.raises(ValueError, match="RGB uint8"):
        render_release_comparison_image(
            frame_a.astype(np.float32), rel_a, frame_b, rel_b, blended, panel_width=240
        )
