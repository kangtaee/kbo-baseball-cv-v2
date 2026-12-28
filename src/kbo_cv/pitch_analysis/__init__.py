"""Downstream pitcher mechanics analysis: pitch-view filtering, pose release, and overlay."""

from kbo_cv.pitch_analysis.overlay import (
    align_and_blend_clips,
    render_release_comparison_image,
    transcode_to_h264,
)
from kbo_cv.pitch_analysis.pitch_view_filter import (
    PitchSegment,
    extract_pitch_segments,
    is_pitch_view_frame,
)
from kbo_cv.pitch_analysis.pose_release import (
    COCO_KEYPOINTS,
    NormalizedPose,
    ReleaseAnalysis,
    detect_release_frame,
    detect_throwing_hand,
    normalize_keypoints,
    select_pitcher_keypoints,
)

__all__ = [
    "COCO_KEYPOINTS",
    "NormalizedPose",
    "PitchSegment",
    "ReleaseAnalysis",
    "align_and_blend_clips",
    "detect_release_frame",
    "detect_throwing_hand",
    "extract_pitch_segments",
    "is_pitch_view_frame",
    "normalize_keypoints",
    "render_release_comparison_image",
    "select_pitcher_keypoints",
    "transcode_to_h264",
]
