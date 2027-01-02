"""Verified studio demo metadata and benchmark snapshots for API endpoints."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from kbo_cv.app.schemas import (
    AblationEntry,
    BenchmarkEntry,
    DataHygieneSummary,
    OpsBenchmarksResponse,
    PitchClipRelease,
    PitchClipSegment,
    PitchClipSummary,
    PitchDeltas,
    PitchDemoMedia,
    PitchDemoResponse,
)

logger = logging.getLogger(__name__)

ALLOWED_PITCH_DEMO_FILES: frozenset[str] = frozenset(
    {
        "pitch_ghost_release_comparison.png",
        "pitch_clip_a.mp4",
        "pitch_clip_b.mp4",
        "pitch_ghost_overlay.mp4",
    }
)

_FALLBACK_PITCH_SUMMARY: dict[str, object] = {
    "detector_model": "exp3_yolov8m_ui_mask",
    "pose_model": "yolo11m-pose.pt",
    "source_video": {
        "width": 854,
        "height": 480,
        "fps": 30.0,
        "duration_sec": 220.4,
        "total_frames": 6612,
    },
    "total_pitch_segments_found": 7,
    "background_mse": 193.89,
    "clip_a": {
        "segment": {
            "start_frame": 990,
            "end_frame": 1057,
            "start_sec": 33.0,
            "end_sec": 35.267,
            "duration_sec": 2.267,
        },
        "valid_pose_frames": 61,
        "total_frames": 68,
        "release": {
            "throwing_hand": "right",
            "release_frame_index": 44,
            "release_time_sec": 1.4667,
            "release_x": 0.82,
            "release_y": 1.9915,
            "arm_slot_deg": 48.66,
            "peak_wrist_speed": 23.4804,
        },
    },
    "clip_b": {
        "segment": {
            "start_frame": 1686,
            "end_frame": 1771,
            "start_sec": 56.2,
            "end_sec": 59.067,
            "duration_sec": 2.867,
        },
        "valid_pose_frames": 71,
        "total_frames": 86,
        "release": {
            "throwing_hand": "right",
            "release_frame_index": 43,
            "release_time_sec": 1.4333,
            "release_x": 1.0457,
            "release_y": 2.0535,
            "arm_slot_deg": 43.46,
            "peak_wrist_speed": 26.4244,
        },
    },
    "deltas_b_minus_a": {
        "delta_release_x": 0.2257,
        "delta_release_y": 0.062,
        "delta_arm_slot_deg": -5.2,
        "delta_peak_wrist_speed": 2.944,
    },
}


def resolve_pitch_demo_media_path(
    filename: str,
    pitch_demo_dir: Path,
    docs_assets_dir: Path,
) -> Path | None:
    """Resolve an allowlisted pitch demo media filename safely within approved directories."""
    if filename not in ALLOWED_PITCH_DEMO_FILES:
        return None

    search_roots = [pitch_demo_dir]
    if filename == "pitch_ghost_release_comparison.png":
        search_roots.append(docs_assets_dir)

    for root in search_roots:
        resolved_root = root.resolve()
        candidate = (resolved_root / filename).resolve()
        if candidate.is_relative_to(resolved_root) and candidate.is_file():
            return candidate
    return None


def _load_pitch_summary_dict(pitch_demo_dir: Path) -> dict[str, object]:
    for candidate in (
        pitch_demo_dir / "pitch_release_summary.json",
        pitch_demo_dir.parent / "pitch_release_summary.json",
    ):
        if candidate.is_file():
            try:
                loaded = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and "clip_a" in loaded and "clip_b" in loaded:
                    return loaded
            except (OSError, ValueError) as exc:
                logger.warning("Failed to parse %s: %s", candidate, exc)
    return _FALLBACK_PITCH_SUMMARY


def build_pitch_demo_response(
    pitch_demo_dir: Path,
    docs_assets_dir: Path,
) -> PitchDemoResponse:
    """Build the verified KBO Pitch Biomechanics Lab payload with live media availability."""
    raw = _load_pitch_summary_dict(pitch_demo_dir)
    src = raw.get("source_video", {})
    if not isinstance(src, dict):
        src = {}
    clip_a_raw = raw["clip_a"]
    clip_b_raw = raw["clip_b"]
    deltas_raw = raw["deltas_b_minus_a"]
    if not (
        isinstance(clip_a_raw, dict)
        and isinstance(clip_b_raw, dict)
        and isinstance(deltas_raw, dict)
    ):
        raw = _FALLBACK_PITCH_SUMMARY
        src = raw["source_video"]  # type: ignore[assignment]
        clip_a_raw = raw["clip_a"]  # type: ignore[assignment]
        clip_b_raw = raw["clip_b"]  # type: ignore[assignment]
        deltas_raw = raw["deltas_b_minus_a"]  # type: ignore[assignment]

    def _media_url(name: str) -> str | None:
        found = resolve_pitch_demo_media_path(name, pitch_demo_dir, docs_assets_dir)
        return f"/api/pitch/demo/media/{name}" if found is not None else None

    return PitchDemoResponse(
        source_title="두산 곽빈(#47) 10K 무실점 피칭 모먼트 | 한화 vs 두산 (8.11)",
        source_channel="KBO 공식 채널 (@KBO1982)",
        source_url="https://www.youtube.com/watch?v=p55O9v1xKRI",
        video_width=int(src.get("width", 854)),
        video_height=int(src.get("height", 480)),
        video_fps=float(src.get("fps", 30.0)),
        video_duration_sec=float(src.get("duration_sec", 220.4)),
        total_frames=int(src.get("total_frames", 6612)),
        detector_model=str(raw.get("detector_model", "exp3_yolov8m_ui_mask")),
        pose_model=str(raw.get("pose_model", "yolo11m-pose.pt")),
        total_pitch_segments_found=int(raw.get("total_pitch_segments_found", 7)),
        background_mse=float(raw.get("background_mse", 193.89)),
        clip_a=PitchClipSummary(
            label="Pitch A · Seg 00",
            matchup="vs 3. 문현빈 (33.0–35.3s)",
            segment=PitchClipSegment(**clip_a_raw["segment"]),
            valid_pose_frames=int(clip_a_raw["valid_pose_frames"]),
            total_frames=int(clip_a_raw["total_frames"]),
            release=PitchClipRelease(**clip_a_raw["release"]),
        ),
        clip_b=PitchClipSummary(
            label="Pitch B · Seg 01",
            matchup="vs 4. 강백호 (56.2–59.1s)",
            segment=PitchClipSegment(**clip_b_raw["segment"]),
            valid_pose_frames=int(clip_b_raw["valid_pose_frames"]),
            total_frames=int(clip_b_raw["total_frames"]),
            release=PitchClipRelease(**clip_b_raw["release"]),
        ),
        deltas_b_minus_a=PitchDeltas(**deltas_raw),
        media=PitchDemoMedia(
            comparison_png_url=_media_url("pitch_ghost_release_comparison.png"),
            clip_a_url=_media_url("pitch_clip_a.mp4"),
            clip_b_url=_media_url("pitch_clip_b.mp4"),
            ghost_overlay_url=_media_url("pitch_ghost_overlay.mp4"),
        ),
    )


def build_ops_benchmarks_response() -> OpsBenchmarksResponse:
    """Return verified DS_V2/test ablation metrics, T4 benchmarks, and hygiene audit."""
    return OpsBenchmarksResponse(
        dataset_hygiene=DataHygieneSummary(
            total_images=337,
            train_images=234,
            val_images=54,
            test_images=49,
            atomic_groups=264,
            v1_leaked_frames=59,
            v1_leakage_pct=17.5,
            v2_leaked_frames=0,
            v2_leakage_pct=0.0,
            invalid_labels_removed=1,
            collisions_resolved=68,
        ),
        ablation=[
            AblationEntry(
                experiment="exp1_yolov8m_clean",
                description="YOLOv8m · 클린 Group Split",
                map50=0.7694,
                mean_precision=0.7426,
                mean_recall=0.8200,
                cls_err=26,
                bg_fp=12,
                ui_bg_fp=2,
                missed_fn=25,
            ),
            AblationEntry(
                experiment="exp2_yolov8m_netting",
                description="+ 그물망 · 모션블러 증강",
                map50=0.8113,
                mean_precision=0.7718,
                mean_recall=0.8059,
                cls_err=26,
                bg_fp=7,
                ui_bg_fp=0,
                missed_fn=27,
            ),
            AblationEntry(
                experiment="exp3_yolov8m_ui_mask",
                description="+ 중계 UI 마스크 증강",
                map50=0.7940,
                mean_precision=0.8040,
                mean_recall=0.8126,
                cls_err=24,
                bg_fp=7,
                ui_bg_fp=0,
                missed_fn=25,
            ),
            AblationEntry(
                experiment="exp4_yolo11m",
                description="YOLO11m (20.0M params)",
                map50=0.7391,
                mean_precision=0.7461,
                mean_recall=0.7805,
                cls_err=31,
                bg_fp=4,
                ui_bg_fp=0,
                missed_fn=30,
            ),
            AblationEntry(
                experiment="exp5_rtdetr_l",
                description="RT-DETR-L (NMS-free Transformer)",
                map50=0.8499,
                mean_precision=0.7157,
                mean_recall=0.8870,
                cls_err=31,
                bg_fp=13,
                ui_bg_fp=6,
                missed_fn=17,
            ),
        ],
        benchmarks=[
            BenchmarkEntry(
                model_name="exp3_yolov8m_ui_mask",
                runtime="TensorRT",
                precision="FP16",
                device="Tesla T4",
                mean_ms=8.38,
                p50_ms=8.00,
                p95_ms=11.68,
                fps=119.4,
            ),
            BenchmarkEntry(
                model_name="exp3_yolov8m_ui_mask",
                runtime="PyTorch",
                precision="FP32",
                device="Tesla T4",
                mean_ms=24.79,
                p50_ms=24.80,
                p95_ms=25.29,
                fps=40.3,
            ),
            BenchmarkEntry(
                model_name="exp3_yolov8m_ui_mask",
                runtime="ONNX Runtime",
                precision="FP32",
                device="GPU (CUDA)",
                mean_ms=25.35,
                p50_ms=25.30,
                p95_ms=25.77,
                fps=39.5,
            ),
            BenchmarkEntry(
                model_name="exp4_yolo11m",
                runtime="PyTorch",
                precision="FP32",
                device="Tesla T4",
                mean_ms=25.71,
                p50_ms=25.69,
                p95_ms=26.10,
                fps=38.9,
            ),
            BenchmarkEntry(
                model_name="exp5_rtdetr_l",
                runtime="PyTorch",
                precision="FP32",
                device="Tesla T4",
                mean_ms=43.03,
                p50_ms=42.64,
                p95_ms=46.38,
                fps=23.2,
            ),
            BenchmarkEntry(
                model_name="exp3_yolov8m_ui_mask",
                runtime="ONNX Runtime",
                precision="FP32",
                device="CPU",
                mean_ms=939.32,
                p50_ms=790.08,
                p95_ms=1359.59,
                fps=1.1,
            ),
        ],
    )
