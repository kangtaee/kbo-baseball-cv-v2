"""Dataset preparation, leakage auditing, group splitting, and augmentations."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ActiveLearningSelection": ("kbo_cv.data.active_learning", "ActiveLearningSelection"),
    "AutoLabelStats": ("kbo_cv.data.auto_label", "AutoLabelStats"),
    "BroadcastUIMaskTransform": ("kbo_cv.data.augmentations", "BroadcastUIMaskTransform"),
    "DirectionalMotionBlurTransform": (
        "kbo_cv.data.augmentations",
        "DirectionalMotionBlurTransform",
    ),
    "ExtractionManifest": ("kbo_cv.data.extract_frames", "ExtractionManifest"),
    "FrameRecord": ("kbo_cv.data.extract_frames", "FrameRecord"),
    "LabelAuditReport": ("kbo_cv.data.clean_labels", "LabelAuditReport"),
    "LabelIssue": ("kbo_cv.data.clean_labels", "LabelIssue"),
    "LeakagePair": ("kbo_cv.data.leakage_audit", "LeakagePair"),
    "LeakageReport": ("kbo_cv.data.leakage_audit", "LeakageReport"),
    "PoolResult": ("kbo_cv.data.clean_labels", "PoolResult"),
    "RawDetection": ("kbo_cv.data.auto_label", "RawDetection"),
    "SampleUncertainty": ("kbo_cv.data.active_learning", "SampleUncertainty"),
    "SyntheticNettingTransform": ("kbo_cv.data.augmentations", "SyntheticNettingTransform"),
    "assign_groups": ("kbo_cv.data.group_split", "assign_groups"),
    "audit_and_clean_labels": ("kbo_cv.data.clean_labels", "audit_and_clean_labels"),
    "audit_split_leakage": ("kbo_cv.data.leakage_audit", "audit_split_leakage"),
    "compute_dhash": ("kbo_cv.data.leakage_audit", "compute_dhash"),
    "compute_dhash_from_array": ("kbo_cv.data.extract_frames", "compute_dhash_from_array"),
    "deduplicate_frame_arrays": ("kbo_cv.data.extract_frames", "deduplicate_frame_arrays"),
    "filter_ui_zone_detections": ("kbo_cv.data.auto_label", "filter_ui_zone_detections"),
    "hamming_distance": ("kbo_cv.data.leakage_audit", "hamming_distance"),
    "materialize_split": ("kbo_cv.data.group_split", "materialize_split"),
    "nms_detections": ("kbo_cv.data.auto_label", "nms_detections"),
    "parse_frame_timestamp": ("kbo_cv.data.leakage_audit", "parse_frame_timestamp"),
    "pool_split_dataset": ("kbo_cv.data.clean_labels", "pool_split_dataset"),
    "run_auto_labeling": ("kbo_cv.data.auto_label", "run_auto_labeling"),
    "score_image_uncertainty": ("kbo_cv.data.active_learning", "score_image_uncertainty"),
    "select_active_learning_batch": (
        "kbo_cv.data.active_learning",
        "select_active_learning_batch",
    ),
    "split_groups": ("kbo_cv.data.group_split", "split_groups"),
    "verify_no_group_overlap": ("kbo_cv.data.group_split", "verify_no_group_overlap"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
