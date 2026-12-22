"""Model training, TIDE-style evaluation, role refinement, and benchmarking."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "AugmentationConfig": ("kbo_cv.models.train", "AugmentationConfig"),
    "BenchmarkResult": ("kbo_cv.models.export_bench", "BenchmarkResult"),
    "BenchmarkSuiteReport": ("kbo_cv.models.export_bench", "BenchmarkSuiteReport"),
    "ClassMetrics": ("kbo_cv.models.evaluate", "ClassMetrics"),
    "DetectionBox": ("kbo_cv.models.role_refiner", "DetectionBox"),
    "ErrorBreakdown": ("kbo_cv.models.evaluate", "ErrorBreakdown"),
    "EvaluationReport": ("kbo_cv.models.evaluate", "EvaluationReport"),
    "TeamColorAnchors": ("kbo_cv.models.role_refiner", "TeamColorAnchors"),
    "TrainConfig": ("kbo_cv.models.train", "TrainConfig"),
    "benchmark_callable": ("kbo_cv.models.export_bench", "benchmark_callable"),
    "benchmark_onnx_runtime": ("kbo_cv.models.export_bench", "benchmark_onnx_runtime"),
    "build_team_anchors": ("kbo_cv.models.role_refiner", "build_team_anchors"),
    "compute_ap_all_point": ("kbo_cv.models.evaluate", "compute_ap_all_point"),
    "evaluate_yolo_predictions": ("kbo_cv.models.evaluate", "evaluate_yolo_predictions"),
    "export_ultralytics_model": ("kbo_cv.models.export_bench", "export_ultralytics_model"),
    "extract_torso_color": ("kbo_cv.models.role_refiner", "extract_torso_color"),
    "prepare_augmented_train_split": ("kbo_cv.models.train", "prepare_augmented_train_split"),
    "refine_detections": ("kbo_cv.models.role_refiner", "refine_detections"),
    "refine_yolo_prediction_dir": ("kbo_cv.models.role_refiner", "refine_yolo_prediction_dir"),
    "rgb_to_perceptual_lab": ("kbo_cv.models.role_refiner", "rgb_to_perceptual_lab"),
    "run_training": ("kbo_cv.models.train", "run_training"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
