"""Export helpers and latency/FPS benchmark runner for PyTorch, ONNX, and TensorRT."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field


class BenchmarkResult(BaseModel):
    """Single runtime/precision latency and throughput measurement."""

    model_name: str
    runtime: str
    precision: str
    device: str
    imgsz: int
    batch_size: int
    warmup_runs: int
    timed_runs: int
    latency_ms_mean: float
    latency_ms_p50: float
    latency_ms_p95: float
    fps: float
    map50: float | None = None


class BenchmarkSuiteReport(BaseModel):
    """Collection of benchmark results exportable to JSON and Markdown."""

    results: list[BenchmarkResult] = Field(default_factory=list)

    def to_markdown_table(self) -> str:
        lines = [
            (
                "| Model | Runtime | Precision | Device | Batch | "
                "Mean (ms) | P50 (ms) | P95 (ms) | FPS | mAP@50 |"
            ),
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in self.results:
            map_str = f"{r.map50:.4f}" if r.map50 is not None else "TBD"
            lines.append(
                f"| {r.model_name} | {r.runtime} | {r.precision} | {r.device} | {r.batch_size} | "
                f"{r.latency_ms_mean:.2f} | {r.latency_ms_p50:.2f} | {r.latency_ms_p95:.2f} | "
                f"{r.fps:.1f} | {map_str} |"
            )
        return "\n".join(lines)


def benchmark_callable(
    fn: Callable[[], object],
    warmup_runs: int = 20,
    timed_runs: int = 100,
    batch_size: int = 1,
) -> dict[str, float]:
    """Measure mean/P50/P95 latency (ms) and throughput (FPS) after warm-up."""
    if timed_runs < 1:
        raise ValueError(f"timed_runs must be >= 1, got {timed_runs}")
    if warmup_runs < 0:
        raise ValueError(f"warmup_runs must be >= 0, got {warmup_runs}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    for _ in range(warmup_runs):
        fn()

    timings_ms = np.empty(timed_runs, dtype=np.float64)
    for idx in range(timed_runs):
        t0 = time.perf_counter()
        fn()
        timings_ms[idx] = (time.perf_counter() - t0) * 1000.0

    mean_ms = float(np.mean(timings_ms))
    p50_ms = float(np.percentile(timings_ms, 50))
    p95_ms = float(np.percentile(timings_ms, 95))
    fps = (1000.0 / mean_ms) * batch_size if mean_ms > 0.0 else 0.0

    return {
        "latency_ms_mean": round(mean_ms, 3),
        "latency_ms_p50": round(p50_ms, 3),
        "latency_ms_p95": round(p95_ms, 3),
        "fps": round(fps, 2),
    }


def export_ultralytics_model(
    weights_path: Path,
    export_format: Literal["onnx", "engine"],
    imgsz: int = 640,
    half: bool = False,
) -> Path:
    """Export an Ultralytics checkpoint to ONNX or TensorRT engine."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is required for model export. Install with `pip install .[cv]`."
        ) from exc

    model = YOLO(str(weights_path))
    exported = model.export(format=export_format, imgsz=imgsz, half=half)
    return Path(str(exported))


def benchmark_onnx_runtime(
    onnx_path: Path,
    imgsz: int = 640,
    batch_size: int = 1,
    warmup_runs: int = 10,
    timed_runs: int = 50,
    provider: str = "CPUExecutionProvider",
    model_name: str | None = None,
) -> BenchmarkResult:
    """Benchmark an exported ONNX detector with ONNX Runtime."""
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required for ONNX benchmarking. Install with `pip install .[cv]`."
        ) from exc

    session = ort.InferenceSession(str(onnx_path), providers=[provider])
    input_meta = session.get_inputs()[0]
    is_fp16 = "float16" in str(input_meta.type).lower()
    np_dtype = np.float16 if is_fp16 else np.float32
    precision = "FP16" if is_fp16 else "FP32"
    dummy = np.zeros((batch_size, 3, imgsz, imgsz), dtype=np_dtype)

    stats = benchmark_callable(
        fn=lambda: session.run(None, {input_meta.name: dummy}),
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
        batch_size=batch_size,
    )
    active_providers = session.get_providers()
    active_first = active_providers[0] if active_providers else "CPUExecutionProvider"
    device = "GPU" if ("CUDA" in active_first or "Tensorrt" in active_first) else "CPU"
    return BenchmarkResult(
        model_name=model_name or onnx_path.stem,
        runtime="ONNX Runtime",
        precision=precision,
        device=device,
        imgsz=imgsz,
        batch_size=batch_size,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
        **stats,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export and benchmark KBO CV detectors.")
    parser.add_argument("--onnx", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--export-format", choices=("onnx", "engine"), default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    onnx_path = args.onnx
    if args.weights is not None and args.export_format is not None:
        exported = export_ultralytics_model(
            weights_path=args.weights,
            export_format=args.export_format,
            imgsz=args.imgsz,
            half=args.half,
        )
        print(f"Exported -> {exported}")
        if args.export_format == "onnx":
            onnx_path = exported

    if onnx_path is None:
        return 0

    result = benchmark_onnx_runtime(
        onnx_path=onnx_path,
        imgsz=args.imgsz,
        batch_size=args.batch_size,
        warmup_runs=args.warmup,
        timed_runs=args.runs,
        provider=args.provider,
    )
    suite = BenchmarkSuiteReport(results=[result])
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(suite.model_dump(), indent=2), encoding="utf-8")
    print(suite.to_markdown_table())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
