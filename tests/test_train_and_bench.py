from pathlib import Path

import numpy as np
from PIL import Image

from kbo_cv.models.export_bench import BenchmarkResult, BenchmarkSuiteReport, benchmark_callable
from kbo_cv.models.train import (
    AugmentationConfig,
    TrainConfig,
    prepare_augmented_train_split,
    run_training,
)


def _make_img(path: Path) -> None:
    arr = np.full((64, 64, 3), 120, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def test_all_experiment_yamls_validate() -> None:
    exp_dir = Path(__file__).resolve().parent.parent / "configs" / "experiments"
    yamls = sorted(exp_dir.glob("*.yaml"))
    assert len(yamls) == 5
    for path in yamls:
        cfg = TrainConfig.from_yaml(path)
        assert cfg.epochs >= 1
        assert cfg.arch in ("yolov8", "yolo11", "rtdetr")


def test_prepare_augmented_train_split_leaves_val_test_untouched(tmp_path: Path) -> None:
    src = tmp_path / "src_ds"
    dst = tmp_path / "dst_ds"
    for split in ("train", "val", "test"):
        (src / "images" / split).mkdir(parents=True)
        (src / "labels" / split).mkdir(parents=True)
        _make_img(src / "images" / split / "a.png")
        (src / "labels" / split / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    counts = prepare_augmented_train_split(
        src_dataset_dir=src,
        dst_dataset_dir=dst,
        aug_cfg=AugmentationConfig(netting_prob=1.0, motion_blur_prob=1.0, ui_mask_prob=1.0),
        seed=42,
    )
    assert counts == {"train_orig": 1, "train_aug": 1, "val": 1, "test": 1}
    assert len(list((dst / "images" / "train").glob("*.png"))) == 2
    assert len(list((dst / "images" / "val").glob("*.png"))) == 1
    assert len(list((dst / "images" / "test").glob("*.png"))) == 1
    assert (dst / "data.yaml").exists()


def test_run_training_dry_run_writes_summary(tmp_path: Path) -> None:
    cfg = TrainConfig(
        name="dry_exp",
        arch="yolo11",
        weights="yolo11m.pt",
        data_yaml=str(tmp_path / "missing.yaml"),
        project=str(tmp_path / "runs"),
    )
    summary = run_training(cfg, dry_run=True)
    assert summary["dry_run"] is True
    assert (tmp_path / "runs" / "dry_exp" / "run_summary.json").exists()


def test_benchmark_callable_and_markdown_table() -> None:
    counter = {"n": 0}

    def work() -> int:
        counter["n"] += 1
        return counter["n"]

    stats = benchmark_callable(work, warmup_runs=3, timed_runs=10, batch_size=2)
    assert counter["n"] == 13
    assert stats["latency_ms_mean"] >= 0.0
    assert stats["fps"] > 0.0

    suite = BenchmarkSuiteReport(
        results=[
            BenchmarkResult(
                model_name="yolo11m",
                runtime="ONNX Runtime",
                precision="FP32",
                device="CPU",
                imgsz=640,
                batch_size=2,
                warmup_runs=3,
                timed_runs=10,
                map50=0.8123,
                **stats,
            )
        ]
    )
    md = suite.to_markdown_table()
    assert "yolo11m" in md
    assert "0.8123" in md
