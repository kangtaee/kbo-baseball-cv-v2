"""Unified training runner for YOLOv8, YOLO11, and RT-DETR ablations."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from PIL import Image
from pydantic import BaseModel, Field

from kbo_cv.constants import CLASS_NAMES, IMAGE_EXTENSIONS
from kbo_cv.data.augmentations import (
    BroadcastUIMaskTransform,
    DirectionalMotionBlurTransform,
    SyntheticNettingTransform,
)


class AugmentationConfig(BaseModel):
    """Offline KBO domain augmentation settings applied only to ``train``."""

    netting_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    motion_blur_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    ui_mask_prob: float = Field(default=0.0, ge=0.0, le=1.0)


class TrainConfig(BaseModel):
    """Declarative experiment config loaded from ``configs/experiments/*.yaml``."""

    name: str
    arch: Literal["yolov8", "yolo11", "rtdetr"]
    weights: str
    data_yaml: str
    epochs: int = Field(default=50, ge=1)
    imgsz: int = Field(default=640, ge=128)
    batch: int = Field(default=16, ge=1)
    seed: int = 42
    amp: bool = True
    project: str = "runs"
    resume: bool = False
    augmentations: AugmentationConfig = Field(default_factory=AugmentationConfig)

    @classmethod
    def from_yaml(cls, path: Path) -> TrainConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {path}")
        return cls.model_validate(raw)


def prepare_augmented_train_split(
    src_dataset_dir: Path,
    dst_dataset_dir: Path,
    aug_cfg: AugmentationConfig,
    seed: int = 42,
) -> dict[str, int]:
    """Copy ``val``/``test`` untouched and create deterministic augmented ``train`` copies."""
    rng = np.random.default_rng(seed)
    counts = {"train_orig": 0, "train_aug": 0, "val": 0, "test": 0}

    for split in ("val", "test"):
        src_img = src_dataset_dir / "images" / split
        src_lbl = src_dataset_dir / "labels" / split
        if not src_img.exists():
            continue
        dst_img = dst_dataset_dir / "images" / split
        dst_lbl = dst_dataset_dir / "labels" / split
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)
        for p in sorted(src_img.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                shutil.copy2(p, dst_img / p.name)
                lbl = src_lbl / f"{p.stem}.txt"
                if lbl.exists():
                    shutil.copy2(lbl, dst_lbl / lbl.name)
                counts[split] += 1

    train_img_src = src_dataset_dir / "images" / "train"
    train_lbl_src = src_dataset_dir / "labels" / "train"
    train_img_dst = dst_dataset_dir / "images" / "train"
    train_lbl_dst = dst_dataset_dir / "labels" / "train"
    train_img_dst.mkdir(parents=True, exist_ok=True)
    train_lbl_dst.mkdir(parents=True, exist_ok=True)

    netting = SyntheticNettingTransform()
    blur = DirectionalMotionBlurTransform()
    ui_mask = BroadcastUIMaskTransform()

    for p in sorted(train_img_src.iterdir()):
        if not (p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
            continue
        lbl = train_lbl_src / f"{p.stem}.txt"
        shutil.copy2(p, train_img_dst / p.name)
        if lbl.exists():
            shutil.copy2(lbl, train_lbl_dst / lbl.name)
        counts["train_orig"] += 1

        apply_net = rng.random() < aug_cfg.netting_prob
        apply_blur = rng.random() < aug_cfg.motion_blur_prob
        apply_mask = rng.random() < aug_cfg.ui_mask_prob
        if not (apply_net or apply_blur or apply_mask):
            continue

        with Image.open(p) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        if apply_net:
            arr = netting(arr, rng=rng)
        if apply_blur:
            arr = blur(arr, rng=rng)
        if apply_mask:
            arr = ui_mask(arr)

        aug_name = f"{p.stem}_aug{p.suffix.lower()}"
        Image.fromarray(arr, mode="RGB").save(train_img_dst / aug_name)
        if lbl.exists():
            shutil.copy2(lbl, train_lbl_dst / f"{p.stem}_aug.txt")
        counts["train_aug"] += 1

    data_yaml = {
        "path": str(dst_dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": list(CLASS_NAMES),
    }
    (dst_dataset_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False),
        encoding="utf-8",
    )
    return counts


def _has_augmentations(cfg: AugmentationConfig) -> bool:
    return cfg.netting_prob > 0.0 or cfg.motion_blur_prob > 0.0 or cfg.ui_mask_prob > 0.0


def run_training(
    config: TrainConfig,
    dry_run: bool = False,
    augmented_out_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate config, optionally materialize augmented train split, and run Ultralytics."""
    effective_data_yaml = Path(config.data_yaml)
    aug_counts: dict[str, int] | None = None

    if _has_augmentations(config.augmentations) and effective_data_yaml.exists() and not dry_run:
        target_dir = augmented_out_dir or Path(config.project) / f"{config.name}_aug_data"
        aug_counts = prepare_augmented_train_split(
            src_dataset_dir=effective_data_yaml.parent,
            dst_dataset_dir=target_dir,
            aug_cfg=config.augmentations,
            seed=config.seed,
        )
        effective_data_yaml = target_dir / "data.yaml"

    summary: dict[str, Any] = {
        "config": config.model_dump(),
        "effective_data_yaml": str(effective_data_yaml),
        "augmented_counts": aug_counts,
        "dry_run": dry_run,
    }
    out_dir = Path(config.project) / config.name
    out_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    try:
        from ultralytics import RTDETR, YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is required for training. Install with `pip install .[cv]` on Colab GPU."
        ) from exc

    model = RTDETR(config.weights) if config.arch == "rtdetr" else YOLO(config.weights)
    train_kwargs: dict[str, Any] = {
        "data": str(effective_data_yaml),
        "epochs": config.epochs,
        "imgsz": config.imgsz,
        "batch": config.batch,
        "seed": config.seed,
        "amp": config.amp,
        "project": config.project,
        "name": config.name,
        "exist_ok": True,
        "resume": config.resume,
    }
    results = model.train(**train_kwargs)
    summary["save_dir"] = str(getattr(results, "save_dir", out_dir))
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a KBO CV training experiment from YAML.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-yaml", type=Path, default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = TrainConfig.from_yaml(args.config)
    updates: dict[str, Any] = {}
    if args.data_yaml is not None:
        updates["data_yaml"] = str(args.data_yaml)
    if args.project is not None:
        updates["project"] = args.project
    if updates:
        cfg = cfg.model_copy(update=updates)

    summary = run_training(cfg, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
