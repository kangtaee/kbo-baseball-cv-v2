from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from kbo_cv.data.leakage_audit import (
    audit_split_leakage,
    compute_dhash,
    hamming_distance,
    parse_frame_timestamp,
)


def _save_pattern_image(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path)


def test_parse_frame_timestamp_with_milliseconds() -> None:
    ts1 = parse_frame_timestamp("SBS_2024_06_01_15_45_35_647.png")
    ts2 = parse_frame_timestamp("SBS_2024_06_01_15_45_35_729.png")
    assert ts1 == datetime(2024, 6, 1, 15, 45, 35, 647000)
    assert ts2 == datetime(2024, 6, 1, 15, 45, 35, 729000)
    assert ts2 is not None and ts1 is not None
    assert abs((ts2 - ts1).total_seconds() - 0.082) < 1e-6


def test_parse_frame_timestamp_without_milliseconds_and_missing() -> None:
    assert parse_frame_timestamp("clip_2024_06_01_15_45_35.jpg") == datetime(
        2024, 6, 1, 15, 45, 35, 0
    )
    assert parse_frame_timestamp("1.png") is None
    assert parse_frame_timestamp("no_date_here.png") is None
    assert parse_frame_timestamp("bad_2024_13_45_99_00_00.png") is None


def test_dhash_identical_near_dup_and_distinct(tmp_path: Path) -> None:
    x = np.linspace(0, 255, 128, dtype=np.float32)
    y = np.linspace(0, 255, 96, dtype=np.float32)
    grad = np.tile(x, (96, 1))
    base = np.stack([grad, grad, grad], axis=-1)

    near = np.clip(base + 3.0, 0, 255)
    # Inverted gradient has completely flipped horizontal differences
    inv_grad = np.tile(x[::-1], (96, 1))
    distinct = np.stack([inv_grad, np.tile(y[:, None], (1, 128)), inv_grad], axis=-1)

    p_base = tmp_path / "base.png"
    p_copy = tmp_path / "copy.png"
    p_near = tmp_path / "near.png"
    p_dist = tmp_path / "distinct.png"
    _save_pattern_image(p_base, base)
    _save_pattern_image(p_copy, base)
    _save_pattern_image(p_near, near)
    _save_pattern_image(p_dist, distinct)

    h_base = compute_dhash(p_base)
    assert hamming_distance(h_base, compute_dhash(p_copy)) == 0
    assert hamming_distance(h_base, compute_dhash(p_near)) <= 2
    assert hamming_distance(h_base, compute_dhash(p_dist)) > 20


def test_audit_split_leakage_detects_timestamp_and_dhash(tmp_path: Path) -> None:
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    train_dir.mkdir()
    val_dir.mkdir()

    rng = np.random.default_rng(7)
    img_a = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    img_b = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    # Distinct structured pattern so dHash differs strongly from img_a
    ramp = np.linspace(0, 255, 64, dtype=np.uint8)
    img_c = np.stack([np.tile(ramp, (64, 1))] * 3, axis=-1)

    # Pair 1: timestamp leak (0.1s apart) + visual duplicate (identical image)
    _save_pattern_image(train_dir / "game_2024_06_01_15_45_35_100.png", img_a)
    _save_pattern_image(val_dir / "game_2024_06_01_15_45_35_200.png", img_a)

    # Pair 2: timestamp far apart, distinct visual
    _save_pattern_image(train_dir / "game_2024_06_01_16_30_00_000.png", img_b)
    _save_pattern_image(val_dir / "game_2024_06_01_18_00_00_000.png", img_c)

    report = audit_split_leakage(
        {"train": train_dir, "val": val_dir},
        time_threshold_sec=5.0,
        hamming_threshold=8,
    )
    assert report.split_counts == {"train": 2, "val": 2}
    assert report.total_cross_pairs_checked == 4
    assert report.timestamp_leak_pairs == 1
    assert report.dhash_leak_pairs == 1
    assert report.flagged_pair_count == 1
    assert report.leaked_unique_frames == 2
    assert report.leaked_frame_ratio == 0.5
    assert set(report.worst_pairs[0].reasons) == {"timestamp", "dhash"}
