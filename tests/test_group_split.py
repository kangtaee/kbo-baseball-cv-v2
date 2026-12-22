from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kbo_cv.data.group_split import (
    assign_groups,
    materialize_split,
    split_groups,
    verify_no_group_overlap,
)


def _write_img(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path)


def test_assign_groups_merges_temporal_sessions_and_duplicates(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    img1 = rng.integers(0, 255, size=(48, 48, 3), dtype=np.uint8)
    img2 = rng.integers(0, 255, size=(48, 48, 3), dtype=np.uint8)
    ramp = np.linspace(0, 255, 48, dtype=np.uint8)
    img3 = np.stack([np.tile(ramp, (48, 1))] * 3, axis=-1)

    p_a1 = tmp_path / "cam_2024_06_01_15_00_00_000.png"
    p_a2 = tmp_path / "cam_2024_06_01_15_01_00_000.png"  # 60s after p_a1 -> same session
    p_b1 = tmp_path / "cam_2024_06_01_16_00_00_000.png"  # 3540s later -> new session
    p_dup = tmp_path / "duplicate_no_ts.png"  # identical pixels to p_b1 -> merged by dHash

    _write_img(p_a1, img1)
    _write_img(p_a2, img2)
    _write_img(p_b1, img3)
    _write_img(p_dup, img3)

    groups = assign_groups(
        [p_a1, p_a2, p_b1, p_dup],
        session_gap_sec=300.0,
        hamming_threshold=6,
    )
    assert groups[p_a1] == groups[p_a2]
    assert groups[p_b1] == groups[p_dup]
    assert groups[p_a1] != groups[p_b1]


def test_split_groups_respects_explicit_test_groups_and_seed() -> None:
    paths = [Path(f"img_{i}.png") for i in range(12)]
    groups = {
        **{p: "game_A" for p in paths[0:4]},
        **{p: "game_B" for p in paths[4:8]},
        **{p: "game_C" for p in paths[8:10]},
        **{p: "stadium_unseen" for p in paths[10:12]},
    }

    s1 = split_groups(
        groups,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
        explicit_test_groups={"stadium_unseen"},
    )
    s2 = split_groups(
        groups,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
        explicit_test_groups={"stadium_unseen"},
    )
    assert s1 == s2
    assert set(s1["test"]) == set(paths[10:12])
    assert sum(len(v) for v in s1.values()) == 12
    verify_no_group_overlap(s1, groups)


def test_verify_no_group_overlap_raises_on_leak() -> None:
    p1, p2 = Path("a.png"), Path("b.png")
    groups = {p1: "g1", p2: "g1"}
    with pytest.raises(ValueError, match="Group leakage"):
        verify_no_group_overlap({"train": [p1], "val": [p2]}, groups)


def test_materialize_split_creates_yolo_structure(tmp_path: Path) -> None:
    img_dir = tmp_path / "raw_img"
    lbl_dir = tmp_path / "raw_lbl"
    out_dir = tmp_path / "yolo_out"
    img_dir.mkdir()
    lbl_dir.mkdir()

    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    p1 = img_dir / "g1_1.png"
    p2 = img_dir / "g2_1.png"
    _write_img(p1, arr)
    _write_img(p2, arr)
    (lbl_dir / "g1_1.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (lbl_dir / "g2_1.txt").write_text("3 0.5 0.5 0.2 0.4\n", encoding="utf-8")

    groups = {p1: "game_1", p2: "game_2"}
    splits = {"train": [p1], "val": [], "test": [p2]}
    counts = materialize_split(splits, lbl_dir, out_dir, groups)

    assert counts == {"train": 1, "val": 0, "test": 1}
    assert (out_dir / "images" / "train" / "g1_1.png").exists()
    assert (out_dir / "labels" / "test" / "g2_1.txt").exists()
    assert (out_dir / "split_manifest.json").exists()
    assert (out_dir / "data.yaml").exists()
