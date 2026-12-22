from pathlib import Path

import numpy as np
from PIL import Image

from kbo_cv.data.clean_labels import audit_and_clean_labels, pool_split_dataset


def _make_img(path: Path) -> None:
    Image.fromarray(np.zeros((24, 24, 3), dtype=np.uint8), mode="RGB").save(path)


def test_audit_and_clean_labels_removes_invalid_and_duplicates(tmp_path: Path) -> None:
    lbl_dir = tmp_path / "labels"
    out_dir = tmp_path / "clean"
    lbl_dir.mkdir()
    src = lbl_dir / "sample.txt"
    original = "\n".join(
        [
            "0 0.5 0.5 0.2 0.2",
            "8 0.57 0.72 0.21 0.42",  # invalid class_id
            "1.5 0.5 0.5 0.1 0.1",  # non-integer class_id
            "bad line",  # malformed
            "a b c d e",  # non-numeric
            "2 1.2 0.5 0.1 0.1",  # out of bounds cx
            "2 0.5 0.5 0.0 0.2",  # zero width
            "3 0.5 0.5 1.2 0.2",  # width > 1
            "3 0.5 0.5 nan 0.2",  # NaN width must be rejected
            "0 0.5 0.5 0.2 0.2",  # exact duplicate
        ]
    )
    src.write_text(original + "\n", encoding="utf-8")

    report = audit_and_clean_labels(lbl_dir, out_dir=out_dir, nc=7)
    # Source untouched
    assert src.read_text(encoding="utf-8") == original + "\n"
    assert report.total_boxes_in == 10
    assert report.total_boxes_kept == 1
    assert report.removed_boxes == 9
    assert report.issue_counts["invalid_class_id"] == 2
    assert report.issue_counts["duplicate_box"] == 1
    assert report.issue_counts["out_of_bounds"] == 4
    assert report.issue_counts["malformed"] == 1
    assert report.issue_counts["non_numeric"] == 1
    cleaned_lines = (out_dir / "sample.txt").read_text(encoding="utf-8").splitlines()
    assert len(cleaned_lines) == 1
    assert cleaned_lines[0].startswith("0 ")


def test_pool_split_dataset_avoids_basename_collisions(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    for split, cls_id in (("train", 0), ("val", 3), ("test", 6)):
        img_d = ds / "images" / split
        lbl_d = ds / "labels" / split
        img_d.mkdir(parents=True)
        lbl_d.mkdir(parents=True)
        _make_img(img_d / "1.png")
        lines = [f"{cls_id} 0.5 0.5 0.2 0.2"]
        if split == "train":
            lines.append("8 0.4 0.4 0.1 0.1")
        (lbl_d / "1.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_img = tmp_path / "pool_img"
    out_lbl = tmp_path / "pool_lbl"
    result = pool_split_dataset(ds, out_img, out_lbl, nc=7)

    assert result.images_pooled == 3
    assert result.labels_pooled == 3
    assert result.total_boxes_kept == 3
    assert result.removed_boxes == 1
    assert {p.name for p in out_img.glob("*.png")} == {"train_1.png", "val_1.png", "test_1.png"}
    assert {p.name for p in out_lbl.glob("*.txt")} == {"train_1.txt", "val_1.txt", "test_1.txt"}
