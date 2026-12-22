from pathlib import Path

import numpy as np
import pytest

from kbo_cv.models.evaluate import compute_ap_all_point, evaluate_yolo_predictions


def test_compute_ap_all_point_exact() -> None:
    recalls = np.array([0.5, 0.5, 1.0])
    precisions = np.array([1.0, 0.5, 2.0 / 3.0])
    # Enveloped precision: [1.0, 1.0, 2/3, 2/3, 0.0]
    # Area = 0.5 * 1.0 + 0.5 * (2/3) = 5/6
    assert compute_ap_all_point(recalls, precisions) == pytest.approx(5.0 / 6.0, abs=1e-6)


def test_evaluate_covers_all_tide_error_buckets(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    gt_dir.mkdir()
    pred_dir.mkdir()

    # GT boxes (cls cx cy w h)
    # 0: judge at (0.50, 0.50, 0.20, 0.20) -> matched TP (also gets duplicate pred)
    # 4: infielder at (0.30, 0.50, 0.16, 0.16) -> gets misclassified as runner (cls 6)
    # 3: pitcher at (0.70, 0.50, 0.20, 0.20) -> gets shifted loc_error pred (0.10 <= IoU < 0.50)
    # 1: batter at (0.85, 0.30, 0.16, 0.16) -> gets shifted different-class pred (both_error)
    # 2: catcher at (0.50, 0.80, 0.12, 0.12) -> unmatched missed_fn
    (gt_dir / "img1.txt").write_text(
        "\n".join(
            [
                "0 0.50 0.50 0.20 0.20",
                "4 0.30 0.50 0.16 0.16",
                "3 0.70 0.50 0.20 0.20",
                "1 0.85 0.30 0.16 0.16",
                "2 0.50 0.80 0.12 0.12",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Predictions (cls cx cy w h conf)
    (pred_dir / "img1.txt").write_text(
        "\n".join(
            [
                # TP for judge (cls 0)
                "0 0.50 0.50 0.20 0.20 0.95",
                # Duplicate for judge (cls 0)
                "0 0.50 0.50 0.19 0.19 0.80",
                # Class error: predicted runner (6) on infielder GT (4)
                "6 0.30 0.50 0.16 0.16 0.85",
                # Loc error: predicted pitcher (3) shifted (IoU ~ 0.25)
                "3 0.80 0.50 0.20 0.20 0.75",
                # Both error: predicted outfielder (5) shifted near batter GT (1) (IoU ~ 0.20)
                "5 0.85 0.20 0.16 0.16 0.65",
                # UI Background FP: inside left_player_card (0.00-0.18, 0.20-0.85)
                "6 0.08 0.50 0.10 0.20 0.60",
                # Non-UI Background FP: far from all GT and outside UI zones
                "5 0.85 0.75 0.10 0.10 0.55",
                # Below conf threshold (ignored in discrete error counts & CM)
                "2 0.50 0.80 0.12 0.12 0.10",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = evaluate_yolo_predictions(
        gt_dir=gt_dir,
        pred_dir=pred_dir,
        iou_pos=0.50,
        iou_bg=0.10,
        conf_threshold=0.25,
    )

    te = report.total_errors
    assert te.tp == 1
    assert te.dup_error == 1
    assert te.class_error == 1
    assert te.loc_error == 1
    assert te.both_error == 1
    assert te.bg_fp == 2
    assert te.ui_bg_fp == 1
    assert te.missed_fn == 4  # infielder, pitcher, batter, catcher unmatched

    # Verify confusion matrix entries: pred row x true col
    labels = report.confusion_labels
    idx = {name: i for i, name in enumerate(labels)}
    cm = np.array(report.confusion_matrix)
    assert cm[idx["judge"], idx["judge"]] == 1
    assert cm[idx["runner"], idx["infielder"]] == 1
    assert cm[idx["background"], idx["catcher"]] == 1
    assert cm[idx["runner"], idx["background"]] == 1

    # Verify markdown table renders cleanly
    md = report.to_markdown_table()
    assert "| judge |" in md
    assert "**ALL / MEAN**" in md
    # judge has AP=1.0, catcher has a low-conf perfect box -> AP=1.0
    by_name = {c.class_name: c for c in report.per_class}
    assert by_name["judge"].ap50 == pytest.approx(1.0)
    assert by_name["catcher"].ap50 == pytest.approx(1.0)
