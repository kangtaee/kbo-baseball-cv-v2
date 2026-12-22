from pathlib import Path

import numpy as np
from PIL import Image

from kbo_cv.models.role_refiner import (
    BATTER_CLS,
    INFIELDER_CLS,
    PITCHER_CLS,
    RUNNER_CLS,
    DetectionBox,
    build_team_anchors,
    extract_torso_color,
    refine_detections,
    refine_yolo_prediction_dir,
    rgb_to_perceptual_lab,
)


def _paint_box(img: np.ndarray, box: DetectionBox, color: tuple[int, int, int]) -> None:
    h, w, _ = img.shape
    x1, x2 = int(box.x1 * w), int(box.x2 * w)
    y1, y2 = int(box.y1 * h), int(box.y2 * h)
    img[y1:y2, x1:x2] = color


def test_rgb_to_perceptual_lab_separates_red_and_blue() -> None:
    red = rgb_to_perceptual_lab((220, 30, 30))
    blue = rgb_to_perceptual_lab((30, 50, 220))
    assert float(np.linalg.norm(red - blue)) > 100.0


def test_extract_torso_color_filters_grass_pixels() -> None:
    img = np.full((100, 100, 3), (40, 150, 45), dtype=np.uint8)  # grass background
    box = DetectionBox(cls_id=PITCHER_CLS, x1=0.2, y1=0.2, x2=0.6, y2=0.8, conf=0.9)
    # Paint red jersey inside torso center
    img[35:52, 32:48] = (200, 25, 25)
    color = extract_torso_color(img, box)
    assert color is not None
    assert color[0] > 160 and color[1] < 60


def test_role_refiner_flips_mislabeled_runner_and_infielder() -> None:
    img = np.full((200, 300, 3), (45, 130, 50), dtype=np.uint8)
    defense_color = (220, 30, 30)  # red
    offense_color = (30, 60, 220)  # blue

    pitcher = DetectionBox(cls_id=PITCHER_CLS, x1=0.19, y1=0.20, x2=0.29, y2=0.70, conf=0.95)
    batter = DetectionBox(cls_id=BATTER_CLS, x1=0.32, y1=0.20, x2=0.44, y2=0.70, conf=0.93)
    # Mislabeled: red jersey (defense) predicted as runner
    wrong_runner = DetectionBox(cls_id=RUNNER_CLS, x1=0.50, y1=0.20, x2=0.62, y2=0.70, conf=0.60)
    # Mislabeled: blue jersey (offense) predicted as infielder
    wrong_infielder = DetectionBox(
        cls_id=INFIELDER_CLS, x1=0.70, y1=0.20, x2=0.82, y2=0.70, conf=0.62
    )
    # High-conf detection must NOT be flipped
    locked_runner = DetectionBox(cls_id=RUNNER_CLS, x1=0.84, y1=0.20, x2=0.96, y2=0.70, conf=0.95)
    # UI-zone false positive
    ui_fp = DetectionBox(cls_id=RUNNER_CLS, x1=0.02, y1=0.35, x2=0.14, y2=0.65, conf=0.55)

    _paint_box(img, pitcher, defense_color)
    _paint_box(img, batter, offense_color)
    _paint_box(img, wrong_runner, defense_color)
    _paint_box(img, wrong_infielder, offense_color)
    _paint_box(img, locked_runner, defense_color)

    dets = [pitcher, batter, wrong_runner, wrong_infielder, locked_runner, ui_fp]
    anchors = build_team_anchors(img, dets)
    assert anchors.is_ready

    refined = refine_detections(img, dets, anchors=anchors, suppress_ui_zones=True)
    # Original unchanged
    assert wrong_runner.cls_id == RUNNER_CLS
    assert len(refined) == 5  # ui_fp removed
    assert refined[2].cls_id == INFIELDER_CLS  # flipped from runner -> infielder
    assert refined[3].cls_id == RUNNER_CLS  # flipped from infielder -> runner
    assert refined[4].cls_id == RUNNER_CLS  # high-conf preserved


def test_refine_yolo_prediction_dir(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    pred_dir = tmp_path / "preds"
    out_dir = tmp_path / "refined"
    img_dir.mkdir()
    pred_dir.mkdir()

    img = np.full((120, 200, 3), (45, 130, 50), dtype=np.uint8)
    _paint_box(img, DetectionBox(cls_id=3, x1=0.20, y1=0.2, x2=0.34, y2=0.8, conf=0.9), (220, 30, 30))  # noqa: E501
    _paint_box(img, DetectionBox(cls_id=1, x1=0.40, y1=0.2, x2=0.55, y2=0.8, conf=0.9), (30, 60, 220))  # noqa: E501
    _paint_box(img, DetectionBox(cls_id=6, x1=0.65, y1=0.2, x2=0.80, y2=0.8, conf=0.5), (220, 30, 30))  # noqa: E501
    Image.fromarray(img, mode="RGB").save(img_dir / "f1.png")

    (pred_dir / "f1.txt").write_text(
        "\n".join(
            [
                "3 0.270 0.5 0.14 0.6 0.90",
                "1 0.475 0.5 0.15 0.6 0.90",
                "6 0.725 0.5 0.15 0.6 0.50",
                "6 0.080 0.5 0.10 0.3 0.55",  # UI-zone FP
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    stats = refine_yolo_prediction_dir(img_dir, pred_dir, out_dir, suppress_ui_zones=True)
    assert stats["files_processed"] == 1
    assert stats["suppressed_ui"] == 1
    assert stats["flipped_roles"] == 1
    out_lines = (out_dir / "f1.txt").read_text(encoding="utf-8").splitlines()
    assert len(out_lines) == 3
    assert out_lines[2].startswith("4 ")
