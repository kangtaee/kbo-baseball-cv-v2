import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kbo_cv.data.active_learning import score_image_uncertainty, select_active_learning_batch
from kbo_cv.data.auto_label import (
    RawDetection,
    filter_ui_zone_detections,
    nms_detections,
    run_auto_labeling,
)


class _FakeTeacher:
    def __init__(self, mapping: dict[str, list[RawDetection]]) -> None:
        self._mapping = mapping

    def predict(self, image_path: Path) -> list[RawDetection]:
        return list(self._mapping.get(image_path.name, []))


def _save_img(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path)


def test_nms_and_ui_filter_are_immutable() -> None:
    dets = [
        RawDetection(cls_id=3, x1=0.40, y1=0.40, x2=0.60, y2=0.70, conf=0.90),
        RawDetection(cls_id=3, x1=0.41, y1=0.41, x2=0.61, y2=0.71, conf=0.70),  # dup
        RawDetection(cls_id=4, x1=0.41, y1=0.41, x2=0.61, y2=0.71, conf=0.80),  # diff class
        RawDetection(cls_id=6, x1=0.02, y1=0.35, x2=0.14, y2=0.65, conf=0.85),  # UI zone
    ]
    after_ui = filter_ui_zone_detections(dets)
    assert len(after_ui) == 3
    assert len(dets) == 4

    after_nms = nms_detections(after_ui, iou_threshold=0.50, class_aware=True)
    assert len(after_nms) == 2
    assert after_nms[0].cls_id == 3 and after_nms[0].conf == 0.90
    assert after_nms[1].cls_id == 4


def test_auto_label_and_active_learning_selection(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()

    ramp = np.linspace(0, 255, 64, dtype=np.uint8)
    img_u = np.stack([np.tile(ramp, (48, 1))] * 3, axis=-1)
    img_u_dup = np.clip(img_u.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    img_easy = np.stack([np.tile(ramp[::-1], (48, 1))] * 3, axis=-1)

    _save_img(img_dir / "uncertain_1.png", img_u)
    _save_img(img_dir / "uncertain_dup.png", img_u_dup)
    _save_img(img_dir / "easy_1.png", img_easy)

    # uncertain_1 & dup have ambiguous conf + runner(6)/infielder(4) competition bonus
    ambiguous = [
        RawDetection(cls_id=4, x1=0.40, y1=0.40, x2=0.50, y2=0.60, conf=0.48),
        RawDetection(cls_id=6, x1=0.60, y1=0.40, x2=0.70, y2=0.60, conf=0.45),
    ]
    easy = [RawDetection(cls_id=3, x1=0.45, y1=0.35, x2=0.55, y2=0.65, conf=0.96)]
    teacher = _FakeTeacher(
        {
            "uncertain_1.png": ambiguous,
            "uncertain_dup.png": ambiguous,
            "easy_1.png": easy,
        }
    )

    stats = run_auto_labeling(img_dir, lbl_dir, teacher=teacher, conf_threshold=0.25)
    assert stats.images_processed == 3
    assert stats.total_kept_detections == 5
    assert (lbl_dir / "uncertain_1.txt").exists()

    s_amb = score_image_uncertainty(ambiguous)
    s_easy = score_image_uncertainty(easy)
    assert s_amb.role_competition_bonus == 0.35
    assert s_amb.score > s_easy.score

    sel = select_active_learning_batch(
        manifest_path=Path(stats.manifest_path),
        image_dir=img_dir,
        budget=2,
        min_hamming=6,
        strategy="uncertainty",
    )
    assert sel.skipped_near_duplicates == 1
    assert [item.filename for item in sel.selected] == ["uncertain_1.png", "easy_1.png"]

    # Path traversal key in manifest must be rejected
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(json.dumps({"images": {"../../outside.png": []}}), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes image_dir"):
        select_active_learning_batch(bad_manifest, img_dir, budget=1)
