import numpy as np
import pytest

from kbo_cv.data.augmentations import (
    BroadcastUIMaskTransform,
    DirectionalMotionBlurTransform,
    SyntheticNettingTransform,
)


def _sample_image() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(80, 220, size=(120, 160, 3), dtype=np.uint8)


def test_synthetic_netting_immutable_and_deterministic() -> None:
    img = _sample_image()
    original = img.copy()

    t1 = SyntheticNettingTransform(seed=42)(img)
    t2 = SyntheticNettingTransform(seed=42)(img)

    assert np.array_equal(img, original)
    assert t1.shape == img.shape
    assert t1.dtype == np.uint8
    assert np.array_equal(t1, t2)
    assert not np.array_equal(t1, img)


def test_directional_motion_blur_immutable_and_changes_image() -> None:
    img = _sample_image()
    original = img.copy()

    out1 = DirectionalMotionBlurTransform(kernel_size_range=(7, 9), seed=7)(img)
    out2 = DirectionalMotionBlurTransform(kernel_size_range=(7, 9), seed=7)(img)

    assert np.array_equal(img, original)
    assert out1.shape == img.shape
    assert out1.dtype == np.uint8
    assert np.array_equal(out1, out2)
    assert not np.array_equal(out1, img)


def test_broadcast_ui_mask_zeroes_configured_zones_only() -> None:
    img = np.full((100, 200, 3), 200, dtype=np.uint8)
    original = img.copy()

    masker = BroadcastUIMaskTransform(
        zones={"card": (0.0, 0.2, 0.15, 0.8)},
        fill_value=0,
    )
    out = masker(img)

    assert np.array_equal(img, original)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert int(out[50, 10].sum()) == 0
    assert int(out[50, 150].sum()) == 600


def test_transform_rejects_invalid_array() -> None:
    gray = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError, match="Expected RGB uint8"):
        SyntheticNettingTransform(seed=1)(gray)
