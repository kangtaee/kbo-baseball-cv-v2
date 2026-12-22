import numpy as np
import pytest

from kbo_cv.data.extract_frames import compute_dhash_from_array, deduplicate_frame_arrays


def test_compute_dhash_from_array_validates_shape() -> None:
    with pytest.raises(ValueError, match="Expected RGB"):
        compute_dhash_from_array(np.zeros((32, 32), dtype=np.uint8))


def test_deduplicate_frame_arrays_drops_near_duplicates() -> None:
    ramp = np.linspace(0, 255, 64, dtype=np.float32)
    img_a = np.stack([np.tile(ramp, (48, 1))] * 3, axis=-1).astype(np.uint8)
    img_a_near = np.clip(img_a.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    img_b = np.stack([np.tile(ramp[::-1], (48, 1))] * 3, axis=-1).astype(np.uint8)

    frames = [
        (0, 0.0, img_a),
        (30, 1.0, img_a_near),
        (60, 2.0, img_b),
    ]
    retained, dropped = deduplicate_frame_arrays(frames, min_hamming=6)
    assert len(retained) == 2
    assert dropped == 1
    assert retained[0][0] == 0
    assert retained[1][0] == 60
