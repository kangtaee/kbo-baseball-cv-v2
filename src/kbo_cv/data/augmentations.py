"""Domain-specific KBO broadcast augmentations (pure NumPy + Pillow)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from kbo_cv.constants import DEFAULT_UI_ZONES


def _validate_rgb_uint8(image: np.ndarray) -> None:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(
            "Expected RGB uint8 array of shape (H, W, 3), "
            f"got shape={image.shape}, dtype={image.dtype}"
        )


def _get_rng(rng: np.random.Generator | None, seed: int | None) -> np.random.Generator:
    if rng is not None:
        return rng
    return np.random.default_rng(seed)


class SyntheticNettingTransform:
    """Overlay a semi-transparent backstop netting grid to improve occluded recall."""

    def __init__(
        self,
        cell_px_range: tuple[int, int] = (18, 34),
        line_width_range: tuple[int, int] = (1, 2),
        alpha_range: tuple[float, float] = (0.18, 0.42),
        angle_deg_range: tuple[float, float] = (-4.0, 4.0),
        seed: int | None = None,
    ) -> None:
        self.cell_px_range = cell_px_range
        self.line_width_range = line_width_range
        self.alpha_range = alpha_range
        self.angle_deg_range = angle_deg_range
        self.seed = seed

    def __call__(
        self,
        image: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        _validate_rgb_uint8(image)
        gen = _get_rng(rng, self.seed)

        h, w, _ = image.shape
        cell = int(gen.integers(self.cell_px_range[0], self.cell_px_range[1] + 1))
        line_w = int(gen.integers(self.line_width_range[0], self.line_width_range[1] + 1))
        alpha = float(gen.uniform(self.alpha_range[0], self.alpha_range[1]))
        angle = float(gen.uniform(self.angle_deg_range[0], self.angle_deg_range[1]))

        # Draw grid onto an oversized canvas so rotation never leaves blank corners
        pad = max(h, w) // 2 + 16
        canvas_w, canvas_h = w + 2 * pad, h + 2 * pad
        mask_img = Image.new("L", (canvas_w, canvas_h), 0)
        draw = ImageDraw.Draw(mask_img)

        offset_x = int(gen.integers(0, cell))
        offset_y = int(gen.integers(0, cell))
        for x in range(offset_x, canvas_w, cell):
            draw.line([(x, 0), (x, canvas_h)], fill=255, width=line_w)
        for y in range(offset_y, canvas_h, cell):
            draw.line([(0, y), (canvas_w, y)], fill=255, width=line_w)

        rotated = mask_img.rotate(angle, resample=Image.Resampling.BILINEAR)
        cropped = rotated.crop((pad, pad, pad + w, pad + h))
        mask = (np.asarray(cropped, dtype=np.float32) / 255.0) * alpha
        mask = mask[:, :, np.newaxis]

        # Backstop netting appears dark charcoal/green-black in KBO broadcasts
        net_color = np.array([25.0, 30.0, 25.0], dtype=np.float32)
        blended = image.astype(np.float32) * (1.0 - mask) + net_color * mask
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)


class DirectionalMotionBlurTransform:
    """Apply directional camera-pan motion blur using a pure NumPy kernel."""

    def __init__(
        self,
        kernel_size_range: tuple[int, int] = (5, 13),
        angle_deg_range: tuple[float, float] = (-15.0, 15.0),
        seed: int | None = None,
    ) -> None:
        self.kernel_size_range = kernel_size_range
        self.angle_deg_range = angle_deg_range
        self.seed = seed

    def __call__(
        self,
        image: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        _validate_rgb_uint8(image)
        gen = _get_rng(rng, self.seed)

        raw_k = int(gen.integers(self.kernel_size_range[0], self.kernel_size_range[1] + 1))
        ksize = raw_k if raw_k % 2 == 1 else raw_k + 1
        angle_deg = float(gen.uniform(self.angle_deg_range[0], self.angle_deg_range[1]))

        kernel_img = Image.new("L", (ksize, ksize), 0)
        draw = ImageDraw.Draw(kernel_img)
        mid = ksize // 2
        draw.line([(0, mid), (ksize - 1, mid)], fill=255, width=1)
        kernel_img = kernel_img.rotate(angle_deg, resample=Image.Resampling.BILINEAR)
        kernel = np.asarray(kernel_img, dtype=np.float32)
        total = float(kernel.sum())
        if total <= 0.0:
            kernel[mid, :] = 1.0
            total = float(ksize)
        kernel /= total

        h, w, _ = image.shape
        padded = np.pad(image.astype(np.float32), ((mid, mid), (mid, mid), (0, 0)), mode="edge")
        out = np.zeros((h, w, 3), dtype=np.float32)
        nz_ys, nz_xs = np.nonzero(kernel)
        for ky, kx in zip(nz_ys, nz_xs, strict=True):
            weight = kernel[ky, kx]
            out += weight * padded[ky : ky + h, kx : kx + w, :]
        return np.clip(out, 0.0, 255.0).astype(np.uint8)


class BroadcastUIMaskTransform:
    """Mask static broadcast UI overlay zones (player cards, scorebugs, tickers)."""

    def __init__(
        self,
        zones: dict[str, tuple[float, float, float, float]] | None = None,
        fill_value: int = 0,
    ) -> None:
        self.zones = dict(DEFAULT_UI_ZONES if zones is None else zones)
        if not 0 <= fill_value <= 255:
            raise ValueError(f"fill_value must be in [0, 255], got {fill_value}")
        self.fill_value = fill_value

    def __call__(self, image: np.ndarray) -> np.ndarray:
        _validate_rgb_uint8(image)
        h, w, _ = image.shape
        out = image.copy()
        for x1_n, y1_n, x2_n, y2_n in self.zones.values():
            x1 = max(0, min(w, int(round(x1_n * w))))
            y1 = max(0, min(h, int(round(y1_n * h))))
            x2 = max(0, min(w, int(round(x2_n * w))))
            y2 = max(0, min(h, int(round(y2_n * h))))
            if x2 > x1 and y2 > y1:
                out[y1:y2, x1:x2, :] = self.fill_value
        return out
