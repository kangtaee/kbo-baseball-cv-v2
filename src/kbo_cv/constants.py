"""Shared domain constants for KBO baseball broadcast analysis."""

from __future__ import annotations

CLASS_NAMES: tuple[str, ...] = (
    "judge",
    "batter",
    "catcher",
    "pitcher",
    "infielder",
    "outfielder",
    "runner",
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})

# Normalized [x1, y1, x2, y2] regions where KBO broadcasts place static overlays
# (player profile cards, scorebugs, and bottom tickers).
DEFAULT_UI_ZONES: dict[str, tuple[float, float, float, float]] = {
    "left_player_card": (0.00, 0.20, 0.18, 0.85),
    "top_left_scorebug": (0.00, 0.00, 0.40, 0.16),
    "bottom_left_scorebug": (0.00, 0.72, 0.24, 0.99),
    "bottom_ticker": (0.00, 0.90, 1.00, 1.00),
}
