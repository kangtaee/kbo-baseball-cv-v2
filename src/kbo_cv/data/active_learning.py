"""Uncertainty-based Active Learning sample selector with dHash diversity."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from kbo_cv.data.auto_label import RawDetection
from kbo_cv.data.leakage_audit import compute_dhash, hamming_distance

_ROLE_CONFUSION_PAIRS: tuple[tuple[int, int], ...] = (
    (4, 6),  # infielder <-> runner
    (1, 2),  # batter <-> catcher
)


class SampleUncertainty(BaseModel):
    """Per-image uncertainty score components for Active Learning prioritization."""

    filename: str
    score: float
    num_detections: int
    ambiguous_count: int
    mean_entropy: float
    role_competition_bonus: float


class ActiveLearningSelection(BaseModel):
    """Selected diverse batch of frames prioritized for human label review."""

    strategy: Literal["uncertainty", "random"]
    budget: int
    total_candidates: int
    skipped_near_duplicates: int
    selected: list[SampleUncertainty] = Field(default_factory=list)


def _binary_entropy(p: float) -> float:
    clamped = max(1e-6, min(1.0 - 1e-6, p))
    return -(clamped * math.log2(clamped) + (1.0 - clamped) * math.log2(1.0 - clamped))


def score_image_uncertainty(
    detections: list[RawDetection],
    filename: str = "",
    low_conf: float = 0.25,
    high_conf: float = 0.55,
) -> SampleUncertainty:
    """Compute an uncertainty score prioritizing ambiguous and role-competing frames."""
    if not (0.0 <= low_conf <= high_conf <= 1.0):
        raise ValueError(
            f"Expected 0.0 <= low_conf <= high_conf <= 1.0, got ({low_conf}, {high_conf})"
        )
    if not detections:
        return SampleUncertainty(
            filename=filename,
            score=0.0,
            num_detections=0,
            ambiguous_count=0,
            mean_entropy=0.0,
            role_competition_bonus=0.0,
        )

    ambiguous_count = sum(1 for d in detections if low_conf <= d.conf <= high_conf)
    ambiguous_ratio = ambiguous_count / len(detections)
    mean_entropy = sum(_binary_entropy(d.conf) for d in detections) / len(detections)

    present_classes = {d.cls_id for d in detections}
    bonus = 0.0
    for cls_a, cls_b in _ROLE_CONFUSION_PAIRS:
        if cls_a in present_classes and cls_b in present_classes:
            bonus += 0.35

    score = mean_entropy + 0.5 * ambiguous_ratio + 0.1 * ambiguous_count + bonus
    return SampleUncertainty(
        filename=filename,
        score=round(score, 4),
        num_detections=len(detections),
        ambiguous_count=ambiguous_count,
        mean_entropy=round(mean_entropy, 4),
        role_competition_bonus=round(bonus, 4),
    )


def select_active_learning_batch(
    manifest_path: Path,
    image_dir: Path,
    budget: int,
    min_hamming: int = 6,
    strategy: Literal["uncertainty", "random"] = "uncertainty",
    seed: int = 42,
    use_dhash: bool = True,
) -> ActiveLearningSelection:
    """Select up to ``budget`` diverse frames from an auto-label manifest."""
    if budget < 0:
        raise ValueError(f"budget must be >= 0, got {budget}")
    if strategy not in ("uncertainty", "random"):
        raise ValueError(f"Unsupported strategy: {strategy!r}")

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_images: dict[str, list[dict[str, float | int]]] = payload.get("images", {})

    scored: list[SampleUncertainty] = []
    for name, raw_dets in raw_images.items():
        dets = [RawDetection.model_validate(item) for item in raw_dets]
        scored.append(score_image_uncertainty(dets, filename=name))

    if strategy == "uncertainty":
        scored.sort(key=lambda item: (-item.score, item.filename))
    else:
        rng = random.Random(seed)
        rng.shuffle(scored)

    resolved_root = image_dir.resolve()
    selected: list[SampleUncertainty] = []
    selected_hashes: list[int] = []
    skipped_dups = 0

    for item in scored:
        if len(selected) >= budget:
            break
        img_path = (resolved_root / item.filename).resolve()
        if not img_path.is_relative_to(resolved_root):
            raise ValueError(f"Manifest filename escapes image_dir: {item.filename!r}")
        if use_dhash:
            if not img_path.is_file():
                raise FileNotFoundError(
                    f"Image listed in manifest not found for dHash dedup: {img_path}"
                )
            dhash = compute_dhash(img_path)
            if any(hamming_distance(dhash, prev) < min_hamming for prev in selected_hashes):
                skipped_dups += 1
                continue
            selected_hashes.append(dhash)
        selected.append(item)

    return ActiveLearningSelection(
        strategy=strategy,
        budget=budget,
        total_candidates=len(scored),
        skipped_near_duplicates=skipped_dups,
        selected=selected,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select diverse uncertain frames for AL review.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=150)
    parser.add_argument("--min-hamming", type=int, default=6)
    parser.add_argument("--strategy", choices=("uncertainty", "random"), default="uncertainty")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    selection = select_active_learning_batch(
        manifest_path=args.manifest,
        image_dir=args.image_dir,
        budget=args.budget,
        min_hamming=args.min_hamming,
        strategy=args.strategy,
        seed=args.seed,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(selection.model_dump_json(indent=2), encoding="utf-8")
    print(
        f"strategy={selection.strategy} selected={len(selection.selected)}/{selection.budget} "
        f"skipped_dups={selection.skipped_near_duplicates}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
