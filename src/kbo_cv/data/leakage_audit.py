"""Cross-split data leakage auditor using timestamps and perceptual dHash."""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from kbo_cv.constants import IMAGE_EXTENSIONS

_TIMESTAMP_RE = re.compile(
    r"(?<!\d)(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})(?:_(\d+))?(?!\d)"
)


class LeakagePair(BaseModel):
    """A flagged pair of images spanning two distinct dataset splits."""

    split_a: str
    file_a: str
    split_b: str
    file_b: str
    time_diff_sec: float | None = None
    dhash_distance: int | None = None
    reasons: list[str] = Field(default_factory=list)


class LeakageReport(BaseModel):
    """Summary of cross-split temporal and visual near-duplicate leakage."""

    split_counts: dict[str, int]
    total_cross_pairs_checked: int
    flagged_pair_count: int
    timestamp_leak_pairs: int
    dhash_leak_pairs: int
    leaked_unique_frames: int
    leaked_frame_ratio: float
    time_threshold_sec: float
    hamming_threshold: int
    worst_pairs: list[LeakagePair] = Field(default_factory=list)


def parse_frame_timestamp(filename: str) -> datetime | None:
    """Parse ``YYYY_MM_DD_HH_MM_SS[_mmm]`` timestamps from a filename stem.

    Returns ``None`` if no valid timestamp pattern is present.
    """
    stem = Path(filename).stem
    match = _TIMESTAMP_RE.search(stem)
    if match is None:
        return None
    year, month, day, hour, minute, second = (int(match.group(i)) for i in range(1, 7))
    frac = match.group(7)
    microsecond = int(frac[:6].ljust(6, "0")) if frac else 0
    try:
        return datetime(year, month, day, hour, minute, second, microsecond)
    except ValueError:
        return None


def compute_dhash(image_path: Path, hash_size: int = 8) -> int:
    """Compute a 64-bit (for ``hash_size=8``) difference hash for an image."""
    if hash_size < 2:
        raise ValueError(f"hash_size must be >= 2, got {hash_size}")
    with Image.open(image_path) as img:
        gray = img.convert("L").resize(
            (hash_size + 1, hash_size),
            resample=Image.Resampling.BILINEAR,
        )
        pixels = np.asarray(gray, dtype=np.int16)
    diff = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    bit_value = 0
    for bit in diff:
        bit_value = (bit_value << 1) | int(bit)
    return bit_value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return the Hamming distance between two integer perceptual hashes."""
    return (hash_a ^ hash_b).bit_count()


def _list_images(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _pair_sort_key(pair: LeakagePair) -> tuple[float, float]:
    t = pair.time_diff_sec if pair.time_diff_sec is not None else float("inf")
    d = float(pair.dhash_distance) if pair.dhash_distance is not None else float("inf")
    return (d, t)


def audit_split_leakage(
    split_dirs: dict[str, Path],
    time_threshold_sec: float = 5.0,
    hamming_threshold: int = 8,
    max_reported_pairs: int = 50,
    compute_hashes: bool = True,
) -> LeakageReport:
    """Scan all pairs across distinct splits and flag temporal or visual leakage."""
    split_names = sorted(split_dirs.keys())
    records: dict[str, list[tuple[Path, datetime | None, int | None]]] = {}
    split_counts: dict[str, int] = {}

    for name in split_names:
        images = _list_images(split_dirs[name])
        split_counts[name] = len(images)
        entries: list[tuple[Path, datetime | None, int | None]] = []
        for path in images:
            ts = parse_frame_timestamp(path.name)
            dhash = compute_dhash(path) if compute_hashes else None
            entries.append((path, ts, dhash))
        records[name] = entries

    total_checked = 0
    ts_leaks = 0
    dhash_leaks = 0
    flagged_pairs: list[LeakagePair] = []
    leaked_frames: set[tuple[str, str]] = set()

    for i, split_a in enumerate(split_names):
        for split_b in split_names[i + 1 :]:
            for path_a, ts_a, hash_a in records[split_a]:
                for path_b, ts_b, hash_b in records[split_b]:
                    total_checked += 1
                    reasons: list[str] = []
                    time_diff: float | None = None
                    dist: int | None = None

                    if ts_a is not None and ts_b is not None:
                        time_diff = abs((ts_a - ts_b).total_seconds())
                        if time_diff <= time_threshold_sec:
                            reasons.append("timestamp")

                    if hash_a is not None and hash_b is not None:
                        dist = hamming_distance(hash_a, hash_b)
                        if dist <= hamming_threshold:
                            reasons.append("dhash")

                    if reasons:
                        if "timestamp" in reasons:
                            ts_leaks += 1
                        if "dhash" in reasons:
                            dhash_leaks += 1
                        leaked_frames.add((split_a, path_a.name))
                        leaked_frames.add((split_b, path_b.name))
                        flagged_pairs.append(
                            LeakagePair(
                                split_a=split_a,
                                file_a=path_a.name,
                                split_b=split_b,
                                file_b=path_b.name,
                                time_diff_sec=round(time_diff, 4)
                                if time_diff is not None
                                else None,
                                dhash_distance=dist,
                                reasons=reasons,
                            )
                        )

    total_frames = sum(split_counts.values())
    leaked_count = len(leaked_frames)
    leaked_ratio = round(leaked_count / total_frames, 4) if total_frames > 0 else 0.0

    flagged_pairs.sort(key=_pair_sort_key)

    return LeakageReport(
        split_counts=split_counts,
        total_cross_pairs_checked=total_checked,
        flagged_pair_count=len(flagged_pairs),
        timestamp_leak_pairs=ts_leaks,
        dhash_leak_pairs=dhash_leaks,
        leaked_unique_frames=leaked_count,
        leaked_frame_ratio=leaked_ratio,
        time_threshold_sec=time_threshold_sec,
        hamming_threshold=hamming_threshold,
        worst_pairs=flagged_pairs[: max(0, max_reported_pairs)],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit cross-split timestamp and perceptual dHash leakage in a YOLO dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Path to YOLO dataset root containing images/{train,val,test}.",
    )
    parser.add_argument(
        "--time-threshold",
        type=float,
        default=5.0,
        help="Maximum timestamp delta (seconds) flagged as leakage.",
    )
    parser.add_argument(
        "--hamming-threshold",
        type=int,
        default=8,
        help="Maximum 64-bit dHash Hamming distance flagged as near-duplicate.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for JSON leakage report.",
    )
    args = parser.parse_args(argv)

    images_root = args.dataset_dir / "images"
    split_dirs = {
        split: images_root / split
        for split in ("train", "val", "test")
        if (images_root / split).exists()
    }
    if len(split_dirs) < 2:
        raise SystemExit(f"Need at least 2 split directories under {images_root}")

    report = audit_split_leakage(
        split_dirs=split_dirs,
        time_threshold_sec=args.time_threshold,
        hamming_threshold=args.hamming_threshold,
    )
    payload = report.model_dump_json(indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
        print(f"Saved leakage report to {args.out}")
    print(
        f"Splits={report.split_counts} | "
        f"flagged_pairs={report.flagged_pair_count} "
        f"(ts={report.timestamp_leak_pairs}, dhash={report.dhash_leak_pairs}) | "
        f"leaked_frames={report.leaked_unique_frames} ({report.leaked_frame_ratio:.1%})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
