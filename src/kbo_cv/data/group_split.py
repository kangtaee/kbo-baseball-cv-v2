"""Leakage-free game/session group splitter using Union-Find."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import yaml

from kbo_cv.constants import CLASS_NAMES, IMAGE_EXTENSIONS
from kbo_cv.data.leakage_audit import compute_dhash, hamming_distance, parse_frame_timestamp


class _UnionFind:
    """Disjoint-set structure for clustering related frames into atomic groups."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _lookup_game_id(path: Path, game_id_map: dict[str, str]) -> str | None:
    if path.name in game_id_map:
        return game_id_map[path.name]
    if path.stem in game_id_map:
        return game_id_map[path.stem]
    return None


def assign_groups(
    image_paths: list[Path],
    session_gap_sec: float = 300.0,
    hamming_threshold: int = 6,
    game_id_map: dict[str, str] | None = None,
    use_dhash: bool = True,
) -> dict[Path, str]:
    """Cluster images into atomic groups that must never be split across sets.

    Images are merged into the same group if any of the following holds:
    - They share an explicit ``game_id`` from ``game_id_map``.
    - Their parsed timestamps are within ``session_gap_sec`` of consecutive frames.
    - Their 64-bit dHash Hamming distance is ``<= hamming_threshold``.
    """
    sorted_paths = sorted(image_paths)
    n = len(sorted_paths)
    if n == 0:
        return {}

    uf = _UnionFind(n)
    explicit_ids: list[str | None] = [
        _lookup_game_id(p, game_id_map) if game_id_map else None for p in sorted_paths
    ]

    # 1) Merge frames sharing explicit game_id
    first_index_by_game: dict[str, int] = {}
    for idx, gid in enumerate(explicit_ids):
        if gid is None:
            continue
        if gid in first_index_by_game:
            uf.union(first_index_by_game[gid], idx)
        else:
            first_index_by_game[gid] = idx

    # 2) Merge consecutive timestamped frames within session_gap_sec
    timed: list[tuple[datetime, int]] = []
    for idx, path in enumerate(sorted_paths):
        ts = parse_frame_timestamp(path.name)
        if ts is not None:
            timed.append((ts, idx))
    timed.sort(key=lambda item: item[0])
    for (prev_ts, prev_idx), (curr_ts, curr_idx) in zip(timed, timed[1:], strict=False):
        if (curr_ts - prev_ts).total_seconds() <= session_gap_sec:
            uf.union(prev_idx, curr_idx)

    # 3) Merge visually near-duplicate frames via dHash
    if use_dhash and hamming_threshold >= 0:
        hashes = [compute_dhash(p) for p in sorted_paths]
        for i in range(n):
            for j in range(i + 1, n):
                if hamming_distance(hashes[i], hashes[j]) <= hamming_threshold:
                    uf.union(i, j)

    # Build deterministic human-readable group labels (prefer explicit game_id)
    members_by_root: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        members_by_root[uf.find(idx)].append(idx)

    group_label_by_root: dict[int, str] = {}
    auto_idx = 0
    for root in sorted(members_by_root.keys()):
        explicit_in_group = sorted(
            {explicit_ids[i] for i in members_by_root[root] if explicit_ids[i]}
        )
        if explicit_in_group:
            group_label_by_root[root] = explicit_in_group[0]
        else:
            group_label_by_root[root] = f"group_{auto_idx:04d}"
            auto_idx += 1

    return {sorted_paths[i]: group_label_by_root[uf.find(i)] for i in range(n)}


def split_groups(
    groups: dict[Path, str],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    explicit_test_groups: set[str] | None = None,
) -> dict[str, list[Path]]:
    """Assign entire groups to train/val/test without splitting any group."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.6f}")

    paths_by_group: dict[str, list[Path]] = defaultdict(list)
    for path, group_id in sorted(groups.items(), key=lambda kv: str(kv[0])):
        paths_by_group[group_id].append(path)

    splits: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    reserved = set(explicit_test_groups or ())

    remaining_groups: list[str] = []
    for gid in sorted(paths_by_group.keys()):
        if gid in reserved:
            splits["test"].extend(paths_by_group[gid])
        else:
            remaining_groups.append(gid)

    rng = random.Random(seed)
    rng.shuffle(remaining_groups)

    total_images = len(groups)
    target_counts = {
        "train": total_images * train_ratio,
        "val": total_images * val_ratio,
        "test": total_images * test_ratio,
    }
    split_order = ("test", "val", "train") if not reserved else ("val", "train", "test")

    for gid in remaining_groups:
        g_paths = paths_by_group[gid]
        # Greedy fill: place group into the split most behind its target ratio
        if reserved and len(splits["test"]) >= target_counts["test"]:
            candidates = ("val", "train")
        else:
            candidates = split_order
        chosen = max(candidates, key=lambda name: target_counts[name] - len(splits[name]))
        splits[chosen].extend(g_paths)

    for name in splits:
        splits[name].sort()

    verify_no_group_overlap(splits, groups)
    return splits


def verify_no_group_overlap(
    splits: dict[str, list[Path]],
    groups: dict[Path, str],
) -> None:
    """Raise ``ValueError`` if any group appears in more than one split."""
    group_sets: dict[str, set[str]] = {
        split_name: {groups[p] for p in paths} for split_name, paths in splits.items()
    }
    split_names = sorted(group_sets.keys())
    for i, name_a in enumerate(split_names):
        for name_b in split_names[i + 1 :]:
            overlap = group_sets[name_a] & group_sets[name_b]
            if overlap:
                raise ValueError(
                    f"Group leakage detected between '{name_a}' and '{name_b}': {sorted(overlap)}"
                )


def materialize_split(
    splits: dict[str, list[Path]],
    label_dir: Path,
    out_dir: Path,
    groups: dict[Path, str],
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, int]:
    """Copy images and matching YOLO labels into ``out_dir/{images,labels}/{split}``."""
    verify_no_group_overlap(splits, groups)
    copied_counts: dict[str, int] = {}
    manifest_splits: dict[str, list[dict[str, str]]] = {}

    for split_name, paths in splits.items():
        img_out = out_dir / "images" / split_name
        lbl_out = out_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        copied = 0
        entries: list[dict[str, str]] = []
        for src_img in paths:
            src_lbl = label_dir / f"{src_img.stem}.txt"
            if not src_lbl.exists():
                continue
            shutil.copy2(src_img, img_out / src_img.name)
            shutil.copy2(src_lbl, lbl_out / src_lbl.name)
            entries.append({"image": src_img.name, "group": groups[src_img]})
            copied += 1

        copied_counts[split_name] = copied
        manifest_splits[split_name] = entries

    manifest_path = out_dir / "split_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {"counts": copied_counts, "splits": manifest_splits},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_names),
        "names": list(class_names),
    }
    (out_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return copied_counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create leakage-free YOLO group splits.")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--session-gap-sec", type=float, default=300.0)
    parser.add_argument("--hamming-threshold", type=int, default=6)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--game-id-map", type=Path, default=None)
    parser.add_argument("--test-groups", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    images = sorted(
        p for p in args.image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    game_map: dict[str, str] | None = None
    if args.game_id_map is not None:
        game_map = json.loads(args.game_id_map.read_text(encoding="utf-8"))

    groups = assign_groups(
        images,
        session_gap_sec=args.session_gap_sec,
        hamming_threshold=args.hamming_threshold,
        game_id_map=game_map,
    )
    splits = split_groups(
        groups,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        explicit_test_groups=set(args.test_groups) if args.test_groups else None,
    )

    unique_groups = len(set(groups.values()))
    counts = {k: len(v) for k, v in splits.items()}
    print(f"Images={len(images)} | Groups={unique_groups} | Split counts={counts}")

    if args.dry_run:
        print("Dry run complete; no files copied.")
        return 0

    copied = materialize_split(splits, args.label_dir, args.out_dir, groups)
    print(f"Materialized split at {args.out_dir} | copied={copied}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
