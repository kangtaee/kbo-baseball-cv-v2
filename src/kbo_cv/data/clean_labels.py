"""YOLO label sanitization and collision-safe split pooling."""

from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

from pydantic import BaseModel, Field

from kbo_cv.constants import IMAGE_EXTENSIONS


class LabelIssue(BaseModel):
    """A single validation issue discovered in a YOLO label file."""

    file: str
    line_number: int
    reason: str
    raw_line: str


class LabelAuditReport(BaseModel):
    """Summary of label sanitization across a directory."""

    files_checked: int
    total_boxes_in: int
    total_boxes_kept: int
    removed_boxes: int
    issue_counts: dict[str, int] = Field(default_factory=dict)
    issues: list[LabelIssue] = Field(default_factory=list)


class PoolResult(BaseModel):
    """Summary of pooling split images/labels into a collision-safe flat pool."""

    images_pooled: int
    labels_pooled: int
    total_boxes_kept: int
    removed_boxes: int
    issue_counts: dict[str, int] = Field(default_factory=dict)


def _xywh_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] * 0.5, a[1] - a[3] * 0.5, a[0] + a[2] * 0.5, a[1] + a[3] * 0.5
    bx1, by1, bx2, by2 = b[0] - b[2] * 0.5, b[1] - b[3] * 0.5, b[0] + b[2] * 0.5, b[1] + b[3] * 0.5
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0.0 else 0.0


def _sanitize_label_lines(
    filename: str,
    raw_text: str,
    nc: int = 7,
    dup_iou_threshold: float = 0.99,
) -> tuple[list[str], int, list[LabelIssue]]:
    clean_lines: list[str] = []
    kept_boxes: list[tuple[int, tuple[float, float, float, float]]] = []
    issues: list[LabelIssue] = []
    total_in = 0

    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        total_in += 1
        parts = stripped.split()
        if len(parts) != 5:
            issues.append(
                LabelIssue(
                    file=filename, line_number=line_no, reason="malformed", raw_line=stripped
                )
            )
            continue

        try:
            cls_float = float(parts[0])
            cx, cy, w, h = (float(parts[i]) for i in range(1, 5))
        except ValueError:
            issues.append(
                LabelIssue(
                    file=filename, line_number=line_no, reason="non_numeric", raw_line=stripped
                )
            )
            continue

        if not cls_float.is_integer():
            issues.append(
                LabelIssue(
                    file=filename, line_number=line_no, reason="invalid_class_id", raw_line=stripped
                )
            )
            continue

        cls_id = int(cls_float)
        if cls_id < 0 or cls_id >= nc:
            issues.append(
                LabelIssue(
                    file=filename, line_number=line_no, reason="invalid_class_id", raw_line=stripped
                )
            )
            continue

        if not all(math.isfinite(v) for v in (cx, cy, w, h)):
            issues.append(
                LabelIssue(
                    file=filename, line_number=line_no, reason="out_of_bounds", raw_line=stripped
                )
            )
            continue

        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            issues.append(
                LabelIssue(
                    file=filename, line_number=line_no, reason="out_of_bounds", raw_line=stripped
                )
            )
            continue

        box = (cx, cy, w, h)
        is_dup = any(
            prev_cls == cls_id and _xywh_iou(prev_box, box) >= dup_iou_threshold
            for prev_cls, prev_box in kept_boxes
        )
        if is_dup:
            issues.append(
                LabelIssue(
                    file=filename, line_number=line_no, reason="duplicate_box", raw_line=stripped
                )
            )
            continue

        kept_boxes.append((cls_id, box))
        clean_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    return clean_lines, total_in, issues


def audit_and_clean_labels(
    label_dir: Path,
    out_dir: Path | None = None,
    nc: int = 7,
    dup_iou_threshold: float = 0.99,
) -> LabelAuditReport:
    """Validate YOLO labels and optionally write sanitized copies to ``out_dir``.

    Source files in ``label_dir`` are never modified in place.
    """
    label_files = sorted(label_dir.glob("*.txt"))
    if out_dir is not None:
        if out_dir.resolve() == label_dir.resolve():
            raise ValueError("out_dir must differ from label_dir to avoid in-place modification.")
        out_dir.mkdir(parents=True, exist_ok=True)

    total_in = 0
    total_kept = 0
    all_issues: list[LabelIssue] = []
    issue_counts: dict[str, int] = {}

    for path in label_files:
        raw_text = path.read_text(encoding="utf-8")
        clean_lines, file_in, issues = _sanitize_label_lines(
            filename=path.name,
            raw_text=raw_text,
            nc=nc,
            dup_iou_threshold=dup_iou_threshold,
        )
        total_in += file_in
        total_kept += len(clean_lines)
        all_issues.extend(issues)
        for issue in issues:
            issue_counts[issue.reason] = issue_counts.get(issue.reason, 0) + 1

        if out_dir is not None:
            content = ("\n".join(clean_lines) + "\n") if clean_lines else ""
            (out_dir / path.name).write_text(content, encoding="utf-8")

    return LabelAuditReport(
        files_checked=len(label_files),
        total_boxes_in=total_in,
        total_boxes_kept=total_kept,
        removed_boxes=total_in - total_kept,
        issue_counts=issue_counts,
        issues=all_issues,
    )


def pool_split_dataset(
    dataset_dir: Path,
    out_image_dir: Path,
    out_label_dir: Path,
    nc: int = 7,
    splits: tuple[str, ...] = ("train", "val", "test"),
    dup_iou_threshold: float = 0.99,
) -> PoolResult:
    """Merge split folders into a flat pool using split-prefixed unique filenames."""
    out_image_dir.mkdir(parents=True, exist_ok=True)
    out_label_dir.mkdir(parents=True, exist_ok=True)

    images_pooled = 0
    labels_pooled = 0
    total_kept = 0
    removed_boxes = 0
    issue_counts: dict[str, int] = {}

    for split_name in splits:
        img_dir = dataset_dir / "images" / split_name
        lbl_dir = dataset_dir / "labels" / split_name
        if not img_dir.exists():
            continue

        images = sorted(
            p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for src_img in images:
            src_lbl = lbl_dir / f"{src_img.stem}.txt"
            if not src_lbl.exists():
                continue

            raw_text = src_lbl.read_text(encoding="utf-8")
            clean_lines, file_in, issues = _sanitize_label_lines(
                filename=f"{split_name}/{src_lbl.name}",
                raw_text=raw_text,
                nc=nc,
                dup_iou_threshold=dup_iou_threshold,
            )

            pooled_stem = f"{split_name}_{src_img.stem}"
            dst_img = out_image_dir / f"{pooled_stem}{src_img.suffix.lower()}"
            dst_lbl = out_label_dir / f"{pooled_stem}.txt"
            shutil.copy2(src_img, dst_img)
            content = ("\n".join(clean_lines) + "\n") if clean_lines else ""
            dst_lbl.write_text(content, encoding="utf-8")

            images_pooled += 1
            labels_pooled += 1
            total_kept += len(clean_lines)
            removed_boxes += file_in - len(clean_lines)
            for issue in issues:
                issue_counts[issue.reason] = issue_counts.get(issue.reason, 0) + 1

    return PoolResult(
        images_pooled=images_pooled,
        labels_pooled=labels_pooled,
        total_boxes_kept=total_kept,
        removed_boxes=removed_boxes,
        issue_counts=issue_counts,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit/clean YOLO labels and optionally pool splits."
    )
    parser.add_argument("--label-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--pool-dataset", type=Path, default=None)
    parser.add_argument("--pool-images-out", type=Path, default=None)
    parser.add_argument("--pool-labels-out", type=Path, default=None)
    parser.add_argument("--nc", type=int, default=7)
    parser.add_argument("--out-report", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.pool_dataset is not None:
        if args.pool_images_out is None or args.pool_labels_out is None:
            raise SystemExit(
                "--pool-images-out and --pool-labels-out are required with --pool-dataset"
            )
        result = pool_split_dataset(
            dataset_dir=args.pool_dataset,
            out_image_dir=args.pool_images_out,
            out_label_dir=args.pool_labels_out,
            nc=args.nc,
        )
        if args.out_report is not None:
            args.out_report.parent.mkdir(parents=True, exist_ok=True)
            args.out_report.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        print(result.model_dump_json(indent=2))
        return 0

    if args.label_dir is None:
        raise SystemExit("Provide either --label-dir or --pool-dataset.")

    report = audit_and_clean_labels(label_dir=args.label_dir, out_dir=args.out_dir, nc=args.nc)
    if args.out_report is not None:
        args.out_report.parent.mkdir(parents=True, exist_ok=True)
        args.out_report.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(
        f"files={report.files_checked} boxes_in={report.total_boxes_in} "
        f"kept={report.total_boxes_kept} removed={report.removed_boxes} "
        f"issues={report.issue_counts}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
