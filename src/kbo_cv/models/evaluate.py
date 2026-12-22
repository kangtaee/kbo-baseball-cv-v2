"""TIDE-style object detection evaluator for YOLO normalized labels/predictions."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from kbo_cv.constants import CLASS_NAMES, DEFAULT_UI_ZONES


@dataclass(frozen=True)
class _Box:
    cls_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 1.0

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)


class ErrorBreakdown(BaseModel):
    """TIDE-style discrete error decomposition for detections at a conf threshold."""

    tp: int = 0
    class_error: int = 0
    loc_error: int = 0
    both_error: int = 0
    dup_error: int = 0
    bg_fp: int = 0
    ui_bg_fp: int = 0
    missed_fn: int = 0


class ClassMetrics(BaseModel):
    """Per-class detection metrics and error breakdown."""

    class_id: int
    class_name: str
    gt_count: int
    pred_count: int
    precision: float
    recall: float
    f1: float
    ap50: float
    errors: ErrorBreakdown = Field(default_factory=ErrorBreakdown)


class EvaluationReport(BaseModel):
    """Complete evaluation report across all classes."""

    num_images: int
    iou_pos: float
    iou_bg: float
    conf_threshold: float
    map50: float
    mean_precision: float
    mean_recall: float
    total_errors: ErrorBreakdown
    per_class: list[ClassMetrics]
    confusion_matrix: list[list[int]]
    confusion_labels: list[str]

    def to_markdown_table(self) -> str:
        """Format per-class metrics and TIDE errors as a Markdown table."""
        lines = [
            (
                "| Class | GT | Prec | Rec | F1 | AP@50 | TP | ClsErr | LocErr | "
                "DupErr | BgFP (UI) | FN |"
            ),
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for cm in self.per_class:
            e = cm.errors
            lines.append(
                f"| {cm.class_name} | {cm.gt_count} | {cm.precision:.3f} | {cm.recall:.3f} | "
                f"{cm.f1:.3f} | {cm.ap50:.3f} | {e.tp} | {e.class_error} | {e.loc_error} | "
                f"{e.dup_error} | {e.bg_fp} ({e.ui_bg_fp}) | {e.missed_fn} |"
            )
        te = self.total_errors
        lines.append(
            f"| **ALL / MEAN** | {sum(c.gt_count for c in self.per_class)} | "
            f"{self.mean_precision:.3f} | {self.mean_recall:.3f} | - | **{self.map50:.3f}** | "
            f"{te.tp} | {te.class_error} | {te.loc_error} | {te.dup_error} | "
            f"{te.bg_fp} ({te.ui_bg_fp}) | {te.missed_fn} |"
        )
        return "\n".join(lines)


def _xywh_to_xyxy(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float]:
    hw, hh = 0.5 * w, 0.5 * h
    return (cx - hw, cy - hh, cx + hw, cy + hh)


def _iou(box_a: _Box, box_b: _Box) -> float:
    ix1 = max(box_a.x1, box_b.x1)
    iy1 = max(box_a.y1, box_b.y1)
    ix2 = min(box_a.x2, box_b.x2)
    iy2 = min(box_a.y2, box_b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a.x2 - box_a.x1) * max(0.0, box_a.y2 - box_a.y1)
    area_b = max(0.0, box_b.x2 - box_b.x1) * max(0.0, box_b.y2 - box_b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _in_ui_zone(
    box: _Box,
    ui_zones: dict[str, tuple[float, float, float, float]],
) -> bool:
    cx, cy = box.cx, box.cy
    for x1, y1, x2, y2 in ui_zones.values():
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            return True
    return False


def _load_gt_file(path: Path) -> list[_Box]:
    if not path.exists():
        return []
    boxes: list[_Box] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, w, h = (float(parts[i]) for i in range(1, 5))
        x1, y1, x2, y2 = _xywh_to_xyxy(cx, cy, w, h)
        boxes.append(_Box(cls_id=cls_id, x1=x1, y1=y1, x2=x2, y2=y2, conf=1.0))
    return boxes


def _load_pred_file(path: Path, pred_format: str = "cls_xywh_conf") -> list[_Box]:
    if not path.exists():
        return []
    boxes: list[_Box] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 6:
            continue
        cls_id = int(float(parts[0]))
        if pred_format == "cls_xywh_conf":
            cx, cy, w, h, conf = (float(parts[i]) for i in range(1, 6))
        elif pred_format == "cls_conf_xywh":
            conf, cx, cy, w, h = (float(parts[i]) for i in range(1, 6))
        else:
            raise ValueError(f"Unsupported pred_format: {pred_format}")
        x1, y1, x2, y2 = _xywh_to_xyxy(cx, cy, w, h)
        boxes.append(_Box(cls_id=cls_id, x1=x1, y1=y1, x2=x2, y2=y2, conf=conf))
    return boxes


def compute_ap_all_point(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute COCO/VOC all-point interpolated Average Precision."""
    if recalls.size == 0 or precisions.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    change_idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[change_idx + 1] - mrec[change_idx]) * mpre[change_idx + 1]))


def _compute_class_ap(
    gt_by_image: dict[str, list[_Box]],
    preds_by_image: dict[str, list[_Box]],
    cls_id: int,
    iou_pos: float,
) -> float:
    cls_preds: list[tuple[float, str, _Box]] = []
    gt_map: dict[str, list[_Box]] = {}
    matched_map: dict[str, list[bool]] = {}
    total_gt = 0

    for stem, gts in gt_by_image.items():
        cls_gts = [g for g in gts if g.cls_id == cls_id]
        gt_map[stem] = cls_gts
        matched_map[stem] = [False] * len(cls_gts)
        total_gt += len(cls_gts)

    for stem, preds in preds_by_image.items():
        for p in preds:
            if p.cls_id == cls_id:
                cls_preds.append((p.conf, stem, p))

    if total_gt == 0 or not cls_preds:
        return 0.0

    cls_preds.sort(key=lambda item: item[0], reverse=True)
    tp = np.zeros(len(cls_preds), dtype=np.float64)
    fp = np.zeros(len(cls_preds), dtype=np.float64)

    for idx, (_, stem, pred_box) in enumerate(cls_preds):
        gts = gt_map.get(stem, [])
        best_iou = 0.0
        best_gt_idx = -1
        for gt_idx, gt_box in enumerate(gts):
            score = _iou(pred_box, gt_box)
            if score > best_iou:
                best_iou = score
                best_gt_idx = gt_idx

        if best_gt_idx >= 0 and best_iou >= iou_pos and not matched_map[stem][best_gt_idx]:
            tp[idx] = 1.0
            matched_map[stem][best_gt_idx] = True
        else:
            fp[idx] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / total_gt
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    return compute_ap_all_point(recalls, precisions)


def _best_match(pred: _Box, gts: list[_Box], mask: list[bool]) -> tuple[float, int]:
    best_iou = 0.0
    best_idx = -1
    for idx, gt in enumerate(gts):
        if not mask[idx]:
            continue
        score = _iou(pred, gt)
        if score > best_iou:
            best_iou = score
            best_idx = idx
    return best_iou, best_idx


def evaluate_yolo_predictions(
    gt_dir: Path,
    pred_dir: Path,
    class_names: tuple[str, ...] = CLASS_NAMES,
    iou_pos: float = 0.50,
    iou_bg: float = 0.10,
    conf_threshold: float = 0.25,
    pred_format: str = "cls_xywh_conf",
    ui_zones: dict[str, tuple[float, float, float, float]] | None = None,
) -> EvaluationReport:
    """Evaluate YOLO predictions against ground truth with TIDE error breakdown."""
    zones = DEFAULT_UI_ZONES if ui_zones is None else ui_zones
    nc = len(class_names)
    bg_idx = nc

    stems = sorted(
        {p.stem for p in gt_dir.glob("*.txt")} | {p.stem for p in pred_dir.glob("*.txt")}
    )
    gt_by_image = {s: _load_gt_file(gt_dir / f"{s}.txt") for s in stems}
    preds_by_image = {
        s: _load_pred_file(pred_dir / f"{s}.txt", pred_format=pred_format) for s in stems
    }

    cm = np.zeros((nc + 1, nc + 1), dtype=int)
    per_class_errors = [ErrorBreakdown() for _ in range(nc)]
    gt_counts = [0] * nc
    pred_counts = [0] * nc

    for stem in stems:
        gts = gt_by_image[stem]
        for gt in gts:
            if 0 <= gt.cls_id < nc:
                gt_counts[gt.cls_id] += 1

        preds = sorted(
            (p for p in preds_by_image[stem] if p.conf >= conf_threshold and 0 <= p.cls_id < nc),
            key=lambda p: p.conf,
            reverse=True,
        )
        matched = [False] * len(gts)

        for pred in preds:
            pred_counts[pred.cls_id] += 1
            err = per_class_errors[pred.cls_id]

            same_unmatched = [
                (g.cls_id == pred.cls_id) and (not matched[i]) for i, g in enumerate(gts)
            ]
            same_matched = [(g.cls_id == pred.cls_id) and matched[i] for i, g in enumerate(gts)]
            diff_class = [g.cls_id != pred.cls_id for g in gts]
            same_any = [g.cls_id == pred.cls_id for g in gts]

            iou_su, idx_su = _best_match(pred, gts, same_unmatched)
            if idx_su >= 0 and iou_su >= iou_pos:
                matched[idx_su] = True
                err.tp += 1
                cm[pred.cls_id, pred.cls_id] += 1
                continue

            iou_sm, _ = _best_match(pred, gts, same_matched)
            if iou_sm >= iou_pos:
                err.dup_error += 1
                cm[pred.cls_id, bg_idx] += 1
                continue

            iou_dc, idx_dc = _best_match(pred, gts, diff_class)
            if idx_dc >= 0 and iou_dc >= iou_pos:
                err.class_error += 1
                true_cls = gts[idx_dc].cls_id
                if 0 <= true_cls < nc:
                    cm[pred.cls_id, true_cls] += 1
                else:
                    cm[pred.cls_id, bg_idx] += 1
                continue

            iou_sa, _ = _best_match(pred, gts, same_any)
            if iou_sa >= iou_bg:
                err.loc_error += 1
                cm[pred.cls_id, bg_idx] += 1
                continue

            if idx_dc >= 0 and iou_dc >= iou_bg:
                err.both_error += 1
                cm[pred.cls_id, bg_idx] += 1
                continue

            err.bg_fp += 1
            if _in_ui_zone(pred, zones):
                err.ui_bg_fp += 1
            cm[pred.cls_id, bg_idx] += 1

        for i, gt in enumerate(gts):
            if not matched[i] and 0 <= gt.cls_id < nc:
                per_class_errors[gt.cls_id].missed_fn += 1
                cm[bg_idx, gt.cls_id] += 1

    per_class_metrics: list[ClassMetrics] = []
    total_errors = ErrorBreakdown()
    for cls_id, name in enumerate(class_names):
        e = per_class_errors[cls_id]
        p_denom = pred_counts[cls_id]
        r_denom = gt_counts[cls_id]
        precision = e.tp / p_denom if p_denom > 0 else 0.0
        recall = e.tp / r_denom if r_denom > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        ap50 = _compute_class_ap(gt_by_image, preds_by_image, cls_id, iou_pos=iou_pos)

        per_class_metrics.append(
            ClassMetrics(
                class_id=cls_id,
                class_name=name,
                gt_count=gt_counts[cls_id],
                pred_count=pred_counts[cls_id],
                precision=round(precision, 4),
                recall=round(recall, 4),
                f1=round(f1, 4),
                ap50=round(ap50, 4),
                errors=e,
            )
        )
        for field_name in ErrorBreakdown.model_fields:
            cur_val = getattr(total_errors, field_name)
            setattr(total_errors, field_name, cur_val + getattr(e, field_name))

    active_classes = [c for c in per_class_metrics if c.gt_count > 0]
    map50 = float(np.mean([c.ap50 for c in active_classes])) if active_classes else 0.0
    mean_precision = (
        float(np.mean([c.precision for c in active_classes])) if active_classes else 0.0
    )
    mean_recall = float(np.mean([c.recall for c in active_classes])) if active_classes else 0.0

    return EvaluationReport(
        num_images=len(stems),
        iou_pos=iou_pos,
        iou_bg=iou_bg,
        conf_threshold=conf_threshold,
        map50=round(map50, 4),
        mean_precision=round(mean_precision, 4),
        mean_recall=round(mean_recall, 4),
        total_errors=total_errors,
        per_class=per_class_metrics,
        confusion_matrix=cm.tolist(),
        confusion_labels=[*class_names, "background"],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO predictions with TIDE-style error decomposition."
    )
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--iou-pos", type=float, default=0.50)
    parser.add_argument("--iou-bg", type=float, default=0.10)
    parser.add_argument("--conf-threshold", type=float, default=0.25)
    parser.add_argument(
        "--pred-format",
        choices=("cls_xywh_conf", "cls_conf_xywh"),
        default="cls_xywh_conf",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    report = evaluate_yolo_predictions(
        gt_dir=args.gt_dir,
        pred_dir=args.pred_dir,
        iou_pos=args.iou_pos,
        iou_bg=args.iou_bg,
        conf_threshold=args.conf_threshold,
        pred_format=args.pred_format,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"Saved evaluation report to {args.out}")
    print(report.to_markdown_table())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
