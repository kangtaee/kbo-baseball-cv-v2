# KBO Baseball CV v2

Data-centric computer vision pipeline for KBO baseball broadcast analysis.
Built as a principled engineering reboot of the v1 graduation project (`KBO_Baseball_image_analytics`), focusing on:

1. **Leakage-free evaluation** (`leakage_audit` + `group_split` by game/session & visual dHash)
2. **TIDE-style error decomposition** (separating `class_error`, `loc_error`, `dup_error`, `bg_fp / ui_bg_fp`, and `missed_fn`)
3. **Domain-specific KBO augmentations** (synthetic backstop netting, camera-pan motion blur, broadcast UI masking)
4. **Controlled ablations, model comparison & deployment optimization** (`YOLOv8m` vs `YOLO11m` vs `RT-DETR`, `ONNX` / `TensorRT FP16`)
5. **Downstream pitch analysis** (pitcher 2D pose release-point & ghost overlay showcase)

## Hybrid Local (CPU) + Colab (T4 GPU) Workflow

- **Local PC (CPU)**: module development, `pytest` unit tests, ONNX CPU demo server.
- **Google Colab (T4 GPU)**: training, auto-labeling, TensorRT FP16 benchmarking, and pose extraction via thin notebooks under `notebooks/` (copying data from Google Drive to `/content/kbo_work/` before running to avoid Drive I/O bottlenecks).

## Quickstart (Local CPU)

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"
uv run pytest -v
```

### CLI Tools (Phase 0)

```bash
# 1) Audit cross-split timestamp & perceptual dHash leakage
python -m kbo_cv.data.leakage_audit --dataset-dir path/to/dataset --out leakage_report.json

# 2) Build leakage-free game/session group splits
python -m kbo_cv.data.group_split --image-dir data/image --label-dir data/annotation --out-dir dataset_v2 --dry-run

# 3) Run TIDE-style evaluation on YOLO normalized GT & prediction .txt files
python -m kbo_cv.models.evaluate --gt-dir dataset/labels/val --pred-dir runs/val_pred/labels --out metrics.json
```

## Module Map

```text
kbo-baseball-cv-v2/
├── configs/
│   └── classes.yaml                     # 7 canonical classes, thresholds, broadcast UI zones
├── src/kbo_cv/
│   ├── constants.py                     # Shared constants & UI ROI coordinates
│   ├── data/
│   │   ├── leakage_audit.py             # Timestamp + dHash cross-split leakage auditor
│   │   ├── group_split.py               # Union-Find game/session group splitter
│   │   └── augmentations.py             # Synthetic netting, motion blur, UI masking
│   └── models/
│       └── evaluate.py                  # TIDE-style error breakdown & Confusion Matrix
├── notebooks/
│   └── 01_phase0_audit_and_baseline.ipynb
├── docs/
│   ├── roadmap.md                       # Phases 0–4 checklist
│   └── experiments.md                   # Ablation & benchmark log
└── tests/                               # pytest unit tests
```

## Experiment Results (Scaffold)

> Numbers will be populated after running Colab notebooks on the unseen Gold Test Set. See [docs/experiments.md](docs/experiments.md).

| Experiment | Description | mAP@50 | runner Prec | BgFP (UI) | Missed FN |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Exp-0 | v1 Baseline (`YOLOv8m`, random split) | TBD | TBD | TBD | TBD |
| Exp-1 | Group-Split + Active Learning data | TBD | TBD | TBD | TBD |
| Exp-2 | + Synthetic netting & motion blur aug | TBD | TBD | TBD | TBD |
| Exp-3 | + Broadcast UI masking / hard negatives | TBD | TBD | TBD | TBD |
| Exp-4 | + Dynamic uniform-anchor `role_refiner` | TBD | TBD | TBD | TBD |
