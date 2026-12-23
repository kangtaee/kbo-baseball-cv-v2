# Experiment Log

All experiments are evaluated on the **same frozen, leakage-free Gold Test Set** using `python -m kbo_cv.models.evaluate`.

## v1 Dataset Summary (Measured Locally)

Source: extracted v1 YOLO dataset (`337` images, `1,130` labeled bounding boxes; `train`: 235, `val`: 68, `test`: 34).

| ID | Class | Train | Val | Test | Total |
| :-: | :--- | ---: | ---: | ---: | ---: |
| 0 | `judge` | 167 | 44 | 18 | 229 |
| 1 | `batter` | 86 | 22 | 13 | 121 |
| 2 | `catcher` | 91 | 26 | 12 | 129 |
| 3 | `pitcher` | 120 | 27 | 19 | 166 |
| 4 | `infielder` | 172 | 42 | 13 | 227 |
| 5 | `outfielder` | 84 | 21 | 12 | 117 |
| 6 | `runner` | 102 | 27 | 11 | 140 |
| 8 | *(invalid)* | **1** | 0 | 0 | **1** |
| **Total** | | **823** | **209** | **98** | **1,130** |

### Key Data Quality Findings (v1)
- **Out-of-range class label**: 1 bounding box in `labels/train/` uses invalid `class_id = 8` (outside `nc=7`, valid IDs `0..6`).
- **Timestamp stripping & basename collisions**: Split images were renamed to sequential `1.png..N.png` per split (`with_timestamp=0`), producing `68` overlapping filenames between `train` & `val` and `34` between `train` & `test` / `val` & `test`.

## v1 Data Leakage Audit (Measured Locally)

Executed via `python -m kbo_cv.data.leakage_audit --dataset-dir dataset --time-threshold 5.0 --hamming-threshold 8 --out outputs/leakage_report_v1.json`.

| Split Counts | Cross Pairs Checked | Flagged Pairs | Timestamp Leaks (<=5s) | dHash Leaks (<=8) | Leaked Unique Frames |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train=235, val=68, test=34` | 26,282 | **54** | 0 *(timestamps stripped)* | **54** | **59 (17.5%)** |

Top worst cross-split near-duplicate pairs (among top 50: `train↔val`: 28, `test↔train`: 18, `test↔val`: 4):
- `test/6.png` ↔ `val/6.png` (dHash distance = **2**)
- `train/182.png` ↔ `val/52.png` (dHash distance = **2**)
- `train/73.png` ↔ `val/17.png` (dHash distance = **2**)
- `test/17.png` ↔ `train/86.png` (dHash distance = **3**)
- `test/5.png` ↔ `train/13.png` (dHash distance = **3**)
- `train/101.png` ↔ `val/22.png` (dHash distance = **3**)
- `train/182.png` ↔ `val/51.png` (dHash distance = **3**)
- `train/74.png` ↔ `val/17.png` (dHash distance = **3**)

## Phase 1 Cleanup & Leakage-Free Re-Split Proof (Measured Locally)

Executed locally via:
1. `python -m kbo_cv.data.clean_labels --pool-dataset dataset ...`
2. `python -m kbo_cv.data.group_split --hamming-threshold 8 ...`
3. `python -m kbo_cv.data.leakage_audit --dataset-dir outputs/dataset_v2_clean --hamming-threshold 8`

| Metric | v1 Raw Dataset | v2 Cleaned Group Split | Delta |
| :--- | ---: | ---: | ---: |
| Total images | 337 | 337 | 0 |
| Split counts (`train / val / test`) | `235 / 68 / 34` | `234 / 54 / 49` | 264 atomic groups |
| Total labeled boxes | 1,130 | 1,129 | -1 (`class_id=8` removed) |
| Invalid class IDs (`>= 7`) | **1** (`train/209.txt:2`) | **0** | **-100%** |
| Cross-split basename collisions | `68` (`train∩val`) | **0** (split-prefixed) | **-100%** |
| Flagged `dHash<=8` cross-split pairs | **54** | **0** | **-100%** |
| Leaked unique frames | **59 (17.5%)** | **0 (0.0%)** | **-17.5%p** |

## v1 Baseline TIDE Evaluation (`Exp-0`, Measured on Colab)

Evaluated via `notebooks/01_phase0_audit_and_baseline.ipynb` using Drive `runs/style/weights/best.pt` (`conf_threshold=0.25`, `iou_pos=0.50`, `iou_bg=0.10`).

### Validation Split (`val`, 68 images, 209 GT boxes)

| Class | GT | Prec | Rec | F1 | AP@50 | TP | ClsErr | LocErr | BothErr | DupErr | BgFP (UI) | FN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `judge` | 44 | 0.954 | 0.932 | 0.943 | 0.944 | 41 | 0 | 1 | 0 | 0 | 1 (0) | 3 |
| `batter` | 22 | 0.680 | 0.773 | 0.723 | 0.783 | 17 | 4 | 1 | 0 | 0 | 3 (3) | 5 |
| `catcher` | 26 | 0.864 | 0.731 | 0.792 | 0.788 | 19 | 1 | 0 | 1 | 0 | 1 (1) | 7 |
| `pitcher` | 27 | 0.926 | 0.926 | 0.926 | 0.913 | 25 | 2 | 0 | 0 | 0 | 0 (0) | 2 |
| `infielder` | 42 | 0.750 | 0.786 | 0.767 | 0.783 | 33 | 8 | 1 | 1 | 0 | 1 (0) | 9 |
| `outfielder` | 21 | 0.947 | 0.857 | 0.900 | 0.890 | 18 | 0 | 1 | 0 | 0 | 0 (0) | 3 |
| `runner` | 27 | **0.500** | 0.704 | 0.585 | 0.600 | 19 | **12** | 1 | 2 | 0 | 4 (2) | 8 |
| **ALL / MEAN** | 209 | 0.803 | 0.815 | - | **0.815** | 172 | **27** | 5 | 4 | 0 | **10 (6)** | 37 |

### Test Split (`test`, 34 images, 98 GT boxes)

| Class | GT | Prec | Rec | F1 | AP@50 | TP | ClsErr | LocErr | BothErr | DupErr | BgFP (UI) | FN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `judge` | 18 | 0.895 | 0.944 | 0.919 | 0.923 | 17 | 1 | 1 | 0 | 0 | 0 (0) | 1 |
| `batter` | 13 | 0.800 | 0.923 | 0.857 | 0.888 | 12 | 2 | 0 | 0 | 0 | 1 (1) | 1 |
| `catcher` | 12 | 1.000 | 0.833 | 0.909 | 0.833 | 10 | 0 | 0 | 0 | 0 | 0 (0) | 2 |
| `pitcher` | 19 | 1.000 | 0.895 | 0.944 | 0.895 | 17 | 0 | 0 | 0 | 0 | 0 (0) | 2 |
| `infielder` | 13 | **0.588** | 0.769 | 0.667 | 0.695 | 10 | **5** | 0 | 0 | 0 | 2 (2) | 3 |
| `outfielder` | 12 | 0.636 | 0.583 | 0.609 | **0.516** | 7 | 1 | 1 | 0 | 0 | 2 (2) | 5 |
| `runner` | 11 | **0.615** | 0.727 | 0.667 | 0.642 | 8 | **5** | 0 | 0 | 0 | 0 (0) | 3 |
| **ALL / MEAN** | 98 | 0.791 | 0.811 | - | **0.770** | 81 | **14** | 2 | 0 | 0 | **5 (5)** | 17 |

### Key Diagnostic Takeaways from `Exp-0`
- **Class confusion dominates localization error**: `val` has **27 `ClsErr` vs 5 `LocErr` (5.4x)**; `test` has **14 `ClsErr` vs 2 `LocErr` (7.0x)**, concentrated on `runner` (`val` Prec **0.500**) and `infielder` (`test` Prec **0.588**). Directly motivates `role_refiner.py` (dynamic team-uniform anchors).
- **Broadcast UI zones drive background FPs**: **6/10 (60%)** of `val` BgFPs and **5/5 (100%)** of `test` BgFPs lie inside `DEFAULT_UI_ZONES`! Directly motivates `BroadcastUIMaskTransform` + UI-zone suppression.
- **Small/distant outfielder drop on `test`**: `outfielder` AP@50 drops from `0.890` (`val`) to `0.516` (`test`).

## Controlled Ablation Table (Exp-0 to Exp-4)

| Exp | Change (Single Variable) | mAP@50 | Mean Prec | Mean Rec | `runner` Prec | ClsErr | LocErr | DupErr | BgFP (UI) | Missed FN |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Exp-0** | v1 Baseline (`YOLOv8m`, random split, `val`) | **0.815** | 0.803 | 0.815 | **0.500** | **27** | 5 | 0 | **10 (6)** | 37 |
| **Exp-0** | v1 Baseline (`YOLOv8m`, random split, `test`) | **0.770** | 0.791 | 0.811 | **0.615** | **14** | 2 | 0 | **5 (5)** | 17 |
| **Exp-1** | Group-Split + Active Learning dataset | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **Exp-2** | + Synthetic netting & motion blur aug | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **Exp-3** | + Broadcast UI masking & hard negatives | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **Exp-4** | + Dynamic uniform-anchor `role_refiner` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## Model Architecture & Export Benchmark

| Model | Runtime / Precision | Device | Latency (ms) | FPS | mAP@50 | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| YOLOv8m | PyTorch FP32 | Colab T4 | TBD | TBD | TBD | v1 architecture |
| YOLO11m | PyTorch FP32 | Colab T4 | TBD | TBD | TBD | |
| RT-DETR-L | PyTorch FP32 | Colab T4 | TBD | TBD | TBD | NMS-free |
| Best Model | ONNX Runtime FP32 | Local CPU | TBD | TBD | TBD | Local demo target |
| Best Model | TensorRT FP16 | Colab T4 | TBD | TBD | TBD | GPU deployment target |
