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

## Controlled Ablation Table (Exp-0 to Exp-4)

| Exp | Change (Single Variable) | mAP@50 | Mean Prec | Mean Rec | `runner` Prec | ClsErr | LocErr | DupErr | BgFP (UI) | Missed FN |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Exp-0** | v1 Baseline (`YOLOv8m`, random split) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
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
