# Experiment Log

All **v2** experiments (`Exp-1` to `Exp-5` and `role_refiner` post-processing) are trained and evaluated on the **exact same frozen, leakage-free Group Split dataset (`DS_V2`)** using `python -m kbo_cv.models.evaluate` (`conf_threshold=0.25`, `iou_pos=0.50`, `iou_bg=0.10`).

---

## 1. v1 Dataset Summary & Quality Audit (Measured Locally)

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
- **Out-of-range class label**: 1 bounding box in `labels/train/209.txt:2` uses invalid `class_id = 8` (outside `nc=7`, valid IDs `0..6`).
- **Timestamp stripping & basename collisions**: Split images were renamed to sequential `1.png..N.png` per split (`with_timestamp=0`), causing `68` overlapping filenames between `train` & `val` and `34` between `train` & `test` / `val` & `test`.

## 2. Phase 1 Cleanup & Leakage-Free Re-Split Proof (v1 → v2)

| Metric | v1 Raw Dataset | v2 Cleaned Group Split (`DS_V2`) | Delta |
| :--- | ---: | ---: | ---: |
| Total images | 337 | 337 | 0 |
| Split counts (`train / val / test`) | `235 / 68 / 34` | `234 / 54 / 49` | `264` atomic groups |
| Total labeled boxes | 1,130 | 1,129 | -1 (`class_id=8` removed) |
| Invalid class IDs (`>= 7`) | **1** (`train/209.txt:2`) | **0** | **-100%** |
| Cross-split basename collisions | `68` (`train∩val`) | **0** (split-prefixed) | **-100%** |
| Flagged `dHash<=8` cross-split pairs | **54** | **0** | **-100%** |
| Leaked unique frames | **59 (17.5%)** | **0 (0.0%)** | **-17.5%p** |

Top worst v1 cross-split near-duplicate pairs (among top 50: `train↔val`: 28, `test↔train`: 18, `test↔val`: 4):
- `test/6.png` ↔ `val/6.png` (dHash distance = **2**)
- `train/182.png` ↔ `val/52.png` (dHash distance = **2**)
- `train/73.png` ↔ `val/17.png` (dHash distance = **2**)

---

## 3. v1 Baseline TIDE Evaluation (`Exp-0`, Measured on Colab)

Evaluated via `notebooks/01_phase0_audit_and_baseline.ipynb` using Drive `runs/style/weights/best.pt` on its **original** v1 splits (`val`: 68 imgs / 209 GT, `test`: 34 imgs / 98 GT).

| Split | GT | mAP@50 | Mean Prec | Mean Rec | `runner` Prec | ClsErr | LocErr | BothErr | DupErr | BgFP (UI) | FN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 `val` | 209 | **0.815** | 0.803 | 0.815 | **0.500** | **27** | 5 | 4 | 0 | **10 (6)** | 37 |
| v1 `test` | 98 | **0.770** | 0.791 | 0.811 | **0.615** | **14** | 2 | 0 | 0 | **5 (5)** | 17 |

- **Class confusion dominates localization error**: `val` has **27 `ClsErr` vs 5 `LocErr` (5.4×)**; `test` has **14 `ClsErr` vs 2 `LocErr` (7.0×)**.
- **Broadcast UI zones drive background FPs**: **6/10 (60%)** of `val` BgFPs and **5/5 (100%)** of `test` BgFPs lie inside `DEFAULT_UI_ZONES`.
- *(Note on `Exp-0` on `DS_V2/test`)*: Running v1 `best.pt` directly on `DS_V2/test` yields an artificially inflated `mAP@50 = 0.955` solely because `DS_V2` re-pooled the original v1 dataset, meaning most `DS_V2/test` frames had already been memorized inside v1's `train` split. Therefore **`Exp-0` is NOT compared directly against `Exp-1..5` on `DS_V2/test`**.

---

## 4. Controlled Ablation Results (`Exp-1` to `Exp-5`, Measured on Colab Tesla T4)

All 5 models trained for `50` epochs at `imgsz=640`, `seed=42`, `amp=True` on `DS_V2` (`train=234` orig, `0.0%` cross-split leakage).

### 4.1 Validation Set (`DS_V2/val`, 54 images, 209 GT — Ultralytics `val`)

| Exp | Model / Single Change | Train Imgs | Prec | Rec | **mAP@50** | **mAP@50-95** | `runner` AP@50 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp1_yolov8m_clean` | YOLOv8m, clean Group Split | 234 | 0.844 | 0.808 | **0.857** | 0.530 | 0.582 |
| `exp2_yolov8m_netting` | + synthetic netting (`0.35`) & motion blur (`0.25`) | 352 | **0.895** | 0.808 | **0.874** (+0.017) | 0.524 | 0.573 |
| `exp3_yolov8m_ui_mask` | + broadcast UI mask aug (`0.30`) | 382 | 0.880 | **0.836** | **0.881** (+0.024) | 0.528 | **0.675** (+0.093) |
| `exp4_yolo11m` | YOLO11m (20.0M params, 67.8 GFLOPs) | 382 | 0.795 | 0.817 | 0.832 | 0.514 | 0.508 |
| **`exp5_rtdetr_l`** | **RT-DETR-L (32.0M params, NMS-free, batch=8)** | 382 | 0.861 | **0.866** | **0.889** (+0.032) | **0.560** (+0.030) | 0.613 |

### 4.2 Held-Out Test Set (`DS_V2/test`, 49 images, 141 GT — TIDE Evaluator)

| Exp | **mAP@50** | Mean Prec | Mean Rec | `runner` Prec | ClsErr | LocErr | BothErr | DupErr | BgFP (UI) | FN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp1_yolov8m_clean` | 0.7694 | 0.7426 | 0.8200 | **0.6667** | 26 | 2 | 3 | 0 | 12 (2) | 25 |
| `exp2_yolov8m_netting` | **0.8113** | 0.7718 | 0.8059 | 0.5238 | 26 | 3 | 0 | 0 | **7 (0)** | 27 |
| `exp3_yolov8m_ui_mask` | 0.7940 | **0.8040** | 0.8126 | 0.6000 | **24** | **1** | 2 | 0 | **7 (0)** | 25 |
| `exp3_yolov8m_ui_mask + refiner` | 0.7285 | 0.7923 | 0.7411 | 0.5789 | 23 | 1 | 2 | 0 | 7 (0) | 38 |
| `exp4_yolo11m` | 0.7391 | 0.7461 | 0.7805 | 0.4706 | 31 | 2 | 4 | 0 | **4 (0)** | 30 |
| `exp4_yolo11m + refiner` | 0.6862 | 0.7561 | 0.7229 | 0.5333 | 28 | 1 | 4 | 0 | 4 (0) | 41 |
| **`exp5_rtdetr_l`** | **0.8499** | 0.7157 | **0.8870** | 0.4333 | 31 | 6 | 0 | 3 | 13 (6) | **17** |
| `exp5_rtdetr_l + refiner` | 0.7927 | 0.7247 | 0.8201 | 0.4444 | 30 | 6 | 0 | 3 | **7 (0)** | 29 |

### 4.3 Key Scientific Takeaways (Including Honest Negative Results)
1. **Domain augmentation delivers measurable generalization gains**: On `DS_V2/test`, synthetic netting + motion blur (`exp2`) raised `mAP@50` by **+0.042** (`0.769 → 0.811`) and dropped UI `BgFP` from `2 → 0`; adding UI-mask aug (`exp3`) pushed Mean Precision to **0.804** (`+0.061` vs `exp1`) with `LocErr=1` and `UI BgFP=0`.
2. **NMS-free Transformer (`exp5_rtdetr_l`) wins accuracy by a wide margin**: `+0.081` `mAP@50` over `exp1` (`0.769 → 0.850`), `Recall=0.887`, `outfielder` AP@50=`0.893`, cutting missed FN from `25 → 17`. Trade-off: `43.0 ms` vs `24.8 ms` PyTorch latency.
3. **Why global `role_refiner --suppress-ui-zones` underperformed (negative result)**:
   - `flipped_roles = 0` on all 3 runs because `refine_yolo_prediction_dir` pooled **mixed KBO games** (different team uniforms!) into a single global defense/offense color anchor, collapsing distinct jerseys toward neutral gray. **Next fix**: scope anchors *per-game/per-clip* rather than globally.
   - **Hard post-hoc UI ROI suppression hurt recall** (`judge` FN `4 → 10`, `infielder` FN `5 → 9`, `exp3` `mAP@50` `0.794 → 0.729`) because real players occasionally stand inside the lower-left/left broadcast zones during zoomed shots. **Key lesson**: UI-zone *training augmentation* (`exp3`: `0` UI BgFPs with full recall) strictly dominates hard post-hoc box deletion.

---

## 5. Model Architecture & Inference Optimization Benchmark (Measured on Colab Tesla T4)

Settings: `imgsz=640`, `batch=1`, warm-up `15` runs + `60` timed runs (`5`/`20` for CPU ONNX). Backed up at Drive `v2_phase34_outputs/bench_t4_summary.json` and `exp3_yolov8m_ui_mask.onnx`.

| Model | Runtime | Precision | Device | Batch | Mean (ms) | P50 (ms) | P95 (ms) | **FPS** | `DS_V2/test` mAP@50 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp3_yolov8m_ui_mask` | PyTorch | FP32 | Tesla T4 | 1 | 24.79 | 24.80 | 25.29 | 40.3 | 0.7940 |
| `exp4_yolo11m` | PyTorch | FP32 | Tesla T4 | 1 | 25.71 | 25.69 | 26.10 | 38.9 | 0.7391 |
| `exp5_rtdetr_l` | PyTorch | FP32 | Tesla T4 | 1 | 43.03 | 42.64 | 46.38 | 23.2 | **0.8499** |
| `exp3_yolov8m_ui_mask` | ONNX Runtime | FP32 | GPU (CUDA) | 1 | 25.35 | 25.30 | 25.77 | 39.5 | — |
| `exp3_yolov8m_ui_mask` | ONNX Runtime | FP32 | CPU | 1 | 939.32 | 790.08 | 1359.59 | 1.1 | — |
| **`exp3_yolov8m_ui_mask`** | **TensorRT** | **FP16** | **Tesla T4** | **1** | **8.38** | **8.00** | **11.68** | **119.4** | *(2.96× vs PyTorch FP32)* |

---

## 6. Real KBO Broadcast Pitch Pose & Release-Aligned Ghost Overlay (Colab T4)

Executed end-to-end via `notebooks/03_bench_and_pitch_pose.ipynb` on a real KBO broadcast highlight video (raw MP4 kept out of git and stored on Google Drive under `KBO_image_analytics_projcet_folder/v2_phase34_inputs/` & `v2_phase34_outputs/`).

- **Source Footage**: KBO official channel (`@KBO1982`), `"[한화 vs 두산] ERA · 탈삼진 1위 두산 곽빈의 압도적인 10K 무실점 피칭 모먼트 | 8.11"` — [YouTube (`p55O9v1xKRI`)](https://www.youtube.com/watch?v=p55O9v1xKRI)
- **Video Specs**: `854×480`, `30.00 fps`, `220.4 s` (`6,612` frames), scanned with `stride=2`
- **Models**: `exp3_yolov8m_ui_mask` (pitch-view segmentation & pitcher bbox) + `yolo11m-pose.pt` (COCO-17 keypoints)
- **Detected Pitch-View Segments**: **7** contiguous center-field broadcast segments (`Seg 00`–`Seg 06`)
- **Selected Same-Camera Pair**: `Seg 00` (`33.0–35.3 s`, vs 3. 문현빈) & `Seg 01` (`56.2–59.1 s`, vs 4. 강백호), **`background_mse = 193.89`**

### 6.1 Release Metrics (`Clip A` vs `Clip B`, Torso-Length Normalized)

| Metric | Clip A (`Seg 00`, `33.0–35.3s`) | Clip B (`Seg 01`, `56.2–59.1s`) | Delta (`B - A`) |
| :--- | ---: | ---: | ---: |
| Valid / total frames | `61 / 68` | `71 / 86` | — |
| `throwing_hand` | `right` | `right` | — |
| `release_frame_index` | `44` | `43` | `-1` |
| `release_time_sec` | `1.4667` | `1.4333` | `-0.0334` |
| `release_x` (torso lengths) | `+0.8200` | `+1.0457` | `+0.2257` |
| `release_y` (torso lengths) | `+1.9915` | `+2.0535` | `+0.0620` |
| `arm_slot_deg` | **`48.66°`** | **`43.46°`** | **`-5.20°`** |
| `peak_wrist_speed` (torso/s) | `23.4804` | `26.4244` | `+2.9440` |

### 6.2 Exported H.264 Artifacts (Google Drive `v2_phase34_outputs/`)

| File | Format / Specs | Size |
| :--- | :--- | ---: |
| `pitch_clip_a.mp4` | H.264 (`libx264`, `yuv420p`, `+faststart`), `68` frames | `246,747 B` |
| `pitch_clip_b.mp4` | H.264 (`libx264`, `yuv420p`, `+faststart`), `86` frames | `297,021 B` |
| **`pitch_ghost_overlay.mp4`** | H.264 (`libx264`, `yuv420p`, `+faststart`), **`26` release-aligned frames** | **`125,265 B`** |
| `pitch_ghost_release_comparison.png` | 3-panel RGB PNG (`panel_width=420`) | `346,003 B` |
| `pitch_release_summary.json` | Structured JSON summary | `1,614 B` |

![Pitch A, 50/50 Release-Aligned Ghost Overlay, and Pitch B comparison](assets/pitch_ghost_release_comparison.png)

### 6.3 Engineering Notes (Iterative Visual Debugging)
1. **Multi-person pitcher matching (`select_pitcher_keypoints`)**: Center-field KBO shots contain 4 visible people (`pitcher`, `batter`, `catcher`, `judge`). Matching YOLO-Pose boxes to the KBO detector's `pitcher` box via IoU (`min_iou=0.20`) eliminated batter/catcher mis-selection.
2. **Same-camera MSE pairing**: Choosing the pair with identical `throwing_hand`, time gap >= `3.0 s`, and minimum `64×36` median-background MSE locked both clips onto the exact same mound/board framing (`background_mse = 193.89`).
3. **Catching follow-through domination via visual inspection (Before → After)**: The first heuristic (`speed + 2.5 * elevation_bonus + 1.5 * extension`) allowed unbounded wrist speed spikes (`46.9–60.9` torso/s) during follow-through to dominate, picking **`Seg 00: rel=55, arm=-74.9°`** and **`Seg 01: rel=53, arm=-88.1°`** (arm already swung below the shoulder). Gating candidates to near/above-shoulder frames (`wy - sy >= -0.10`, with submarine fallback) and bounding speed via `math.log1p(min(speed, 25.0))` shifted detection `10–11` frames earlier to the true release instant (**`48.7°` / `43.5°`**, and 6 of 7 segments within `36.8°–52.3°`).
