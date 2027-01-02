# KBO Baseball CV v2

Data-centric computer vision pipeline, leakage-free benchmark, downstream pitch mechanics analysis, and FastAPI Canvas inspector for KBO baseball broadcasts.

## Architecture (Phases 0–4)

```text
kbo-baseball-cv-v2/
├── configs/
│   ├── classes.yaml                     # 7 canonical classes, eval IoU, broadcast UI zones
│   └── experiments/                     # exp1..exp5 YAML configs (YOLOv8m, YOLO11m, RT-DETR-L)
├── src/kbo_cv/
│   ├── data/
│   │   ├── leakage_audit.py             # Phase 0: timestamp + 64-bit dHash leakage audit
│   │   ├── group_split.py               # Phase 0: Union-Find game/session/dHash group split
│   │   ├── augmentations.py             # Phase 0: synthetic netting, motion blur, UI mask
│   │   ├── clean_labels.py              # Phase 1: label sanitizer & collision-safe pooler
│   │   ├── extract_frames.py            # Phase 1: video sampler + dHash deduplication
│   │   ├── auto_label.py                # Phase 1: Teacher pseudo-labeling + NMS + UI filter
│   │   └── active_learning.py           # Phase 1: uncertainty + role-competition AL selector
│   ├── models/
│   │   ├── evaluate.py                  # Phase 0: TIDE-style error breakdown & CM
│   │   ├── role_refiner.py              # Phase 2: dynamic uniform-anchor runner/infielder refiner
│   │   ├── train.py                     # Phase 2: YOLOv8 / YOLO11 / RT-DETR unified runner
│   │   └── export_bench.py              # Phase 3: ONNX / TensorRT export & latency/FPS bench
│   ├── pitch_analysis/
│   │   ├── pitch_view_filter.py         # Phase 4: center-field pitch broadcast clip segmenter
│   │   ├── pose_release.py              # Phase 4: scale/translation-invariant 2D pose release
│   │   └── overlay.py                   # Phase 4: release-aligned Ghost Overlay & H.264 ffmpeg
│   └── app/
│       ├── config.py / schemas.py       # Env-driven settings & Pydantic v2 contracts
│       ├── database.py                  # SQLite repository (parameterized queries, WAL)
│       ├── inference.py                 # Safe upload validation & pluggable backends
│       ├── jobs.py                      # ThreadPool async video jobs + SSE progress stream
│       ├── studio_data.py               # Verified pitch demo & ops telemetry providers
│       └── main.py                      # FastAPI app factory & SPA static serving
├── frontend/                            # KBO Vision Studio (React 19 + TS + Tailwind v4)
│   └── src/components/                  # Tactical HUD, Pitch Lab, Archive, Model Ops
├── templates/index.html                 # Legacy Bootstrap fallback template
├── notebooks/
│   ├── 01_phase0_audit_and_baseline.ipynb
│   ├── 02_train_and_ablation.ipynb
│   └── 03_bench_and_pitch_pose.ipynb
├── Dockerfile                           # 2-stage Node 22 + non-root Python 3.11 + FFmpeg
└── .github/workflows/ci.yml             # Ruff + pytest (>=80%) + frontend tsc/vite CI
```

## Quickstart (Local CPU)

```bash
# 1) Backend API
uv venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -e ".[dev,app]"
.venv/Scripts/pytest -v --cov=kbo_cv --cov-report=term-missing

# 2) KBO Vision Studio Frontend (React 19 + TypeScript + Tailwind v4)
cd frontend && npm ci && npm run build && cd ..

# 3) Run Unified Service (serves built SPA + API on one port)
.venv/Scripts/uvicorn kbo_cv.app.main:create_app --factory --port 8000
```

> Legacy v1-vs-v2 comparison remains available via `POST /api/compare` (and `templates/index.html` fallback), while the main KBO Vision Studio SPA focuses on club/broadcast production workflows.

## Hybrid Local (CPU) + Colab (T4 GPU) Workflow

1. **Local CPU**: develop modules, run `pytest` & `ruff`, inspect datasets, run the FastAPI + Canvas UI (works gracefully in `demo_no_weights` mode or with exported ONNX CPU weights).
2. **Google Colab T4 GPU**: run `notebooks/01..03` to evaluate v1 `best.pt`, train `exp1..exp5`, benchmark `ONNX`/`TensorRT FP16`, and run `YOLO11-Pose` pitch release-point analysis.

## Key Verified Results (Local + Google Colab Tesla T4)

Full tables and honest failure analysis in [docs/experiments.md](docs/experiments.md).

### 1. Data Hygiene & Leakage Elimination (`v1 → v2`)
- v1 dataset (`337` images, `1,130` boxes) had **1 invalid `class_id=8` box** (`train/209.txt:2`), cross-split filename collisions (`68`), and **54 cross-split `dHash<=8` near-duplicate pairs (59 leaked frames, 17.5%)**.
- `clean_labels --pool-dataset` + `group_split --hamming-threshold 8` reduced both to **0 invalid labels** and **0 leaked frames (0.0%)** (`train=234 / val=54 / test=49`, `264` atomic groups).

### 2. Controlled Ablation (`DS_V2/test`, 49 imgs, 141 GT, `0.0%` leakage)

| Experiment | Change | **mAP@50** | Mean Prec | Mean Rec | ClsErr | BgFP (UI) | FN |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp1_yolov8m_clean` | YOLOv8m, clean Group Split | 0.7694 | 0.7426 | 0.8200 | 26 | 12 (2) | 25 |
| `exp2_yolov8m_netting` | + synthetic netting & motion blur | **0.8113** | 0.7718 | 0.8059 | 26 | **7 (0)** | 27 |
| `exp3_yolov8m_ui_mask` | + broadcast UI mask aug | 0.7940 | **0.8040** | 0.8126 | **24** | **7 (0)** | 25 |
| `exp4_yolo11m` | YOLO11m (20.0M params) | 0.7391 | 0.7461 | 0.7805 | 31 | **4 (0)** | 30 |
| **`exp5_rtdetr_l`** | **RT-DETR-L (NMS-free Transformer)** | **0.8499** | 0.7157 | **0.8870** | 31 | 13 (6) | **17** |

### 3. Tesla T4 Inference Optimization (`exp3_yolov8m_ui_mask`, `640×640`, batch=1)

| Runtime / Precision | Device | Mean (ms) | P95 (ms) | **FPS** |
| :--- | :--- | ---: | ---: | ---: |
| PyTorch FP32 | Tesla T4 | 24.79 | 25.29 | 40.3 |
| ONNX Runtime FP32 | GPU (CUDA) | 25.35 | 25.77 | 39.5 |
| ONNX Runtime FP32 | CPU | 939.32 | 1359.59 | 1.1 |
| **TensorRT FP16** | **Tesla T4** | **8.38** | **11.68** | **119.4 (2.96×)** |

### 4. Real KBO Pitch Release Analysis & Ghost Overlay (Colab T4)

End-to-end execution on KBO official footage (`@KBO1982`, [`p55O9v1xKRI`](https://www.youtube.com/watch?v=p55O9v1xKRI), `854×480`, `30 fps`, `220.4 s`, raw MP4 kept out of git on Google Drive):
- **Pitch-View Segmentation**: `exp3_yolov8m_ui_mask` automatically detected **7** center-field broadcast pitch segments.
- **Pitcher-Matched Pose & Same-Camera Pairing**: IoU pitcher matching (`select_pitcher_keypoints`) + `yolo11m-pose.pt` + minimum `background_mse` (`193.89`) paired `Seg 00` (`33.0–35.3 s`) and `Seg 01` (`56.2–59.1 s`).
- **Release Metrics**: Clip A **`arm_slot = 48.66°`** (`rel=44`, `x=+0.82`, `y=+1.99`) vs Clip B **`arm_slot = 43.46°`** (`rel=43`, `x=+1.05`, `y=+2.05`), delta **`dArm = -5.20°`**.
- **Output**: H.264 `+faststart` `pitch_ghost_overlay.mp4` (`26` aligned frames, `125,265 B` on Drive) and 3-panel comparison below:

![Real KBO Pitch Release Comparison and Ghost Overlay](docs/assets/pitch_ghost_release_comparison.png)
