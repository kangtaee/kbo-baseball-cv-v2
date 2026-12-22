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
│       └── main.py                      # FastAPI app factory
├── templates/index.html                 # Canvas dynamic overlay, v1-vs-v2 compare, async jobs
├── notebooks/
│   ├── 01_phase0_audit_and_baseline.ipynb
│   ├── 02_train_and_ablation.ipynb
│   └── 03_bench_and_pitch_pose.ipynb
├── Dockerfile                           # Non-root Python 3.11 + FFmpeg container
└── .github/workflows/ci.yml             # Ruff + pytest (>=80% coverage) CI
```

## Quickstart (Local CPU)

```bash
uv venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -e ".[dev,app]"
.venv/Scripts/pytest -v --cov=kbo_cv --cov-report=term-missing
.venv/Scripts/uvicorn kbo_cv.app.main:app --reload
```

## Hybrid Local (CPU) + Colab (T4 GPU) Workflow

1. **Local CPU**: develop modules, run `pytest` & `ruff`, inspect datasets, run the FastAPI + Canvas UI (works gracefully in `demo_no_weights` mode or with exported ONNX CPU weights).
2. **Google Colab T4 GPU**: run `notebooks/01..03` to evaluate v1 `best.pt`, train `exp1..exp5`, benchmark `ONNX`/`TensorRT FP16`, and run `YOLO11-Pose` pitch release-point analysis.

## Key Verified Local Findings (v1 → v2 Phase 1 Cleanup)

See [docs/experiments.md](docs/experiments.md) for full tables.
- v1 dataset (`337` images, `1,130` boxes) had **1 invalid `class_id=8` box** (`train/209.txt:2`), stripped timestamps with cross-split filename collisions, and **54 cross-split `dHash<=8` near-duplicate pairs (59 leaked frames, 17.5%)**.
- Running `clean_labels --pool-dataset` + `group_split --hamming-threshold 8` eliminates both defects cleanly (**0 invalid labels**, **0 cross-split leaked frames**).
