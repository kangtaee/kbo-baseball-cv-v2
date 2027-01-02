from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from kbo_cv.app.config import AppSettings
from kbo_cv.app.main import create_app
from kbo_cv.app.schemas import DetectionItem


class _StubDetector:
    def __init__(self, name: str, detections: list[DetectionItem]) -> None:
        self.name = name
        self.mode = "stub"
        self._detections = detections

    def predict_image(self, image_path: Path, conf: float = 0.25) -> list[DetectionItem]:
        return [d.model_copy() for d in self._detections if d.confidence >= conf]


def _make_png_bytes(color: tuple[int, int, int] = (50, 120, 60)) -> bytes:
    buf = BytesIO()
    Image.fromarray(np.full((80, 120, 3), color, dtype=np.uint8), mode="RGB").save(
        buf, format="PNG"
    )
    return buf.getvalue()


def _build_client(tmp_path: Path) -> TestClient:
    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "sample_1.png").write_bytes(_make_png_bytes())

    templates_dir = Path(__file__).resolve().parent.parent / "templates"
    settings = AppSettings(
        db_path=tmp_path / "test.db",
        storage_dir=tmp_path / "storage",
        templates_dir=templates_dir,
        samples_dir=samples,
        max_image_bytes=1024 * 1024,
        max_video_bytes=2 * 1024 * 1024,
    )
    v1_dets = [
        DetectionItem(
            class_id=6,
            class_name="runner",
            confidence=0.70,
            x1=0.02,
            y1=0.35,
            x2=0.14,
            y2=0.65,
            in_ui_zone=True,
        ),
        DetectionItem(
            class_id=3,
            class_name="pitcher",
            confidence=0.92,
            x1=0.40,
            y1=0.30,
            x2=0.55,
            y2=0.80,
            in_ui_zone=False,
        ),
    ]
    v2_dets = [
        DetectionItem(
            class_id=3,
            class_name="pitcher",
            confidence=0.95,
            x1=0.40,
            y1=0.30,
            x2=0.55,
            y2=0.80,
            in_ui_zone=False,
        )
    ]
    app = create_app(
        settings=settings,
        v1_detector=_StubDetector("v1:stub", v1_dets),
        v2_detector=_StubDetector("v2:stub", v2_dets),
    )
    return TestClient(app)


def test_health_index_and_samples_traversal_guard(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        page = client.get("/")
        assert page.status_code == 200
        assert "KBO Baseball CV v2" in page.text

        samples = client.get("/api/samples")
        assert samples.status_code == 200
        assert samples.json()[0]["name"] == "sample_1.png"

        assert client.get("/api/samples/sample_1.png").status_code == 200
        assert client.get("/api/samples/..%2Ftest.db").status_code == 404
        assert h.headers["x-content-type-options"] == "nosniff"
        assert h.headers["x-frame-options"] == "DENY"
        assert h.headers["referrer-policy"] == "same-origin"


def test_predict_validation_and_compare(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        # Invalid extension
        bad_ext = client.post(
            "/api/predict",
            files={"file": ("evil.exe", b"mz", "application/octet-stream")},
        )
        assert bad_ext.status_code == 400

        # Corrupted PNG bytes
        bad_img = client.post(
            "/api/predict",
            files={"file": ("broken.png", b"not-an-image", "image/png")},
        )
        assert bad_img.status_code == 400

        # Oversized image
        huge = client.post(
            "/api/predict",
            files={"file": ("huge.png", b"x" * (1024 * 1024 + 10), "image/png")},
        )
        assert huge.status_code == 413

        # Valid predict v1 vs compare
        png_bytes = _make_png_bytes()
        # Format/extension mismatch (PNG bytes uploaded as .jpg)
        mismatch = client.post(
            "/api/predict",
            files={"file": ("spoof.jpg", png_bytes, "image/jpeg")},
        )
        assert mismatch.status_code == 400

        pred = client.post(
            "/api/predict",
            files={"file": ("frame.png", png_bytes, "image/png")},
            data={"model_version": "v1", "conf": "0.25", "apply_ui_mask": "true"},
        )
        assert pred.status_code == 200
        # UI zone detection suppressed and latency reported
        assert len(pred.json()["detections"]) == 1
        assert pred.json()["inference_ms"] >= 0.0

        cmp_res = client.post(
            "/api/compare",
            files={"file": ("frame.png", png_bytes, "image/png")},
            data={"conf": "0.25"},
        )
        assert cmp_res.status_code == 200
        body = cmp_res.json()
        assert body["v1_ui_fp_count"] == 1
        assert body["v2_ui_fp_count"] == 0
        assert body["delta_ui_fp"] == -1


def test_experiments_crud_and_sql_injection_safety(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        payload = {
            "id": "exp-001",
            "original_filename": "'; DROP TABLE experiments; --.png",
            "image_url": "/static/uploads/abc123def456.png",
            "model_version": "v2",
            "detections": [],
        }
        # Reject external/traversal image_url
        bad_url = client.post(
            "/api/experiments",
            json={**payload, "image_url": "https://evil.example/x.png"},
        )
        assert bad_url.status_code == 422

        created = client.post("/api/experiments", json=payload)
        assert created.status_code == 201
        listed = client.get("/api/experiments")
        assert listed.status_code == 200
        assert len(listed.json()) == 1
        assert listed.json()[0]["original_filename"] == payload["original_filename"]

        deleted = client.delete("/api/experiments/exp-001")
        assert deleted.status_code == 204
        assert client.get("/api/experiments").json() == []
        assert client.delete("/api/experiments/missing").status_code == 404


def test_async_video_job_and_sse_stream(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        bad = client.post(
            "/api/jobs/video",
            files={"file": ("bad.txt", b"hello", "text/plain")},
        )
        assert bad.status_code == 400

        bad_magic = client.post(
            "/api/jobs/video",
            files={"file": ("fake.mp4", b"not-a-real-mp4-container", "video/mp4")},
        )
        assert bad_magic.status_code == 400

        resp = client.post(
            "/api/jobs/video",
            files={"file": ("clip.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        events = client.get(f"/api/jobs/{job_id}/events")
        assert events.status_code == 200
        assert "data:" in events.text
        assert "completed" in events.text

        status_res = client.get(f"/api/jobs/{job_id}")
        assert status_res.status_code == 200
        assert status_res.json()["status"] == "completed"
        assert client.get("/api/jobs/nonexistent").status_code == 404


def test_studio_endpoints_natural_samples_and_spa_serving(tmp_path: Path) -> None:
    samples = tmp_path / "samples"
    samples.mkdir()
    for name in ("10.png", "2.png", "1.png"):
        (samples / name).write_bytes(_make_png_bytes())

    frontend_dist = tmp_path / "frontend_dist"
    (frontend_dist / "assets").mkdir(parents=True)
    (frontend_dist / "index.html").write_text(
        "<!doctype html><html><head><title>KBO Vision Studio</title></head><body>SPA</body></html>",
        encoding="utf-8",
    )
    (frontend_dist / "assets" / "app.js").write_text("// stub", encoding="utf-8")

    pitch_demo = tmp_path / "pitch_demo"
    pitch_demo.mkdir()
    docs_assets = tmp_path / "docs_assets"
    docs_assets.mkdir()
    (docs_assets / "pitch_ghost_release_comparison.png").write_bytes(_make_png_bytes())

    settings = AppSettings(
        db_path=tmp_path / "studio.db",
        storage_dir=tmp_path / "storage",
        templates_dir=Path(__file__).resolve().parent.parent / "templates",
        samples_dir=samples,
        frontend_dist_dir=frontend_dist,
        pitch_demo_dir=pitch_demo,
        docs_assets_dir=docs_assets,
    )
    app = create_app(
        settings=settings,
        v1_detector=_StubDetector("v1:stub", []),
        v2_detector=_StubDetector("v2:stub", []),
    )

    with TestClient(app) as client:
        # SPA index and mounted asset served when frontend/dist exists
        root = client.get("/")
        assert root.status_code == 200
        assert "KBO Vision Studio" in root.text
        assert client.get("/assets/app.js").status_code == 200

        # Natural numeric ordering for sample frames
        sample_names = [item["name"] for item in client.get("/api/samples").json()]
        assert sample_names == ["1.png", "2.png", "10.png"]

        # Pitch demo summary + allowlisted media + traversal block
        demo = client.get("/api/pitch/demo")
        assert demo.status_code == 200
        body = demo.json()
        assert body["total_pitch_segments_found"] == 7
        assert body["clip_a"]["release"]["arm_slot_deg"] == 48.66
        assert body["media"]["comparison_png_url"] == (
            "/api/pitch/demo/media/pitch_ghost_release_comparison.png"
        )
        assert body["media"]["clip_a_url"] is None

        png_res = client.get("/api/pitch/demo/media/pitch_ghost_release_comparison.png")
        assert png_res.status_code == 200
        assert client.get("/api/pitch/demo/media/..%2Fstudio.db").status_code == 404
        assert client.get("/api/pitch/demo/media/secret.txt").status_code == 404

        # Model Ops benchmarks endpoint
        ops = client.get("/api/ops/benchmarks")
        assert ops.status_code == 200
        ops_json = ops.json()
        assert ops_json["dataset_hygiene"]["v2_leakage_pct"] == 0.0
        assert len(ops_json["ablation"]) == 5
        assert len(ops_json["benchmarks"]) == 6

    # Verify dual_clips summary normalization and dynamic segment timestamps
    import json

    from kbo_cv.app.studio_data import build_pitch_demo_response

    dual_dir = tmp_path / "dual_demo"
    dual_dir.mkdir()
    dual_summary = {
        "detector_model": "exp3_yolov8m_ui_mask",
        "pose_model": "yolo11m-pose.pt",
        "source_video": {
            "mode": "dual_clips",
            "clip_a": {"width": 1920, "height": 1080, "fps": 60.0, "total_frames": 90, "duration_sec": 1.5},  # noqa: E501
            "clip_b": {"width": 1920, "height": 1080, "fps": 60.0, "total_frames": 120, "duration_sec": 2.0},  # noqa: E501
            "combined_frames": 210,
        },
        "total_pitch_segments_found": 2,
        "background_mse": 45.0,
        "clip_a": {
            "segment": {"start_sec": 0.0, "end_sec": 1.5, "duration_sec": 1.5},
            "valid_pose_frames": 40,
            "total_frames": 90,
            "release": {
                "throwing_hand": "right",
                "release_frame_index": 30,
                "release_time_sec": 0.5,
                "release_x": 0.8,
                "release_y": 1.9,
                "arm_slot_deg": 45.0,
                "peak_wrist_speed": 20.0,
            },
        },
        "clip_b": {
            "segment": {"start_sec": 0.0, "end_sec": 2.0, "duration_sec": 2.0},
            "valid_pose_frames": 50,
            "total_frames": 120,
            "release": {
                "throwing_hand": "right",
                "release_frame_index": 35,
                "release_time_sec": 0.583,
                "release_x": 0.9,
                "release_y": 2.0,
                "arm_slot_deg": 42.0,
                "peak_wrist_speed": 22.0,
            },
        },
        "deltas_b_minus_a": {
            "delta_release_x": 0.1,
            "delta_release_y": 0.1,
            "delta_arm_slot_deg": -3.0,
            "delta_peak_wrist_speed": 2.0,
        },
    }
    (dual_dir / "pitch_release_summary.json").write_text(
        json.dumps(dual_summary), encoding="utf-8"
    )
    dual_resp = build_pitch_demo_response(dual_dir, docs_assets)
    assert dual_resp.video_width == 1920
    assert dual_resp.video_height == 1080
    assert dual_resp.video_fps == 60.0
    assert dual_resp.total_frames == 210
    assert dual_resp.video_duration_sec == 3.5
    assert "0.0–1.5s" in dual_resp.clip_a.matchup
    assert "문현빈" not in dual_resp.clip_a.matchup
