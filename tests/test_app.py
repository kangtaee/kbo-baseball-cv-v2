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
        # UI zone detection suppressed
        assert len(pred.json()["detections"]) == 1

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
