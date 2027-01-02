"""FastAPI application factory with Canvas inspector, v1-vs-v2 compare, and async jobs."""

from __future__ import annotations

import asyncio
import re
import tempfile
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image

from kbo_cv.app.config import DEFAULT_ALLOWED_IMAGE_EXTS, AppSettings
from kbo_cv.app.database import ExperimentRepository
from kbo_cv.app.inference import (
    DetectorBackend,
    UploadValidationError,
    is_center_in_ui_zone,
    load_detector,
    stream_and_validate_image,
    stream_and_validate_video,
)
from kbo_cv.app.jobs import VideoJobManager
from kbo_cv.app.schemas import (
    CompareResponse,
    DetectionItem,
    HealthResponse,
    JobStatusResponse,
    OpsBenchmarksResponse,
    PitchDemoResponse,
    PredictResponse,
    SampleItem,
    SavedExperimentResponse,
    SaveExperimentRequest,
)
from kbo_cv.app.studio_data import (
    build_ops_benchmarks_response,
    build_pitch_demo_response,
    resolve_pitch_demo_media_path,
)
from kbo_cv.constants import CLASS_NAMES
from kbo_cv.data.augmentations import BroadcastUIMaskTransform
from kbo_cv.models.role_refiner import DetectionBox, build_team_anchors, refine_detections

_NATURAL_NUM_RE = re.compile(r"(\d+)")


def _natural_sort_key(path: Path) -> list[int | str]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in _NATURAL_NUM_RE.split(path.name)
    ]


def _apply_optional_postprocessing(
    image_path: Path,
    detections: list[DetectionItem],
    apply_ui_mask: bool,
    apply_role_refiner: bool,
) -> list[DetectionItem]:
    if not apply_ui_mask and not apply_role_refiner:
        return detections

    with Image.open(image_path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    boxes = [
        DetectionBox(cls_id=d.class_id, x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2, conf=d.confidence)
        for d in detections
    ]
    anchors = build_team_anchors(arr, boxes) if apply_role_refiner else None
    if anchors is None:
        return [d for d in detections if not (apply_ui_mask and d.in_ui_zone)]

    refined_boxes = refine_detections(
        arr,
        boxes,
        anchors=anchors,
        suppress_ui_zones=apply_ui_mask,
    )
    return [
        DetectionItem(
            class_id=b.cls_id,
            class_name=(
                CLASS_NAMES[b.cls_id] if 0 <= b.cls_id < len(CLASS_NAMES) else f"class_{b.cls_id}"
            ),
            confidence=round(b.conf, 4),
            x1=round(b.x1, 5),
            y1=round(b.y1, 5),
            x2=round(b.x2, 5),
            y2=round(b.y2, 5),
            in_ui_zone=is_center_in_ui_zone(b.x1, b.y1, b.x2, b.y2),
        )
        for b in refined_boxes
    ]


def _run_image_inference(
    detector: DetectorBackend,
    image_path: Path,
    conf: float,
    apply_ui_mask: bool,
    apply_role_refiner: bool,
) -> list[DetectionItem]:
    infer_path = image_path
    temp_masked_path: Path | None = None
    try:
        if apply_ui_mask:
            with Image.open(image_path) as img:
                arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
            masked = BroadcastUIMaskTransform()(arr)
            with tempfile.NamedTemporaryFile(
                suffix=".png", dir=image_path.parent, delete=False
            ) as tmp_f:
                temp_masked_path = Path(tmp_f.name)
            Image.fromarray(masked, mode="RGB").save(temp_masked_path)
            infer_path = temp_masked_path
        raw = detector.predict_image(infer_path, conf=conf)
    finally:
        if temp_masked_path is not None:
            temp_masked_path.unlink(missing_ok=True)

    return _apply_optional_postprocessing(
        image_path=image_path,
        detections=raw,
        apply_ui_mask=apply_ui_mask,
        apply_role_refiner=apply_role_refiner,
    )


def create_app(
    settings: AppSettings | None = None,
    v1_detector: DetectorBackend | None = None,
    v2_detector: DetectorBackend | None = None,
) -> FastAPI:
    """Create and configure the KBO Baseball CV v2 FastAPI application."""
    cfg = settings if settings is not None else AppSettings.from_env()
    uploads_dir = cfg.storage_dir / "uploads"
    results_dir = cfg.storage_dir / "results"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    repo = ExperimentRepository(cfg.db_path)
    det_v1 = v1_detector if v1_detector is not None else load_detector(cfg.v1_weights_path, "v1")
    det_v2 = v2_detector if v2_detector is not None else load_detector(cfg.v2_weights_path, "v2")
    job_manager = VideoJobManager(
        repo=repo,
        detector=det_v2,
        results_dir=results_dir,
        max_workers=cfg.max_workers,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        repo.init_schema()
        yield
        job_manager.shutdown()

    app = FastAPI(title=cfg.app_name, version=cfg.app_version, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def security_headers_middleware(
        request: Request,
        call_next: Callable[[Request], asyncio.Future[Response]],
    ) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    app.mount("/static", StaticFiles(directory=str(cfg.storage_dir)), name="static")
    spa_assets_dir = cfg.frontend_dist_dir / "assets"
    if spa_assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(spa_assets_dir)), name="spa_assets")
    spa_index_path = cfg.frontend_dist_dir / "index.html"
    templates = Jinja2Templates(directory=str(cfg.templates_dir))

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=cfg.app_version,
            v1_backend=det_v1.name,
            v1_mode=det_v1.mode,
            v2_backend=det_v2.name,
            v2_mode=det_v2.mode,
        )

    @app.get("/", response_model=None)
    async def index(request: Request) -> Response:
        if spa_index_path.is_file():
            return FileResponse(str(spa_index_path))
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"class_names": list(CLASS_NAMES)},
        )

    @app.get("/api/samples", response_model=list[SampleItem])
    def list_samples() -> list[SampleItem]:
        if not cfg.samples_dir.exists():
            return []
        items = sorted(
            (
                p
                for p in cfg.samples_dir.iterdir()
                if p.is_file() and p.suffix.lower() in DEFAULT_ALLOWED_IMAGE_EXTS
            ),
            key=_natural_sort_key,
        )[:24]
        return [
            SampleItem(name=p.name, url=f"/api/samples/{quote(p.name, safe='')}") for p in items
        ]

    @app.get("/api/pitch/demo", response_model=PitchDemoResponse)
    def get_pitch_demo() -> PitchDemoResponse:
        return build_pitch_demo_response(
            pitch_demo_dir=cfg.pitch_demo_dir,
            docs_assets_dir=cfg.docs_assets_dir,
        )

    @app.get("/api/pitch/demo/media/{filename}")
    def get_pitch_demo_media(filename: str) -> FileResponse:
        resolved = resolve_pitch_demo_media_path(
            filename=filename,
            pitch_demo_dir=cfg.pitch_demo_dir,
            docs_assets_dir=cfg.docs_assets_dir,
        )
        if resolved is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Pitch demo media not found.",
            )
        return FileResponse(str(resolved))

    @app.get("/api/ops/benchmarks", response_model=OpsBenchmarksResponse)
    def get_ops_benchmarks() -> OpsBenchmarksResponse:
        return build_ops_benchmarks_response()

    @app.get("/api/samples/{sample_name}")
    def get_sample(sample_name: str) -> FileResponse:
        samples_root = cfg.samples_dir.resolve()
        candidate = (samples_root / sample_name).resolve()
        if (
            not candidate.is_relative_to(samples_root)
            or not candidate.is_file()
            or candidate.suffix.lower() not in DEFAULT_ALLOWED_IMAGE_EXTS
        ):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Sample not found.")
        return FileResponse(str(candidate))

    @app.post("/api/predict", response_model=PredictResponse)
    async def predict_image(
        file: Annotated[UploadFile, File(...)],
        model_version: Annotated[Literal["v1", "v2"], Form()] = "v2",
        conf: Annotated[float, Form(ge=0.0, le=1.0)] = 0.25,
        apply_ui_mask: Annotated[bool, Form()] = False,
        apply_role_refiner: Annotated[bool, Form()] = True,
    ) -> PredictResponse:
        try:
            uid, save_path, width, height = await stream_and_validate_image(
                upload=file,
                dest_dir=uploads_dir,
                max_bytes=cfg.max_image_bytes,
            )
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        detector = det_v1 if model_version == "v1" else det_v2
        t0 = time.perf_counter()
        try:
            detections = await asyncio.to_thread(
                _run_image_inference,
                detector,
                save_path,
                conf,
                apply_ui_mask,
                apply_role_refiner,
            )
        except Exception:
            save_path.unlink(missing_ok=True)
            raise
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return PredictResponse(
            id=uid,
            original_filename=Path(file.filename or save_path.name).name,
            image_url=f"/static/uploads/{save_path.name}",
            model_version=model_version,
            backend_name=detector.name,
            backend_mode=detector.mode,
            width=width,
            height=height,
            ui_mask_applied=apply_ui_mask,
            role_refiner_applied=apply_role_refiner,
            inference_ms=inference_ms,
            detections=detections,
        )

    @app.post("/api/compare", response_model=CompareResponse)
    async def compare_models(
        file: Annotated[UploadFile, File(...)],
        conf: Annotated[float, Form(ge=0.0, le=1.0)] = 0.25,
    ) -> CompareResponse:
        try:
            uid, save_path, width, height = await stream_and_validate_image(
                upload=file,
                dest_dir=uploads_dir,
                max_bytes=cfg.max_image_bytes,
            )
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        try:
            v1_dets, v2_dets = await asyncio.gather(
                asyncio.to_thread(_run_image_inference, det_v1, save_path, conf, False, False),
                asyncio.to_thread(_run_image_inference, det_v2, save_path, conf, True, True),
            )
        except Exception:
            save_path.unlink(missing_ok=True)
            raise

        v1_ui = sum(1 for d in v1_dets if d.in_ui_zone)
        v2_ui = sum(1 for d in v2_dets if d.in_ui_zone)
        return CompareResponse(
            id=uid,
            original_filename=Path(file.filename or save_path.name).name,
            image_url=f"/static/uploads/{save_path.name}",
            width=width,
            height=height,
            v1_backend=det_v1.name,
            v2_backend=det_v2.name,
            v1_detections=v1_dets,
            v2_detections=v2_dets,
            v1_ui_fp_count=v1_ui,
            v2_ui_fp_count=v2_ui,
            delta_total=len(v2_dets) - len(v1_dets),
            delta_ui_fp=v2_ui - v1_ui,
        )

    @app.post(
        "/api/experiments",
        response_model=SavedExperimentResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def save_experiment(payload: SaveExperimentRequest) -> SavedExperimentResponse:
        return repo.save_experiment(
            exp_id=payload.id,
            original_filename=payload.original_filename,
            image_url=payload.image_url,
            model_version=payload.model_version,
            detections=payload.detections,
        )

    @app.get("/api/experiments", response_model=list[SavedExperimentResponse])
    def list_experiments(limit: int = 100) -> list[SavedExperimentResponse]:
        return repo.list_experiments(limit=limit)

    @app.delete("/api/experiments/{exp_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_experiment(exp_id: str) -> None:
        deleted = repo.delete_experiment(exp_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Experiment not found.",
            )

    @app.post(
        "/api/jobs/video",
        response_model=JobStatusResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def create_video_job(file: Annotated[UploadFile, File(...)]) -> JobStatusResponse:
        try:
            job_id, save_path = await stream_and_validate_video(
                upload=file,
                dest_dir=uploads_dir,
                max_bytes=cfg.max_video_bytes,
            )
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        safe_name = Path(file.filename or save_path.name).name
        return await asyncio.to_thread(
            job_manager.submit_video_job,
            job_id,
            safe_name,
            save_path,
        )

    @app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
    def get_video_job(job_id: str) -> JobStatusResponse:
        job = repo.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        return job

    @app.get("/api/jobs/{job_id}/events")
    async def stream_video_job_events(job_id: str) -> StreamingResponse:
        job = await asyncio.to_thread(repo.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        return StreamingResponse(
            job_manager.stream_job_events(job_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app
