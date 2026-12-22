"""Background video processing job manager with SSE progress streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kbo_cv.app.database import ExperimentRepository
from kbo_cv.app.inference import DetectorBackend
from kbo_cv.app.schemas import JobStatusResponse
from kbo_cv.pitch_analysis.overlay import transcode_to_h264

logger = logging.getLogger(__name__)


class VideoJobManager:
    """Runs video transcoding/analysis asynchronously in a bounded thread pool."""

    def __init__(
        self,
        repo: ExperimentRepository,
        detector: DetectorBackend,
        results_dir: Path,
        max_workers: int = 2,
    ) -> None:
        self._repo = repo
        self._detector = detector
        self._results_dir = results_dir
        self._results_dir.mkdir(parents=True, exist_ok=True)
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="kbo-job")

    def submit_video_job(
        self,
        job_id: str,
        original_filename: str,
        video_path: Path,
    ) -> JobStatusResponse:
        job = self._repo.create_job(job_id=job_id, original_filename=original_filename)
        self._executor.submit(self._run_job, job_id, video_path)
        return job

    def _run_job(self, job_id: str, video_path: Path) -> None:
        try:
            self._repo.update_job(job_id, status="running", progress=15, message="Preparing video")
            summary: list[dict[str, int | str]] = []
            output_url: str | None = None

            if self._detector.mode == "demo_no_weights":
                self._repo.update_job(
                    job_id,
                    status="completed",
                    progress=100,
                    message="Completed in demo mode (no model weights configured locally).",
                    video_url=None,
                    summary=summary,
                )
                return

            self._repo.update_job(
                job_id, status="running", progress=60, message="Transcoding H.264"
            )
            h264_path = self._results_dir / f"{job_id}.mp4"
            try:
                transcode_to_h264(video_path, h264_path, timeout_sec=180.0)
                output_url = f"/static/results/{h264_path.name}"
            except (RuntimeError, FileNotFoundError) as exc:
                logger.warning("Skipping H.264 transcode for job %s: %s", job_id, exc)
                output_url = f"/static/uploads/{video_path.name}"
            except subprocess.TimeoutExpired:
                h264_path.unlink(missing_ok=True)
                self._repo.update_job(
                    job_id,
                    status="failed",
                    progress=100,
                    message="Video transcoding timed out.",
                )
                return
            except subprocess.CalledProcessError:
                h264_path.unlink(missing_ok=True)
                logger.warning("FFmpeg transcode failed for job %s", job_id)
                self._repo.update_job(
                    job_id,
                    status="failed",
                    progress=100,
                    message="Video transcoding failed.",
                )
                return

            self._repo.update_job(
                job_id,
                status="completed",
                progress=100,
                message="Video preparation complete (frame-level tracking runs on Colab GPU).",
                video_url=output_url,
                summary=summary,
            )
        except Exception:
            logger.exception("Video job %s failed", job_id)
            self._repo.update_job(
                job_id,
                status="failed",
                progress=100,
                message="Video processing failed. Please check server logs.",
            )

    async def stream_job_events(
        self,
        job_id: str,
        poll_interval_sec: float = 0.25,
        max_events: int = 120,
    ) -> AsyncGenerator[str, None]:
        """Yield SSE ``data:`` frames until the job finishes or polling cap is hit."""
        last_key: tuple[str, int, str, str | None, int] | None = None
        for _ in range(max_events):
            job = await asyncio.to_thread(self._repo.get_job, job_id)
            if job is None:
                yield f"data: {json.dumps({'error': 'job_not_found'})}\n\n"
                return
            current_key = (job.status, job.progress, job.message, job.video_url, len(job.summary))
            if current_key != last_key:
                yield f"data: {job.model_dump_json()}\n\n"
                last_key = current_key
            if job.status in ("completed", "failed"):
                return
            await asyncio.sleep(poll_interval_sec)

        yield f"data: {json.dumps({'error': 'stream_timeout', 'job_id': job_id})}\n\n"

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=False)
