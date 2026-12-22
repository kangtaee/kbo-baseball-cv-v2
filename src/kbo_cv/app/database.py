"""SQLite repository using strictly parameterized queries and closed connections."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kbo_cv.app.schemas import DetectionItem, JobStatusResponse, SavedExperimentResponse


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class ExperimentRepository:
    """Thread-safe SQLite storage for saved experiments and async video jobs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.init_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._lock, self._connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY,
                    original_filename TEXT NOT NULL,
                    image_url TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    detections_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS video_jobs (
                    job_id TEXT PRIMARY KEY,
                    original_filename TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress INTEGER NOT NULL,
                    message TEXT NOT NULL,
                    video_url TEXT,
                    summary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def save_experiment(
        self,
        exp_id: str,
        original_filename: str,
        image_url: str,
        model_version: str,
        detections: list[DetectionItem],
    ) -> SavedExperimentResponse:
        now = _utc_now()
        dets_json = json.dumps([d.model_dump() for d in detections], ensure_ascii=False)
        with self._lock, self._connection() as conn:
            row = conn.execute(
                """
                INSERT INTO experiments (
                    id, original_filename, image_url, model_version, detections_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    original_filename = excluded.original_filename,
                    image_url = excluded.image_url,
                    model_version = excluded.model_version,
                    detections_json = excluded.detections_json
                RETURNING created_at
                """,
                (exp_id, original_filename, image_url, model_version, dets_json, now),
            ).fetchone()
        persisted_created_at = row["created_at"] if row is not None else now
        return SavedExperimentResponse(
            id=exp_id,
            original_filename=original_filename,
            image_url=image_url,
            model_version=model_version,
            detection_count=len(detections),
            detections=detections,
            created_at=persisted_created_at,
        )

    def list_experiments(self, limit: int = 100) -> list[SavedExperimentResponse]:
        safe_limit = max(1, min(500, int(limit)))
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, original_filename, image_url, model_version, detections_json, created_at
                FROM experiments
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        results: list[SavedExperimentResponse] = []
        for row in rows:
            dets_raw = json.loads(row["detections_json"])
            dets = [DetectionItem.model_validate(item) for item in dets_raw]
            results.append(
                SavedExperimentResponse(
                    id=row["id"],
                    original_filename=row["original_filename"],
                    image_url=row["image_url"],
                    model_version=row["model_version"],
                    detection_count=len(dets),
                    detections=dets,
                    created_at=row["created_at"],
                )
            )
        return results

    def delete_experiment(self, exp_id: str) -> bool:
        with self._lock, self._connection() as conn:
            cursor = conn.execute("DELETE FROM experiments WHERE id = ?", (exp_id,))
            return cursor.rowcount > 0

    def create_job(self, job_id: str, original_filename: str) -> JobStatusResponse:
        now = _utc_now()
        with self._lock, self._connection() as conn:
            conn.execute(
                """
                INSERT INTO video_jobs (
                    job_id, original_filename, status, progress, message,
                    video_url, summary_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    original_filename,
                    "queued",
                    0,
                    "Queued for processing",
                    None,
                    "[]",
                    now,
                    now,
                ),
            )
        return JobStatusResponse(
            job_id=job_id,
            original_filename=original_filename,
            status="queued",
            progress=0,
            message="Queued for processing",
            video_url=None,
            summary=[],
            created_at=now,
            updated_at=now,
        )

    def update_job(
        self,
        job_id: str,
        status: str,
        progress: int,
        message: str,
        video_url: str | None = None,
        summary: list[dict[str, Any]] | None = None,
    ) -> None:
        now = _utc_now()
        clamped_progress = max(0, min(100, int(progress)))
        summary_json = json.dumps(summary if summary is not None else [], ensure_ascii=False)
        with self._lock, self._connection() as conn:
            conn.execute(
                """
                UPDATE video_jobs
                SET status = ?, progress = ?, message = ?, video_url = ?,
                    summary_json = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (status, clamped_progress, message, video_url, summary_json, now, job_id),
            )

    def get_job(self, job_id: str) -> JobStatusResponse | None:
        with self._lock, self._connection() as conn:
            row = conn.execute(
                """
                SELECT job_id, original_filename, status, progress, message,
                       video_url, summary_json, created_at, updated_at
                FROM video_jobs
                WHERE job_id = ?
                """,
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        return JobStatusResponse(
            job_id=row["job_id"],
            original_filename=row["original_filename"],
            status=row["status"],
            progress=int(row["progress"]),
            message=row["message"],
            video_url=row["video_url"],
            summary=json.loads(row["summary_json"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
