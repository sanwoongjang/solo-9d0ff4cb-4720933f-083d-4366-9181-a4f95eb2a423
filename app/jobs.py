"""Debit-job orchestration against shared receipt batches.

Each debit upload becomes a job directory under its receipt batch::

    <DATA_DIR>/batches/<batch_id>/
        receipts.csv          the shared receipt upload
        buckets/              shared bucket tree (built once, read many times)
        jobs/<job_id>/
            debit.csv         uploaded debit rows
            result.csv        only exists once the probe completed successfully

A job always runs in its own daemon thread.  If the batch is still bucketing,
the thread parks on the batch's ready event instead of touching the recon
threads of other batches; when bucketing finishes it starts probing the shared
bucket tree read-only.  If the batch failed, the parked job fails as well with
the batch's error and never writes a result.  The download route refuses to
serve anything until the probe has atomically published ``result.csv``.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import batches as batches_mod
from . import external_join

MAX_UPLOAD_BYTES = 512 * 1024 * 1024


class JobNotFound(KeyError):
    pass


@dataclass
class Job:
    job_id: str
    batch: batches_mod.ReceiptBatch
    limit: int
    fault_after_writes: int | None
    root: Path
    state: str = "queued"          # queued | running | done | failed
    error: str = ""
    stats: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def debit_path(self) -> Path:
        return self.root / "debit.csv"

    @property
    def result_path(self) -> Path:
        return self.root / "result.csv"

    def snapshot(self) -> dict:
        with self._lock:
            payload = {
                "job_id": self.job_id,
                "batch_id": self.batch.batch_id,
                "batch_state": self.batch.state,
                "batch_error": self.batch.error if self.batch.state == "failed" else "",
                "state": self.state,
                "error": self.error,
                "limit": self.limit,
                "fault_after_writes": self.fault_after_writes,
                "stats": dict(self.stats),
                "created_at": self.created_at,
                "finished_at": self.finished_at,
            }
        payload["result_available"] = (
            payload["state"] == "done" and self.result_path.is_file()
        )
        payload["temp_files_left"] = self._count_leftovers()
        return payload

    def _count_leftovers(self) -> int:
        # The probe only ever leaves a .part result file behind on failure.
        part = self.result_path.with_name(self.result_path.name + ".part")
        try:
            return 1 if part.exists() else 0
        except FileNotFoundError:
            return 0


class JobManager:
    def __init__(self, data_dir: Path, registry: batches_mod.BatchRegistry):
        self.data_dir = Path(data_dir)
        self.registry = registry
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------
    def create_job(
        self,
        batch: batches_mod.ReceiptBatch,
        limit: int,
        fault_after_writes: int | None,
    ) -> Job:
        job_id = uuid.uuid4().hex
        root = batch.jobs_dir / job_id
        root.mkdir(parents=True, exist_ok=True)
        job = Job(
            job_id=job_id,
            batch=batch,
            limit=limit,
            fault_after_writes=fault_after_writes,
            root=root,
        )
        with self._lock:
            self._jobs[job_id] = job
        return job

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            # A job can outlive a process restart only as leftover files.
            raise JobNotFound(job_id)
        return job

    def _discard(self, job_id: str) -> None:
        """Drop a job whose upload failed before its worker could start."""
        with self._lock:
            self._jobs.pop(job_id, None)

    def list_recent(self, n: int = 10) -> list[Job]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
        return jobs[:n]

    # -- execution ---------------------------------------------------------
    def start(self, job: Job) -> None:
        thread = threading.Thread(
            target=self._run, args=(job,), name=f"recon-{job.job_id}", daemon=True
        )
        thread.start()

    def _run(self, job: Job) -> None:
        # Registration happened already; park here without occupying any other
        # batch's worker.  Both outcomes (ready / failed) set the event.
        job.batch.ready_event.wait()

        if job.batch.state == batches_mod.FAILED:
            self._fail(
                job,
                f"回执批次分桶失败，扣款作业无法执行：{job.batch.error}",
                phase="aborted",
            )
            return

        with job._lock:
            job.state = "running"
            job.stats = {
                "phase": "starting",
                "buffer_limit": job.limit,
                "peak_cached_records": 0,
            }
        try:
            stats = external_join.probe_with_buckets(
                debit_path=job.debit_path,
                bucket_root=job.batch.bucket_root,
                output_path=job.result_path,
                limit=job.limit,
                progress=self._progress_writer(job),
                fault_after_writes=job.fault_after_writes,
            )
        except external_join.OperatorError as exc:
            self._fail(job, str(exc))
        except Exception as exc:  # pragma: no cover - defensive
            self._fail(job, f"未预期的错误：{exc.__class__.__name__}: {exc}")
        else:
            with job._lock:
                job.stats = stats.as_dict()
                job.state = "done"
                job.finished_at = time.time()

    @staticmethod
    def _progress_writer(job: Job):
        def write(payload: dict) -> None:
            with job._lock:
                if job.state == "running":
                    job.stats = payload
        return write

    @staticmethod
    def _fail(job: Job, message: str, phase: str = "failed") -> None:
        # The probe publishes its final stats (including the failure) via the
        # progress callback and has already removed its .part file.  Make sure
        # that final snapshot survived, since a progress call may have been
        # throttled away.
        with job._lock:
            job.state = "failed"
            job.error = message
            job.finished_at = time.time()
            stats = dict(job.stats)
            stats["phase"] = phase
            stats.setdefault("error", message)
            job.stats = stats


def save_upload(file_storage, dest: Path) -> int:
    """Stream an upload to disk, enforcing the size cap."""
    total = 0
    try:
        with dest.open("wb") as out:
            while True:
                chunk = file_storage.stream.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise ValueError(
                        f"文件超过上限 {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB"
                    )
                out.write(chunk)
    except OSError as exc:
        raise ValueError(f"保存上传文件失败：{exc}") from exc
    return total
