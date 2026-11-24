"""Receipt batches: upload a receipt CSV once, bucket it once, share it.

A :class:`ReceiptBatch` owns one receipt upload and its on-disk bucket tree.
Its lifecycle is::

    bucketing  --success--> ready
       \\
        \\----any error----> failed  (bucket tree removed, waiters fail fast,
                                       new jobs for the batch are rejected)

Bucketing runs in its own daemon thread (never on a request thread), so
probing jobs belonging to *other* batches keep running while a receipt file is
being read.  Debit jobs submitted while the batch is still ``bucketing`` are
registered immediately and park on a :class:`threading.Event`; when bucketing
finishes successfully the event is set and they start on their own worker
threads, reading the now-shared bucket tree read-only.  On failure the event is
also set and each waiter fails with the batch's error, producing no result.

Batches live in process memory only (the gunicorn image pins one worker); the
uploaded CSV and the bucket tree live under ``<DATA_DIR>/batches/<batch_id>/``.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import external_join

# Batch lifecycle states.
BUCKETING = "bucketing"
READY = "ready"
FAILED = "failed"


class BatchNotFound(KeyError):
    pass


class BatchUnavailable(Exception):
    """Raised when a new debit job cannot be accepted for this batch."""


@dataclass
class BatchStats:
    """Numbers published by the bucketing pass (empty until it has run)."""

    receipt_rows_read: int = 0
    empty_receipt_rows_skipped: int = 0
    intermediate_files_created: int = 0
    intermediate_records_written: int = 0
    peak_cached_records: int = 0

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class ReceiptBatch:
    batch_id: str
    root: Path
    fault_after_writes: int | None
    state: str = BUCKETING
    error: str = ""
    stats: BatchStats = field(default_factory=BatchStats)
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    ready_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def receipt_path(self) -> Path:
        return self.root / "receipts.csv"

    @property
    def bucket_root(self) -> Path:
        return self.root / "buckets"

    @property
    def jobs_dir(self) -> Path:
        return self.root / "jobs"

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "batch_id": self.batch_id,
                "state": self.state,
                "error": self.error,
                "fault_after_writes": self.fault_after_writes,
                "stats": self.stats.as_dict(),
                "created_at": self.created_at,
                "finished_at": self.finished_at,
            }

    # -- state transitions --------------------------------------------------
    def mark_ready(self, stats: external_join.RunStats) -> None:
        with self._lock:
            self.state = READY
            self.stats = BatchStats(
                receipt_rows_read=stats.receipt_rows_read,
                empty_receipt_rows_skipped=stats.empty_receipt_rows_skipped,
                intermediate_files_created=stats.intermediate_files_created,
                intermediate_records_written=stats.intermediate_records_written,
                peak_cached_records=stats.peak_cached_records,
            )
            self.finished_at = time.time()
        # Wake every parked debit job after releasing the lock.
        self.ready_event.set()

    def mark_failed(self, message: str) -> None:
        with self._lock:
            self.state = FAILED
            self.error = message
            self.finished_at = time.time()
        # Wake the waiters; their worker threads see FAILED and error out.
        self.ready_event.set()

    def require_acceptable(self) -> None:
        """Guard for new job submissions: only a live batch accepts work."""
        with self._lock:
            if self.state == FAILED:
                raise BatchUnavailable(
                    f"回执批次 {self.batch_id} 分桶失败，该批次不再接受扣款作业："
                    f"{self.error}"
                )
            # bucketing / ready are both acceptable states.


class BatchRegistry:
    """Process-wide table of receipt batches and their bucketing threads."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.batches_dir = self.data_dir / "batches"
        self.batches_dir.mkdir(parents=True, exist_ok=True)
        self._batches: dict[str, ReceiptBatch] = {}
        self._lock = threading.Lock()

    def create(self, fault_after_writes: int | None = None) -> ReceiptBatch:
        batch_id = uuid.uuid4().hex
        root = self.batches_dir / batch_id
        (root / "jobs").mkdir(parents=True)
        batch = ReceiptBatch(batch_id=batch_id, root=root,
                             fault_after_writes=fault_after_writes)
        with self._lock:
            self._batches[batch_id] = batch
        return batch

    def get(self, batch_id: str) -> ReceiptBatch:
        with self._lock:
            batch = self._batches.get(batch_id)
        if batch is None:
            raise BatchNotFound(batch_id)
        return batch

    def _discard(self, batch_id: str) -> None:
        """Drop a batch whose upload failed before bucketing could start."""
        with self._lock:
            self._batches.pop(batch_id, None)

    def list_recent(self, n: int = 10) -> list[ReceiptBatch]:
        with self._lock:
            batches = sorted(self._batches.values(),
                             key=lambda b: b.created_at, reverse=True)
        return batches[:n]

    def start_bucketing(self, batch: ReceiptBatch) -> None:
        """Run the receipt pass on a background thread (off the request)."""
        thread = threading.Thread(
            target=self._run_bucketing, args=(batch,),
            name=f"bucketing-{batch.batch_id}", daemon=True,
        )
        thread.start()

    def _run_bucketing(self, batch: ReceiptBatch) -> None:
        def publish(payload: dict) -> None:
            # The build stats are cumulative; keep the latest numbers so the
            # page can show progress while the receipt pass runs.
            with batch._lock:
                if batch.state == BUCKETING:
                    batch.stats = BatchStats(
                        receipt_rows_read=payload.get("receipt_rows_read", 0),
                        empty_receipt_rows_skipped=payload.get(
                            "empty_receipt_rows_skipped", 0),
                        intermediate_files_created=payload.get(
                            "intermediate_files_created", 0),
                        intermediate_records_written=payload.get(
                            "intermediate_records_written", 0),
                        peak_cached_records=payload.get("peak_cached_records", 0),
                    )

        try:
            stats = external_join.build_buckets(
                receipt_path=batch.receipt_path,
                bucket_root=batch.bucket_root,
                progress=publish,
                fault_after_writes=batch.fault_after_writes,
            )
        except external_join.OperatorError as exc:
            # build_buckets has already removed the half-finished bucket tree.
            batch.mark_failed(str(exc))
        except Exception as exc:  # pragma: no cover - defensive
            batch.mark_failed(f"未预期的分桶错误：{exc.__class__.__name__}: {exc}")
        else:
            batch.mark_ready(stats)
