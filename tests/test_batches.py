"""Unit tests for the two shared phases and the in-process batch registry."""

import csv
import threading
import time
from pathlib import Path

import pytest

from app import batches as bm
from app import external_join as ej


def write_csv(path: Path, rows, header=("row_no", "txn_id")) -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if header:
            w.writerow(header)
        for r in rows:
            w.writerow(r)
    return path


def read_result(path: Path) -> list[tuple[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["debit_row_no", "receipt_row_no"]
    return [(r[0], r[1]) for r in rows[1:]]


# ----------------------- build_buckets / probe split -----------------------

def test_buckets_persist_after_build_and_probe_reads_them(tmp_path):
    receipts = write_csv(tmp_path / "r.csv", [("10", "A"), ("11", "A"), ("12", "B")])
    bucket_root = tmp_path / "buckets"
    stats = ej.build_buckets(receipts, bucket_root)
    assert stats.phase == "bucketed"
    assert stats.receipt_rows_read == 3
    assert bucket_root.is_dir()
    bucket_files = list(bucket_root.rglob("*.bucket"))
    assert len(bucket_files) == 2  # one per distinct non-empty txn id

    debit = write_csv(tmp_path / "d.csv", [("1", "A"), ("2", "MISS")])
    out = tmp_path / "jobs" / "j1" / "result.csv"
    pstats = ej.probe_with_buckets(debit, bucket_root, out, limit=2)
    assert read_result(out) == [("1", "10"), ("1", "11"), ("2", "")]
    assert pstats.peak_cached_records == 2
    # The shared tree must survive the probe untouched.
    assert len(list(bucket_root.rglob("*.bucket"))) == 2


def test_many_concurrent_probes_share_one_tree(tmp_path):
    receipts = write_csv(
        tmp_path / "r.csv", [(str(i), f"T{i % 4}") for i in range(200)]
    )
    bucket_root = tmp_path / "buckets"
    ej.build_buckets(receipts, bucket_root)

    errors: list[Exception] = []
    outputs: list[Path] = []

    def worker(k: int) -> None:
        try:
            debit = write_csv(
                tmp_path / f"d{k}.csv",
                [("1", "T0"), ("2", "T3"), ("3", "NONE")],
            )
            out = tmp_path / "outs" / f"r{k}.csv"
            ej.probe_with_buckets(debit, bucket_root, out, limit=2)
            outputs.append(out)
        except Exception as exc:  # pragma: no cover - failure surface
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(outputs) == 8
    for out in outputs:
        rows = read_result(out)
        assert len([r for r in rows if r[0] == "1"]) == 50
        assert ("3", "") in rows


def test_build_failure_removes_the_whole_bucket_tree(tmp_path):
    receipts = write_csv(
        tmp_path / "r.csv", [(str(i), f"T{i}") for i in range(40)]
    )
    bucket_root = tmp_path / "buckets"
    with pytest.raises(ej.SpillWriteError):
        ej.build_buckets(receipts, bucket_root, fault_after_writes=3)
    assert not bucket_root.exists()


def test_probe_against_missing_tree_is_input_error(tmp_path):
    debit = write_csv(tmp_path / "d.csv", [("1", "A")])
    with pytest.raises(ej.InputError):
        ej.probe_with_buckets(
            debit, tmp_path / "no-such-tree", tmp_path / "r.csv", limit=2
        )


def test_hot_txn_stays_inside_limit_when_probing_shared_tree(tmp_path):
    receipts = write_csv(
        tmp_path / "r.csv", [(str(i), "HOT") for i in range(1, 2001)]
    )
    bucket_root = tmp_path / "buckets"
    ej.build_buckets(receipts, bucket_root)
    debit = write_csv(tmp_path / "d.csv", [("1", "HOT"), ("2", "COLD")])
    out = tmp_path / "r.csv"
    stats = ej.probe_with_buckets(debit, bucket_root, out, limit=2)
    rows = read_result(out)
    assert len([r for r in rows if r[0] == "1"]) == 2000
    assert rows[-1] == ("2", "")
    assert stats.peak_cached_records == 2


# ----------------------------- batch registry ------------------------------

def test_batch_lifecycle_waiters_and_failure(tmp_path):
    registry = bm.BatchRegistry(tmp_path)
    batch = registry.create()
    write_csv(
        batch.receipt_path,
        [("10", "A"), ("11", ""), ("12", "A")],
    )

    observed: list[str] = []
    waiter_started = threading.Event()
    release_waiter = threading.Event()

    def waiter() -> None:
        waiter_started.set()
        batch.ready_event.wait()
        release_waiter.wait(5)
        observed.append(batch.state)

    t = threading.Thread(target=waiter)
    t.start()
    waiter_started.wait(5)

    registry.start_bucketing(batch)
    # While bucketing, new work is accepted.
    batch.require_acceptable()
    deadline = time.monotonic() + 5
    while batch.state == bm.BUCKETING and time.monotonic() < deadline:
        time.sleep(0.01)
    assert batch.state == bm.READY
    release_waiter.set()
    t.join()
    assert observed == [bm.READY]
    snap = batch.snapshot()
    assert snap["stats"]["receipt_rows_read"] == 3
    assert snap["stats"]["empty_receipt_rows_skipped"] == 1
    assert batch.bucket_root.is_dir()


def test_failed_batch_rejects_new_work_and_wakes_waiters(tmp_path):
    registry = bm.BatchRegistry(tmp_path)
    batch = registry.create(fault_after_writes=1)
    write_csv(batch.receipt_path, [(str(i), f"T{i}") for i in range(20)])

    woken = threading.Event()

    def waiter() -> None:
        batch.ready_event.wait(5)
        woken.set()

    t = threading.Thread(target=waiter)
    t.start()
    registry.start_bucketing(batch)
    assert woken.wait(5)
    t.join()

    assert batch.state == bm.FAILED
    assert batch.error
    assert not batch.bucket_root.exists()
    with pytest.raises(bm.BatchUnavailable):
        batch.require_acceptable()


def test_registry_get_unknown_raises(tmp_path):
    registry = bm.BatchRegistry(tmp_path)
    with pytest.raises(bm.BatchNotFound):
        registry.get("missing")


def test_malformed_receipt_fails_batch_and_cleans_tree(tmp_path):
    registry = bm.BatchRegistry(tmp_path)
    batch = registry.create()
    batch.receipt_path.write_text(
        "row_no,txn_id\nR1,A\nBAADED\n", encoding="utf-8"
    )
    registry.start_bucketing(batch)
    assert batch.ready_event.wait(5)
    assert batch.state == bm.FAILED
    assert "2 列" in batch.error
    assert not batch.bucket_root.exists()
    with pytest.raises(bm.BatchUnavailable):
        batch.require_acceptable()
