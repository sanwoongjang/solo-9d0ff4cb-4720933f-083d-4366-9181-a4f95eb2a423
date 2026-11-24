import csv
import io
import time

import pytest

from app import create_app


@pytest.fixture()
def app(tmp_path):
    application = create_app(data_dir=tmp_path, testing=True)
    yield application


@pytest.fixture()
def client(app):
    return app.test_client()


def csv_bytes(rows, header=("row_no", "txn_id")):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    if header:
        w.writerow(header)
    for r in rows:
        w.writerow(r)
    return buf.getvalue().encode("utf-8")


def upload_batch(client, receipt_rows, fault=None):
    data = {"receipt_csv": (io.BytesIO(csv_bytes(receipt_rows)), "receipts.csv")}
    if fault is not None:
        data["fault_after_writes"] = str(fault)
    return client.post("/api/batches", data=data, content_type="multipart/form-data")


def submit_job(client, batch_id, debit_rows, limit=2, fault=None):
    data = {
        "batch_id": batch_id,
        "debit_csv": (io.BytesIO(csv_bytes(debit_rows)), "debit.csv"),
        "buffer_limit": str(limit),
    }
    if fault is not None:
        data["fault_after_writes"] = str(fault)
    return client.post("/api/jobs", data=data, content_type="multipart/form-data")


def wait_state(client, url, state_key, terminal, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = client.get(url).get_json()
        if snap[state_key] in terminal:
            return snap
        time.sleep(0.01)
    raise AssertionError(f"{url} never reached {terminal}")


def wait_batch(client, batch_id, timeout=15.0):
    return wait_state(client, f"/api/batches/{batch_id}", "state",
                      ("ready", "failed"), timeout)


def wait_job(client, job_id, timeout=15.0):
    return wait_state(client, f"/api/jobs/{job_id}", "state",
                      ("done", "failed"), timeout)


def result_rows(client, job_id):
    body = client.get(f"/api/jobs/{job_id}/result").get_data(as_text=True)
    return [tuple(r) for r in csv.reader(io.StringIO(body))]


# ----------------------------- page & plumbing -----------------------------

def test_index_page_renders(client):
    res = client.get("/")
    assert res.status_code == 200
    body = res.get_data(as_text=True)
    assert "回执批次" in body
    assert "下载配对 CSV" in body


def test_batch_upload_returns_id_and_buckets_in_background(client):
    res = upload_batch(client, [("10", "A"), ("11", "A"), ("12", "")])
    assert res.status_code == 202
    batch_id = res.get_json()["batch_id"]
    snap = wait_batch(client, batch_id)
    assert snap["state"] == "ready"
    assert snap["stats"]["receipt_rows_read"] == 3
    assert snap["stats"]["empty_receipt_rows_skipped"] == 1
    # Buckets are kept on disk for sharing, not deleted after bucketing.
    registry = client.application.extensions["batch_registry"]
    bucket_root = registry.get(batch_id).bucket_root
    assert bucket_root.is_dir()
    assert any(bucket_root.rglob("*.bucket"))


def test_missing_batch_field_rejected(client):
    res = client.post("/api/batches", data={}, content_type="multipart/form-data")
    assert res.status_code == 400


def test_job_requires_known_batch(client):
    data = {"batch_id": "nope",
            "debit_csv": (io.BytesIO(csv_bytes([("1", "A")])), "d.csv"),
            "buffer_limit": "2"}
    res = client.post("/api/jobs", data=data, content_type="multipart/form-data")
    assert res.status_code == 404


def test_job_requires_batch_id(client):
    data = {"debit_csv": (io.BytesIO(csv_bytes([("1", "A")])), "d.csv"),
            "buffer_limit": "2"}
    res = client.post("/api/jobs", data=data, content_type="multipart/form-data")
    assert res.status_code == 400


def test_unknown_job_and_batch_404(client):
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/jobs/nope/result").status_code == 404
    assert client.get("/api/batches/nope").status_code == 404


# ----------------------------- happy path join -----------------------------

def test_end_to_end_shared_batch_join_and_download(client):
    res = upload_batch(
        client,
        [("10", "A"), ("11", "A"), ("12", "B"), ("13", ""), ("14", "Z")],
    )
    batch_id = res.get_json()["batch_id"]
    assert wait_batch(client, batch_id)["state"] == "ready"

    res = submit_job(client, batch_id,
                     [("1", "A"), ("2", "B"), ("3", "MISSING"), ("4", "")])
    assert res.status_code == 202
    job_id = res.get_json()["job_id"]
    snap = wait_job(client, job_id)
    assert snap["state"] == "done"
    assert snap["result_available"] is True
    assert snap["stats"]["peak_cached_records"] <= 2
    assert snap["temp_files_left"] == 0

    download = client.get(f"/api/jobs/{job_id}/result")
    assert download.status_code == 200
    assert "attachment" in download.headers["Content-Disposition"]
    rows = result_rows(client, job_id)
    assert rows[0] == ("debit_row_no", "receipt_row_no")
    assert ("1", "10") in rows and ("1", "11") in rows
    assert ("2", "12") in rows
    assert ("3", "") in rows
    assert ("4", "") in rows


def test_hot_transaction_still_bounded_against_shared_buckets(client):
    receipts = [(str(i), "HOT") for i in range(1, 501)]
    batch_id = upload_batch(client, receipts).get_json()["batch_id"]
    wait_batch(client, batch_id)
    job_id = submit_job(client, batch_id, [("1", "HOT"), ("2", "COLD")]).get_json()["job_id"]
    snap = wait_job(client, job_id)
    assert snap["state"] == "done"
    assert snap["stats"]["peak_cached_records"] == 2
    rows = result_rows(client, job_id)
    assert len([r for r in rows if r[0] == "1"]) == 500
    assert rows[-1] == ("2", "")


def test_result_not_downloadable_before_completion(client, app):
    registry = app.extensions["batch_registry"]
    manager = app.extensions["job_manager"]
    batch = registry.create()
    job = manager.create_job(batch=batch, limit=2, fault_after_writes=None)
    # Queued job, no result file yet.
    res = client.get(f"/api/jobs/{job.job_id}/result")
    assert res.status_code == 409


def test_limit_below_two_rejected(client):
    batch_id = upload_batch(client, [("1", "A")]).get_json()["batch_id"]
    wait_batch(client, batch_id)
    res = submit_job(client, batch_id, [("1", "A")], limit=1)
    assert res.status_code == 400
    assert "至少" in res.get_json()["error"]


def test_missing_debit_file_rejected(client):
    batch_id = upload_batch(client, [("1", "A")]).get_json()["batch_id"]
    wait_batch(client, batch_id)
    res = client.post(
        "/api/jobs",
        data={"batch_id": batch_id, "buffer_limit": "2"},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400


def test_malformed_debit_csv_becomes_failed_job(client):
    batch_id = upload_batch(client, [("1", "A")]).get_json()["batch_id"]
    wait_batch(client, batch_id)
    job_id = submit_job(client, batch_id, [("1", "A"), ("2",)]).get_json()["job_id"]
    snap = wait_job(client, job_id)
    assert snap["state"] == "failed"
    assert "2 列" in snap["error"]
    assert client.get(f"/api/jobs/{job_id}/result").status_code == 409


def test_empty_transaction_ids_never_pair_through_web(client):
    batch_id = upload_batch(client, [("R1", ""), ("R2", "")]).get_json()["batch_id"]
    wait_batch(client, batch_id)
    job_id = submit_job(client, batch_id, [("D1", "")]).get_json()["job_id"]
    wait_job(client, job_id)
    body = client.get(f"/api/jobs/{job_id}/result").get_data(as_text=True)
    assert body.splitlines() == ["debit_row_no,receipt_row_no", "D1,"]


# ----------------------------- sharing & waiting ---------------------------

def test_multiple_jobs_share_one_bucket_tree(client, app):
    receipts = [(str(i), f"T{i % 5}") for i in range(100)]
    batch_id = upload_batch(client, receipts).get_json()["batch_id"]
    wait_batch(client, batch_id)

    job_ids = []
    for _ in range(3):
        res = submit_job(client, batch_id, [("1", "T0"), ("2", "NOPE")])
        job_ids.append(res.get_json()["job_id"])
    for job_id in job_ids:
        assert wait_job(client, job_id)["state"] == "done"

    registry = app.extensions["batch_registry"]
    bucket_root = registry.get(batch_id).bucket_root
    bucket_files = set(bucket_root.rglob("*.bucket"))
    # One tree, unchanged by the three probing jobs.
    assert len(bucket_files) == len({f"T{i % 5}" for i in range(100)})
    for job_id in job_ids:
        rows = result_rows(client, job_id)
        assert ("2", "") in rows
        assert len([r for r in rows if r[0] == "1"]) == 20


def test_job_registered_while_bucketing_waits_then_runs(client, app, monkeypatch):
    # Slow the bucketing pass so the job is guaranteed to arrive mid-flight.
    from app import external_join as ej
    real_read = ej.read_csv_records

    def slow_read(path, kind):
        for rec in real_read(path, kind):
            if kind == "回执":
                time.sleep(0.05)
            yield rec

    monkeypatch.setattr(ej, "read_csv_records", slow_read)
    receipts = [(str(i), "A") for i in range(20)]
    batch_id = upload_batch(client, receipts).get_json()["batch_id"]

    # Submit immediately, before the background bucketing can finish.
    res = submit_job(client, batch_id, [("1", "A")])
    job_id = res.get_json()["job_id"]
    assert res.get_json()["state"] == "queued"

    # The job stays queued while the batch is still bucketing.
    deadline = time.monotonic() + 3
    saw_bucketing = False
    while time.monotonic() < deadline:
        bsnap = client.get(f"/api/batches/{batch_id}").get_json()
        jsnap = client.get(f"/api/jobs/{job_id}").get_json()
        if bsnap["state"] == "bucketing":
            saw_bucketing = True
            assert jsnap["state"] == "queued"
        if bsnap["state"] in ("ready", "failed"):
            break
        time.sleep(0.01)
    assert saw_bucketing, "bucketing was too fast to observe the waiting state"

    assert wait_batch(client, batch_id)["state"] == "ready"
    snap = wait_job(client, job_id)
    assert snap["state"] == "done"
    rows = result_rows(client, job_id)
    assert len([r for r in rows if r[0] == "1"]) == 20


def test_other_batch_keeps_running_while_one_batch_buckets(client, monkeypatch):
    from app import external_join as ej
    real_read = ej.read_csv_records

    def slow_receipt_read(path, kind):
        for rec in real_read(path, kind):
            if kind == "回执":
                time.sleep(0.05)
            yield rec

    monkeypatch.setattr(ej, "read_csv_records", slow_receipt_read)

    # Batch A: long bucketing.  Batch B: tiny, finishes first.
    slow_id = upload_batch(
        client, [(str(i), "A") for i in range(40)]).get_json()["batch_id"]
    fast_id = upload_batch(client, [("R1", "B")]).get_json()["batch_id"]
    assert wait_batch(client, fast_id)["state"] == "ready"

    # B's job completes while A is still bucketing.
    job_b = submit_job(client, fast_id, [("D1", "B"), ("D2", "X")]).get_json()["job_id"]
    snap_b = wait_job(client, job_b)
    assert snap_b["state"] == "done"
    assert client.get(f"/api/batches/{slow_id}").get_json()["state"] == "bucketing"
    assert result_rows(client, job_b) == [
        ("debit_row_no", "receipt_row_no"), ("D1", "R1"), ("D2", "")
    ]

    # And the slow batch still finishes correctly afterwards.
    assert wait_batch(client, slow_id)["state"] == "ready"
    job_a = submit_job(client, slow_id, [("D1", "A")]).get_json()["job_id"]
    assert wait_job(client, job_a)["state"] == "done"


# ----------------------------- failure semantics ---------------------------

def test_bucketing_failure_cleans_tree_and_fails_registered_jobs(
        client, app, monkeypatch):
    # Keep bucketing in flight long enough for both jobs to register first.
    from app import external_join as ej
    real_read = ej.read_csv_records

    def slow_read(path, kind):
        for rec in real_read(path, kind):
            if kind == "回执":
                time.sleep(0.05)
            yield rec

    monkeypatch.setattr(ej, "read_csv_records", slow_read)

    # 30 receipts, fail after the 3rd bucket write.
    res = upload_batch(client, [(str(i), f"T{i}") for i in range(30)], fault=3)
    batch_id = res.get_json()["batch_id"]

    # Two jobs register while bucketing is in progress.
    job_ids = [
        submit_job(client, batch_id, [("1", "T1")]).get_json()["job_id"],
        submit_job(client, batch_id, [("2", "T2")]).get_json()["job_id"],
    ]

    bsnap = wait_batch(client, batch_id)
    assert bsnap["state"] == "failed"
    assert "写入失败" in bsnap["error"] or "临时盘" in bsnap["error"]

    registry = app.extensions["batch_registry"]
    assert not registry.get(batch_id).bucket_root.exists()

    for job_id in job_ids:
        snap = wait_job(client, job_id)
        assert snap["state"] == "failed"
        assert "分桶失败" in snap["error"]
        assert snap["result_available"] is False
        assert client.get(f"/api/jobs/{job_id}/result").status_code == 409
        job = app.extensions["job_manager"].get(job_id)
        assert not job.result_path.exists()
        assert not job.result_path.with_name(job.result_path.name + ".part").exists()
        assert snap["temp_files_left"] == 0


def test_failed_batch_rejects_later_submissions(client):
    batch_id = upload_batch(client, [(str(i), "A") for i in range(20)], fault=1) \
        .get_json()["batch_id"]
    assert wait_batch(client, batch_id)["state"] == "failed"

    res = submit_job(client, batch_id, [("1", "A")])
    assert res.status_code == 409
    assert "分桶失败" in res.get_json()["error"]


def test_probe_failure_leaves_no_partial_result(client):
    batch_id = upload_batch(client, [(str(i), "A") for i in range(30)]) \
        .get_json()["batch_id"]
    wait_batch(client, batch_id)
    # Fail the probe's own writes (unmatched-debit output write is the 1st).
    job_id = submit_job(client, batch_id, [("1", "MISSING")], fault=0).get_json()["job_id"]
    snap = wait_job(client, job_id)
    assert snap["state"] == "failed"
    assert snap["result_available"] is False
    assert client.get(f"/api/jobs/{job_id}/result").status_code == 409


def test_batches_listed(client):
    first = upload_batch(client, [("1", "A")]).get_json()["batch_id"]
    second = upload_batch(client, [("2", "B")]).get_json()["batch_id"]
    wait_batch(client, first)
    wait_batch(client, second)
    listed = client.get("/api/batches").get_json()["batches"]
    ids = [b["batch_id"] for b in listed]
    assert first in ids and second in ids
    assert all(b["state"] == "ready" for b in listed)
