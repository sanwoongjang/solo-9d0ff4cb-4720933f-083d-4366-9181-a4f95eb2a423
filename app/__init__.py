"""Flask trial page for the shared-batch external reconciliation operator."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file

from . import batches, external_join, jobs

DATA_DIR = Path(os.environ.get("RECON_DATA_DIR", "/data"))


def create_app(data_dir: Path | None = None, testing: bool = False) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = jobs.MAX_UPLOAD_BYTES + 16 * 1024 * 1024
    app.config["TESTING"] = testing
    data_path = Path(data_dir) if data_dir else DATA_DIR
    registry = batches.BatchRegistry(data_path)
    manager = jobs.JobManager(data_path, registry)
    app.extensions["batch_registry"] = registry
    app.extensions["job_manager"] = manager

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            default_limit=external_join.DEFAULT_BUFFER_LIMIT,
            min_limit=external_join.MIN_BUFFER_LIMIT,
        )

    # -- Step 1: upload a receipt CSV once, get a batch id back --------------
    @app.post("/api/batches")
    def create_batch():
        receipt = request.files.get("receipt_csv")
        if receipt is None:
            return jsonify(error="需要上传支付回执 CSV"), 400

        raw_fault = request.form.get("fault_after_writes", "").strip()
        fault_after: int | None = None
        if raw_fault:
            try:
                fault_after = int(raw_fault)
            except ValueError:
                return jsonify(error="故障注入次数必须是整数"), 400
            if fault_after < 0:
                return jsonify(error="故障注入次数不能为负"), 400

        batch = registry.create(fault_after_writes=fault_after)
        try:
            jobs.save_upload(receipt, batch.receipt_path)
        except ValueError as exc:
            shutil.rmtree(batch.root, ignore_errors=True)
            registry._discard(batch.batch_id)
            return jsonify(error=str(exc)), 400

        # The receipt pass runs in a background thread; the response returns
        # the batch id immediately so the page can poll progress.
        registry.start_bucketing(batch)
        return jsonify(batch.snapshot()), 202

    @app.get("/api/batches")
    def list_batches():
        return jsonify(batches=[b.snapshot() for b in registry.list_recent()])

    @app.get("/api/batches/<batch_id>")
    def batch_status(batch_id: str):
        try:
            batch = registry.get(batch_id)
        except batches.BatchNotFound:
            abort(404)
        return jsonify(batch.snapshot())

    # -- Step 2: submit a debit CSV against a previously uploaded batch ------
    @app.post("/api/jobs")
    def create_job():
        debit = request.files.get("debit_csv")
        if debit is None:
            return jsonify(error="需要上传扣款 CSV"), 400

        batch_id = (request.form.get("batch_id") or "").strip()
        if not batch_id:
            return jsonify(error="需要指定回执批次号 batch_id"), 400
        try:
            batch = registry.get(batch_id)
        except batches.BatchNotFound:
            return jsonify(error=f"回执批次不存在：{batch_id}"), 404

        raw_limit = request.form.get("buffer_limit", str(external_join.DEFAULT_BUFFER_LIMIT))
        try:
            limit = int(raw_limit)
        except ValueError:
            return jsonify(error="缓存上限必须是整数"), 400
        if limit < external_join.MIN_BUFFER_LIMIT:
            return jsonify(
                error=f"缓存上限至少为 {external_join.MIN_BUFFER_LIMIT} 条"
            ), 400

        raw_fault = request.form.get("fault_after_writes", "").strip()
        fault_after: int | None = None
        if raw_fault:
            try:
                fault_after = int(raw_fault)
            except ValueError:
                return jsonify(error="故障注入次数必须是整数"), 400
            if fault_after < 0:
                return jsonify(error="故障注入次数不能为负"), 400

        # Fail closed: a failed batch rejects every new submission, and work
        # may still be registered while bucketing is in progress.
        try:
            batch.require_acceptable()
        except batches.BatchUnavailable as exc:
            return jsonify(error=str(exc)), 409

        job = manager.create_job(batch=batch, limit=limit,
                                 fault_after_writes=fault_after)
        try:
            jobs.save_upload(debit, job.debit_path)
        except ValueError as exc:
            shutil.rmtree(job.root, ignore_errors=True)
            manager._discard(job.job_id)
            return jsonify(error=str(exc)), 400

        manager.start(job)
        return jsonify(job.snapshot()), 202

    @app.get("/healthz")
    def healthz():
        return jsonify(status="ok")

    @app.get("/api/jobs/<job_id>")
    def job_status(job_id: str):
        try:
            job = manager.get(job_id)
        except jobs.JobNotFound:
            abort(404)
        return jsonify(job.snapshot())

    @app.get("/api/jobs/<job_id>/result")
    def job_result(job_id: str):
        try:
            job = manager.get(job_id)
        except jobs.JobNotFound:
            abort(404)
        snapshot = job.snapshot()
        if not snapshot["result_available"]:
            return jsonify(error="结果尚未完整写出，暂不可下载"), 409
        return send_file(
            job.result_path,
            mimetype="text/csv",
            as_attachment=True,
            download_name="reconciliation-pairs.csv",
        )

    @app.errorhandler(413)
    def too_large(_exc):
        return jsonify(error="上传内容过大"), 413

    return app


def main() -> None:
    app = create_app()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), threaded=True)


if __name__ == "__main__":
    main()
