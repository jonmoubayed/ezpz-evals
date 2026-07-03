"""Run launcher for the viewer — the one write path in the UI.

The browser's budget modal POSTs here to *re-run an existing experiment* with a new sample size and
budget cap. We reconstruct the experiment from the stored Run (its dataset_ref / task_ref /
pipelines / scorers), resolve the dataset + task from the project root, enforce the budget the same
way the CLI does (estimate first, refuse if over cap), then execute in a background thread so the
HTTP request returns immediately with a new run_id the UI can poll.

This is deliberately the *only* part of the viewer that is not read-only; everything else reads
SQLite. Cells already cached cost nothing, so re-running is cheap unless inputs changed.
"""
from __future__ import annotations

import platform
import threading
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ezpz.adapters.registry import get_adapter
from ezpz.config.experiment import resolve_dataset, resolve_task
from ezpz.core.result import ResultStatus
from ezpz.core.run import PipelineConfig, Run, RunStatus
from ezpz.core.task import Task
from ezpz.engine.aggregate import pipeline_summary
from ezpz.engine.cache import RawResponseCache
from ezpz.engine.cost import estimate_cost
from ezpz.engine.executor import Executor
from ezpz.store.blobs import BlobStore
from ezpz.store.sqlite import SqliteStore

# new_run_id -> {status, run_id, source, ...}. Shared across handler threads (module-level).
_JOBS: dict[str, dict] = {}
_CANCELS: dict[str, threading.Event] = {}   # run_id -> cooperative-cancel flag
_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _deep_merge(base: dict, patch: dict) -> dict:
    """Deep-merge patch into base.

    - Nested dicts merge recursively.
    - Scalar and list values replace the base value.
    - A ``None`` value in patch deletes the key from the result.
    """
    result = dict(base)
    for k, v in patch.items():
        if v is None:
            result.pop(k, None)
        elif isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def job_status(run_id: str) -> dict:
    with _LOCK:
        job = _JOBS.get(run_id)
        return dict(job) if job else {"status": "unknown", "run_id": run_id}


def cancel(run_id: str) -> dict:
    """Request cooperative cancellation; the run stops after the in-flight cell (kept)."""
    with _LOCK:
        ev = _CANCELS.get(run_id)
        if ev is None or _JOBS.get(run_id, {}).get("status") not in ("running", "starting"):
            return {"status": _JOBS.get(run_id, {}).get("status", "unknown"), "run_id": run_id}
        ev.set()
        _JOBS[run_id]["status"] = "cancelling"
        return dict(_JOBS[run_id])


def launch(
    db_path: str,
    root: str,
    source_run_id: str,
    sample: int,
    cap: float,
    *,
    pipeline_overrides: Optional[dict[str, dict]] = None,
    task: Optional[Task] = None,
    only_pipeline: Optional[str] = None,
    extra_env: Optional[dict[str, str]] = None,
    on_complete: Optional[Callable[[dict], None]] = None,
) -> dict:
    """Validate + budget-check synchronously; on success spawn the run and return its new id.

    Returns a job dict: status is one of refused | error | busy | running (then complete |
    failed | cancelled via job_status).  Never raises for the expected failure modes — the
    UI shows the message.

    Parameters
    ----------
    pipeline_overrides
        Mapping config_hash → config deep-merge patch. Each matching source pipeline gets a
        new PipelineConfig(adapter=same, config=deep_merge(old.config, patch)). Unknown hashes
        → ``{"status": "error"}`` before any side effect.
    task
        Pre-resolved Task to use instead of calling resolve_task from root.
    only_pipeline
        Keep only this pipeline (identified by its SOURCE config_hash after applying overrides).
        Unknown hash → error.
    extra_env
        Merged into the new Run's ``env`` dict.  The built-ins (``python``,
        ``launched_from``) are applied last and cannot be overridden.
    on_complete
        Invoked in the worker thread after ``_JOBS`` is updated with a terminal status
        (complete / cancelled / failed).  Receives a copy of the final job dict.  Any
        exception is swallowed and recorded as ``callback_error`` in the job dict.
    """
    with _LOCK:  # one run at a time — this is a local single-user tool
        if any(j["status"] in ("running", "starting", "cancelling") for j in _JOBS.values()):
            busy = next(j for j in _JOBS.values() if j["status"] in ("running", "starting", "cancelling"))
            return {"status": "busy", "error": f"a run is already in progress ({busy['run_id'][:7]})",
                    "run_id": busy["run_id"]}

    store = SqliteStore(db_path)
    store.init_db()
    try:
        src = store.load_run(source_run_id)
    except Exception as e:
        return {"status": "error", "error": f"unknown run {source_run_id}: {e}"}

    # Validate pipeline_overrides and only_pipeline keys early (before any side effects)
    source_hashes = {pc.config_hash for pc in src.pipelines}
    if pipeline_overrides:
        unknown_overrides = set(pipeline_overrides) - source_hashes
        if unknown_overrides:
            bad = next(iter(unknown_overrides))
            return {"status": "error", "error": f"unknown pipeline {bad}"}
    if only_pipeline is not None and only_pipeline not in source_hashes:
        return {"status": "error", "error": f"unknown pipeline {only_pipeline}"}

    # reconstruct the experiment from the stored run + the on-disk dataset/task
    try:
        dataset = resolve_dataset(root, src.dataset_ref)
        if task is None:
            task = resolve_task(root, src.task_ref)
    except Exception as e:
        return {"status": "error", "error": (
            f"could not resolve {src.dataset_ref} / {src.task_ref} from {root} — launch the viewer "
            f"from your eval project directory (where datasets/ and tasks/ live). ({e})")}

    if sample:
        dataset = dataset.sample(sample)

    # Build pipeline list: apply overrides (deep-merge) and filter by only_pipeline
    new_pipeline_configs: list[PipelineConfig] = []
    for pc in src.pipelines:
        # Filter by source config_hash
        if only_pipeline is not None and pc.config_hash != only_pipeline:
            continue
        if pipeline_overrides and pc.config_hash in pipeline_overrides:
            new_config = _deep_merge(pc.config, pipeline_overrides[pc.config_hash])
            new_pipeline_configs.append(PipelineConfig(adapter=pc.adapter, config=new_config))
        else:
            new_pipeline_configs.append(pc)

    pipelines = [get_adapter(pc.adapter)(pc) for pc in new_pipeline_configs]
    options = src.options.model_copy(update={"budget_usd": cap, "sample": sample or None})

    # Derive task_ref from the RESOLVED task's actual identity (bug fix: not copied from src)
    task_ref = f"{task.name}@{task.version}"

    # Build env: extra_env first, built-ins LAST so they can never be clobbered
    env: dict[str, str] = dict(extra_env or {})
    env["python"] = platform.python_version()
    env["launched_from"] = source_run_id

    new_run = Run(
        run_id=uuid.uuid4().hex[:12], dataset_ref=src.dataset_ref, task_ref=task_ref,
        pipelines=new_pipeline_configs, scorers=src.scorers, options=options,
        env=env,
        status=RunStatus.RUNNING, started_at=_now(),
    )

    # blobs live next to the DB (…/.ezpz/blobs), not relative to the server's cwd
    cache = RawResponseCache(store, BlobStore(str(Path(db_path).parent / "blobs")))
    est = estimate_cost(new_run, dataset, cache, task.schema_hash())
    if cap is not None and est["estimate_usd"] > cap:
        return {
            "status": "refused", "run_id": new_run.run_id,
            "error": f"estimate ${est['estimate_usd']:.4f} exceeds cap ${cap:.2f}",
            "estimate_usd": est["estimate_usd"],
        }

    cancel_ev = threading.Event()
    job = {
        "status": "running", "run_id": new_run.run_id, "source": source_run_id,
        "estimate_usd": est["estimate_usd"], "uncached_cells": est["uncached_cells"],
        "dataset": src.dataset_ref, "started_at": new_run.started_at,
    }
    with _LOCK:
        _JOBS[new_run.run_id] = job
        _CANCELS[new_run.run_id] = cancel_ev

    def worker() -> None:
        try:
            Executor(store, cache, cap).run(
                new_run, dataset, task, pipelines, src.scorers, should_stop=cancel_ev.is_set)
            results = store.load_results(new_run.run_id)
            summary = pipeline_summary(store.load_scores(new_run.run_id), results)
            errors = sum(1 for r in results if r.status is ResultStatus.ERROR)
            with _LOCK:
                _JOBS[new_run.run_id].update(
                    status="cancelled" if cancel_ev.is_set() else "complete",
                    errors=errors, pipelines=len(summary), finished_at=_now(),
                )
        except Exception as e:  # surface, never crash the server thread
            with _LOCK:
                _JOBS[new_run.run_id].update(status="failed", error=str(e), finished_at=_now())

        # Fire on_complete callback AFTER _JOBS is updated to terminal status.
        # Wrap in try/except — a callback error must never crash the worker or corrupt job state.
        if on_complete is not None:
            with _LOCK:
                final_job = dict(_JOBS[new_run.run_id])
            try:
                on_complete(final_job)
            except Exception as cb_err:
                with _LOCK:
                    _JOBS[new_run.run_id]["callback_error"] = str(cb_err)

    threading.Thread(target=worker, name=f"ezpz-run-{new_run.run_id}", daemon=True).start()
    return job
