"""Model registry: a JSON file on the Modal Volume tracking runs and which one is in production.

Pure functions over a dict so they are easy to test; the Modal functions in ml/app.py handle I/O.
Later, the agent's tools (list_runs, deploy, rollback) will call these.
"""

from __future__ import annotations

from datetime import UTC, datetime


def empty() -> dict:
    return {"runs": {}, "production": None, "history": []}


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def add_run(reg: dict, run_id: str, config: dict) -> None:
    reg["runs"][run_id] = {"config": config, "status": "running", "created_at": now()}


def finish_run(reg: dict, run_id: str, status: str, metrics: dict | None = None) -> None:
    run = reg["runs"][run_id]
    run["status"] = status
    run["finished_at"] = now()
    if metrics:
        run.setdefault("metrics", {}).update(metrics)


def promote(reg: dict, run_id: str) -> None:
    run = reg["runs"].get(run_id)
    if run is None:
        raise KeyError(f"Unknown run: {run_id}")
    if run["status"] != "succeeded":
        raise ValueError(f"Run {run_id} has status {run['status']!r}; only succeeded runs deploy")
    reg["history"].append({"run_id": run_id, "previous": reg["production"], "at": now()})
    reg["production"] = run_id


def rollback(reg: dict) -> str | None:
    """Revert production to what it was before the last promotion. Returns the new production."""
    if not reg["history"]:
        raise ValueError("Nothing to roll back")
    last = reg["history"].pop()
    reg["production"] = last["previous"]
    return reg["production"]
