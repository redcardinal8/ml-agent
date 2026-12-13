"""Model registry: a JSON file on the Modal Volume tracking runs and which one is in production.

Pure functions over a dict so they are easy to test; the Modal functions in ml/app.py handle I/O.
Later, the agent's tools (list_runs, deploy, rollback) will call these.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

RUN_ID_RE = re.compile(r"^\d{8}-\d{6}-[A-Za-z0-9_-]+$")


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


def new_run_id(config_name: str) -> str:
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{config_name}"


def active_runs(reg: dict, max_age: timedelta = timedelta(hours=3)) -> list[str]:
    """Runs still marked 'running' that started recently.

    The age cutoff ignores runs that crashed without updating the registry, which would
    otherwise show as 'running' forever (like the first smoke run).
    """
    cutoff = datetime.now(UTC) - max_age
    return [
        run_id
        for run_id, r in reg["runs"].items()
        if r["status"] == "running" and datetime.fromisoformat(r["created_at"]) > cutoff
    ]
