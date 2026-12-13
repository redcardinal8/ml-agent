"""Operations the bot can perform. Each one is a plain function so Phase 3's LLM agent can
call the same code as tools.

Requires the training app to be deployed (`uv run modal deploy -m ml.app`) so its functions
can be looked up by name and survive this process exiting.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import modal

from ml import registry
from ml.config import TrainConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
TRAIN_APP = "ml-agent"
CONFIG_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class UserError(Exception):
    """A problem with the request; the message is shown to the user as-is."""


def _fn(name: str) -> modal.Function:
    return modal.Function.from_name(TRAIN_APP, name)


def list_configs() -> list[str]:
    return sorted(p.stem for p in CONFIGS_DIR.glob("*.yaml"))


def get_registry() -> dict:
    return _fn("registry_op").remote("get")


def load_config(name: str) -> TrainConfig:
    if not CONFIG_NAME_RE.match(name):
        raise UserError(f"Invalid config name {name!r}")
    path = CONFIGS_DIR / f"{name}.yaml"
    if not path.exists():
        raise UserError(f"No config {name!r}. Available: {', '.join(list_configs())}")
    return TrainConfig.from_yaml(path)


def start_training(config_name: str) -> tuple[str, modal.FunctionCall]:
    """Spawn train+eval on Modal. Returns immediately with the run id and a handle to wait on."""
    cfg = load_config(config_name)
    active = registry.active_runs(get_registry())
    if active:  # guardrail: one training job at a time
        raise UserError(f"A run is already in progress: {', '.join(active)}")
    run_id = registry.new_run_id(cfg.name)
    return run_id, _fn("train_and_eval").spawn(cfg.to_dict(), run_id)


def check_promotable(run_id: str, reg: dict) -> dict:
    if not registry.RUN_ID_RE.match(run_id):
        raise UserError(f"Invalid run id {run_id!r}")
    run = reg["runs"].get(run_id)
    if run is None:
        raise UserError(f"Unknown run {run_id!r}. Try `runs`.")
    if run["status"] != "succeeded":
        raise UserError(f"Run {run_id} has status {run['status']!r}; only succeeded runs deploy.")
    if reg["production"] == run_id:
        raise UserError(f"{run_id} is already in production.")
    return run


def promote(run_id: str) -> dict:
    return _fn("registry_op").remote("promote", run_id)


def rollback() -> dict:
    return _fn("registry_op").remote("rollback")


def deploy_serving() -> None:
    """Redeploy the inference server so new containers load the current production run."""
    proc = subprocess.run(
        [sys.executable, "-m", "modal", "deploy", "-m", "ml.serve"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=15 * 60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"modal deploy failed:\n{(proc.stderr or proc.stdout)[-1500:]}")


def ask(prompt: str, max_tokens: int = 256) -> str:
    from openai import OpenAI

    client = OpenAI(
        base_url=os.environ["SERVE_URL"].rstrip("/") + "/v1",
        api_key=os.environ["API_KEY"],
        timeout=600,
    )
    resp = client.chat.completions.create(
        model="ml-agent", messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens
    )
    return resp.choices[0].message.content
