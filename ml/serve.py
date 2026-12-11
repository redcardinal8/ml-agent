"""Inference server: vLLM's OpenAI-compatible API on a Modal GPU.

Serves whichever run registry.json marks as production (or the base model if none).
    uv run modal deploy -m ml.serve      # deploy / redeploy after promote or rollback
    uv run modal serve -m ml.serve       # dev mode: hot-reloading temporary URL
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

VOL_PATH = Path("/vol")
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SERVED_NAME = "ml-agent"
PORT = 8000

app = modal.App("ml-agent-serve")
HF_CACHE_PATH = Path("/hf-cache")
volume = modal.Volume.from_name("ml-agent-vol", create_if_missing=True)
hf_cache = modal.Volume.from_name("ml-agent-hf-cache", create_if_missing=True)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.35.0")
    .env({"HF_HOME": str(HF_CACHE_PATH)})
)


def _production_model_path() -> tuple[str, str]:
    reg_path = VOL_PATH / "registry.json"
    if reg_path.exists():
        prod = json.loads(reg_path.read_text()).get("production")
        if prod:
            return str(VOL_PATH / "runs" / prod / "merged"), prod
    return BASE_MODEL, "base"


@app.function(
    image=vllm_image,
    gpu="L4",
    volumes={VOL_PATH: volume, HF_CACHE_PATH: hf_cache},
    secrets=[modal.Secret.from_name("ml-agent-api-key", required_keys=["API_KEY"])],
    max_containers=1,  # cost guardrail: never more than one GPU for serving
    scaledown_window=5 * 60,  # scale to zero after 5 idle minutes
    timeout=60 * 60,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=PORT, startup_timeout=10 * 60)
def serve():
    model_path, run_id = _production_model_path()
    print(f"Serving run={run_id} from {model_path}")
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--served-model-name",
        SERVED_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
        "--max-model-len",
        "4096",
        "--api-key",
        os.environ["API_KEY"],
    ]
    subprocess.Popen(cmd)
