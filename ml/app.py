"""Modal jobs: training, evaluation and registry operations.

Usage (from the repo root):
    uv run modal run -m ml.app::train --config configs/exp1.yaml
    uv run modal run -m ml.app::runs
    uv run modal run -m ml.app::promote --run-id <run_id>
    uv run modal run -m ml.app::rollback
Then (re)deploy the inference server so it picks up the production model:
    uv run modal deploy -m ml.serve
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

from ml import registry
from ml.config import TrainConfig

APP_NAME = "ml-agent"
VOL_PATH = Path("/vol")
REGISTRY_PATH = VOL_PATH / "registry.json"
RUNS_DIR = VOL_PATH / "runs"
# Hugging Face downloads get their own volume: the HF downloader keeps log files open, and
# Modal can't reload() a volume while files on it are open (which broke registry updates).
HF_CACHE_PATH = Path("/hf-cache")
HARD_TIMEOUT_S = 2 * 60 * 60  # absolute cap per job, whatever the config says

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("ml-agent-vol", create_if_missing=True)
hf_cache = modal.Volume.from_name("ml-agent-hf-cache", create_if_missing=True)
GPU_VOLUMES = {VOL_PATH: volume, HF_CACHE_PATH: hf_cache}

train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.15.0",
        "transformers==5.27.0",
        "peft==0.22.0",
        "datasets==5.2.0",
        "accelerate==1.16.0",
        "pyyaml==6.0.4",
    )
    .env({"HF_HOME": str(HF_CACHE_PATH), "TRITON_DEFAULT_FP_FUSION": "1"})
    .add_local_python_source("ml")
)

# CPU-only image for registry operations: no ML libraries, so it starts in seconds.
light_image = modal.Image.debian_slim(python_version="3.12").add_local_python_source("ml")

EVAL_PROMPTS = [
    "Explain what a GPU is to a 10-year-old in two sentences.",
    "Give me three tips for writing clean Python code.",
    "Write a haiku about machine learning.",
]


# ---------- registry I/O (runs inside containers with the volume mounted) ----------


def _load_registry() -> dict:
    volume.reload()
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text())
    return registry.empty()


def _save_registry(reg: dict) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(reg, indent=2))
    volume.commit()


# ---------- shared ML helpers ----------


def _load_eval_split(cfg: TrainConfig):
    from datasets import load_dataset

    from ml.data import split_indices

    ds = load_dataset(cfg.dataset, split="train")
    train_idx, eval_idx = split_indices(len(ds), cfg.n_train, cfg.n_eval, cfg.seed)
    return ds.select(train_idx), ds.select(eval_idx)


def _batches(tokenized: list[dict], batch_size: int, pad_id: int, device: str):
    import torch

    from ml.data import pad_batch

    for i in range(0, len(tokenized), batch_size):
        b = pad_batch(tokenized[i : i + batch_size], pad_id)
        yield {k: torch.tensor(v, device=device) for k, v in b.items()}


def _mean_token_loss(model, tokenized: list[dict], pad_id: int, batch_size: int = 8) -> float:
    """Average cross-entropy per response token (not per batch), so runs are comparable."""
    import torch

    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in _batches(tokenized, batch_size, pad_id, "cuda"):
            logits = model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            ).logits
            shift_logits = logits[:, :-1].float()
            shift_labels = batch["labels"][:, 1:]
            loss = torch.nn.functional.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            total_loss += loss.item()
            total_tokens += (shift_labels != -100).sum().item()
    return total_loss / max(total_tokens, 1)


# ---------- remote jobs ----------


@app.function(image=train_image, gpu="L4", volumes=GPU_VOLUMES, timeout=HARD_TIMEOUT_S)
def train_job(cfg_dict: dict, run_id: str) -> dict:
    import math

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

    from ml.data import tokenize_example

    cfg = TrainConfig.from_dict(cfg_dict)
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2))

    reg = _load_registry()
    registry.add_run(reg, run_id, cfg_dict)
    _save_registry(reg)

    try:
        torch.manual_seed(cfg.seed)
        tok = AutoTokenizer.from_pretrained(cfg.base_model)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

        train_ds, eval_ds = _load_eval_split(cfg)
        train_tok = [tokenize_example(tok, ex, cfg.max_len) for ex in train_ds]
        eval_tok = [tokenize_example(tok, ex, cfg.max_len) for ex in eval_ds]

        model = AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=torch.bfloat16).cuda()
        model = get_peft_model(
            model,
            LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                target_modules=cfg.lora_target_modules,
                task_type="CAUSAL_LM",
            ),
        )
        model.print_trainable_parameters()

        micro_batches = math.ceil(len(train_tok) / cfg.batch_size)
        steps_per_epoch = max(micro_batches // cfg.grad_accum, 1)
        total_steps = steps_per_epoch * cfg.epochs
        optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
        sched = get_scheduler(
            cfg.lr_scheduler,
            optim,
            num_warmup_steps=int(cfg.warmup_ratio * total_steps),
            num_training_steps=total_steps,
        )

        log, step, start = [], 0, time.time()
        deadline = start + cfg.max_minutes * 60
        stopped_early = False
        rng = torch.Generator().manual_seed(cfg.seed)

        for epoch in range(cfg.epochs):
            model.train()
            optim.zero_grad()  # drop leftover grads from an incomplete accumulation window
            order = torch.randperm(len(train_tok), generator=rng).tolist()
            shuffled = [train_tok[i] for i in order]
            for micro, batch in enumerate(_batches(shuffled, cfg.batch_size, pad_id, "cuda")):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**batch).loss / cfg.grad_accum
                loss.backward()
                if (micro + 1) % cfg.grad_accum != 0:
                    continue
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                sched.step()
                optim.zero_grad()
                step += 1
                if step % cfg.log_every == 0 or step == total_steps:
                    entry = {
                        "step": step,
                        "epoch": epoch,
                        "loss": loss.item() * cfg.grad_accum,
                        "lr": sched.get_last_lr()[0],
                        "elapsed_s": round(time.time() - start, 1),
                    }
                    log.append(entry)
                    print(json.dumps(entry))
                if time.time() > deadline:
                    print(f"Hit max_minutes={cfg.max_minutes}; stopping early.")
                    stopped_early = True
                    break
            if stopped_early:
                break

        eval_loss = _mean_token_loss(model, eval_tok, pad_id)
        metrics = {
            "eval_loss": eval_loss,
            "eval_ppl": math.exp(eval_loss),
            "steps": step,
            "train_seconds": round(time.time() - start, 1),
            "stopped_early": stopped_early,
        }
        print("metrics:", json.dumps(metrics))

        model.save_pretrained(run_dir / "adapter")
        merged = model.merge_and_unload()
        merged.save_pretrained(run_dir / "merged", safe_serialization=True)
        tok.save_pretrained(run_dir / "merged")
        (run_dir / "train_log.json").write_text(json.dumps(log, indent=2))
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        volume.commit()

        reg = _load_registry()
        registry.finish_run(reg, run_id, "succeeded", metrics)
        _save_registry(reg)
        return metrics
    except Exception as e:
        try:
            reg = _load_registry()
            registry.finish_run(reg, run_id, "failed", {"error": repr(e)[:500]})
            _save_registry(reg)
        except Exception as reg_err:  # don't hide the original error behind this one
            print(f"Could not mark run as failed in registry: {reg_err!r}")
        raise


@app.function(image=train_image, gpu="L4", volumes=GPU_VOLUMES, timeout=30 * 60)
def eval_job(cfg_dict: dict, run_id: str | None) -> dict:
    """Evaluate a run's merged model, or the base model if run_id is None.

    Uses the same held-out split as training so numbers are comparable across runs.
    """
    import math

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ml.data import tokenize_example

    cfg = TrainConfig.from_dict(cfg_dict)
    volume.reload()
    model_path = str(RUNS_DIR / run_id / "merged") if run_id else cfg.base_model
    tok = AutoTokenizer.from_pretrained(model_path)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).cuda()

    _, eval_ds = _load_eval_split(cfg)
    eval_tok = [tokenize_example(tok, ex, cfg.max_len) for ex in eval_ds]
    loss = _mean_token_loss(model, eval_tok, pad_id)

    samples = []
    for prompt in EVAL_PROMPTS:
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        ids = tok(text, return_tensors="pt").to("cuda")
        out = model.generate(**ids, max_new_tokens=128, do_sample=False)
        reply = tok.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True)
        samples.append({"prompt": prompt, "response": reply})

    result = {
        "model": model_path,
        "eval_loss": loss,
        "eval_ppl": math.exp(loss),
        "samples": samples,
    }
    out_dir = RUNS_DIR / (run_id or f"base-{cfg.base_model.replace('/', '--')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(json.dumps(result, indent=2))
    volume.commit()
    return result


@app.function(image=light_image, volumes={VOL_PATH: volume})
def registry_op(op: str, run_id: str | None = None) -> dict:
    reg = _load_registry()
    if op == "promote":
        registry.promote(reg, run_id)
        _save_registry(reg)
    elif op == "rollback":
        registry.rollback(reg)
        _save_registry(reg)
    elif op != "get":
        raise ValueError(f"Unknown op {op!r}")
    return reg


# ---------- local entrypoints (run on your laptop, call the remote jobs) ----------


@app.local_entrypoint()
def train(config: str):
    cfg = TrainConfig.from_yaml(config)
    run_id = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{cfg.name}"
    print(f"Starting run {run_id} on {cfg.gpu}")

    metrics = train_job.with_options(gpu=cfg.gpu).remote(cfg.to_dict(), run_id)

    # Evaluate the new model and the base model in parallel for comparison.
    run_eval = eval_job.spawn(cfg.to_dict(), run_id)
    base_eval = eval_job.spawn(cfg.to_dict(), None)
    run_res, base_res = run_eval.get(), base_eval.get()

    print(f"\nRun {run_id}: {metrics['steps']} steps in {metrics['train_seconds']}s")
    print(f"  base  eval_loss={base_res['eval_loss']:.4f}  ppl={base_res['eval_ppl']:.2f}")
    print(f"  tuned eval_loss={run_res['eval_loss']:.4f}  ppl={run_res['eval_ppl']:.2f}")
    for s in run_res["samples"]:
        print(f"\n> {s['prompt']}\n{s['response']}")
    print(f"\nTo deploy: uv run modal run -m ml.app::promote --run-id {run_id}")


@app.local_entrypoint()
def runs():
    reg = registry_op.remote("get")
    print(f"production: {reg['production']}")
    for run_id, r in sorted(reg["runs"].items()):
        loss = r.get("metrics", {}).get("eval_loss")
        loss_s = f"{loss:.4f}" if loss is not None else "-"
        print(f"  {run_id:40s} {r['status']:10s} eval_loss={loss_s}")


@app.local_entrypoint()
def promote(run_id: str):
    reg = registry_op.remote("promote", run_id)
    print(f"production -> {reg['production']}. Now run: uv run modal deploy -m ml.serve")


@app.local_entrypoint()
def rollback():
    reg = registry_op.remote("rollback")
    print(f"production -> {reg['production']}. Now run: uv run modal deploy -m ml.serve")
