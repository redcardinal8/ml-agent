"""Human-readable summaries of runs, shared by the CLI and the Slack bot."""

from __future__ import annotations


def format_summary(result: dict) -> str:
    """Summarize a train_and_eval result: steps, base vs tuned eval loss, sample outputs."""
    m, ev, base = result["train"], result["eval"], result["base"]
    lines = [
        f"Run {result['run_id']}: {m['steps']} steps in {m['train_seconds']}s",
        f"  base  eval_loss={base['eval_loss']:.4f}  ppl={base['eval_ppl']:.2f}",
        f"  tuned eval_loss={ev['eval_loss']:.4f}  ppl={ev['eval_ppl']:.2f}",
    ]
    for smp in ev["samples"]:
        lines.append(f"\n> {smp['prompt']}\n{smp['response']}")
    return "\n".join(lines)


def format_runs(reg: dict, limit: int = 10) -> str:
    """Most recent runs first, with production marked."""
    prod = reg.get("production")
    lines = [f"production: {prod or 'base model'}"]
    for run_id in sorted(reg["runs"], reverse=True)[:limit]:
        r = reg["runs"][run_id]
        loss = r.get("metrics", {}).get("eval_loss")
        loss_s = f"{loss:.4f}" if loss is not None else "-"
        marker = " ← production" if run_id == prod else ""
        lines.append(f"{run_id:34s} {r['status']:10s} eval_loss={loss_s}{marker}")
    if len(reg["runs"]) > limit:
        lines.append(f"... and {len(reg['runs']) - limit} older")
    return "\n".join(lines)
