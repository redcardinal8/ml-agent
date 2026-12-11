# ml-agent

An agent you message on Slack or WhatsApp that changes, trains, evaluates and deploys an ML model.
Built in phases to learn ML infra, inference, AI agents and AI coding.

- [x] Phase 0: repo, tooling, CI
- [x] Phase 1: manual pipeline on Modal (train → eval → promote → serve)
- [ ] Phase 2: Slack bot with fixed commands
- [ ] Phase 3: LLM agent with tools
- [ ] Phase 4: coding agent (edits code through PRs)
- [ ] Phase 5: WhatsApp, canaries, monitoring

## Layout

```
ml/config.py     TrainConfig, loaded from configs/*.yaml
ml/data.py       formatting, loss masking, padding (pure Python, tested)
ml/registry.py   runs + production pointer (pure Python, tested)
ml/app.py        Modal jobs: train_job, eval_job, registry_op + CLI entrypoints
ml/serve.py      vLLM OpenAI-compatible server on Modal, serves the production run
scripts/query.py call the deployed endpoint
```

Everything persistent lives on the Modal Volume `ml-agent-vol`:
`/registry.json` and `/runs/<run_id>/{config,metrics,eval,train_log}.json`, `adapter/`, `merged/`.
Hugging Face downloads are cached on a separate volume, `ml-agent-hf-cache`.

## Setup (once)

```bash
uv sync
uv run modal setup                     # browser login
# Set a spending limit in the Modal dashboard: Settings → Usage & Billing
KEY=$(openssl rand -hex 24)
uv run modal secret create ml-agent-api-key API_KEY=$KEY
cp .env.example .env && sed -i '' "s/^API_KEY=$/API_KEY=$KEY/" .env   # macOS sed
```

## Workflow

```bash
uv run modal run -m ml.app::train --config configs/smoke.yaml   # ~5 min sanity check
uv run modal run -m ml.app::train --config configs/exp1.yaml    # real run
uv run modal run -m ml.app::runs                                # list runs + production
uv run modal run -m ml.app::promote --run-id <run_id>
uv run modal deploy -m ml.serve                                 # put SERVE_URL in .env
uv run python scripts/query.py "Write a haiku about GPUs"
uv run modal run -m ml.app::rollback && uv run modal deploy -m ml.serve
```

## Dev

```bash
uv run pytest -q && uv run ruff check . && uv run ruff format --check .
```
