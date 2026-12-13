# ml-agent

An agent you message on Slack or WhatsApp that changes, trains, evaluates and deploys an ML model.
Built in phases to learn ML infra, inference, AI agents and AI coding.

- [x] Phase 0: repo, tooling, CI
- [x] Phase 1: manual pipeline on Modal (train → eval → promote → serve)
- [x] Phase 2: Slack bot with fixed commands (runs on your laptop)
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
ml/report.py     run summaries shared by the CLI and the bot
gateway/ops.py   operations (train, promote, rollback, deploy, ask): Phase 3's agent tools
gateway/slack_bot.py  Slack bot (Socket Mode) with approval buttons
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

## Slack bot

Needs `SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN` and `SLACK_ALLOWED_USERS` in `.env`.

```bash
uv run modal deploy -m ml.app          # once, and again whenever ml/ changes
uv run python -m gateway.slack_bot     # keep running; Ctrl+C to stop
```

DM the bot (or @mention it in a channel it's in): `help`, `runs`, `configs`, `train exp1`,
`promote <run_id>`, `rollback`, `ask <prompt>`. Promote and rollback ask for approval with buttons.
Training runs on Modal, so it continues if the bot stops, but the result is only posted to
Slack while the bot is running.

## Dev

```bash
uv run pytest -q && uv run ruff check . && uv run ruff format --check .
```
