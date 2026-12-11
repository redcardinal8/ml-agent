# ml-agent

- Python 3.12, managed with uv. Run tools via `uv run`.
- Before finishing a change: `uv run ruff check . && uv run ruff format . && uv run pytest -q`.
- Keep `ml/data.py`, `ml/registry.py` and `ml/config.py` free of torch/GPU imports so tests run on CPU and in CI.
  GPU-only imports go inside the Modal function bodies in `ml/app.py` and `ml/serve.py`.
- New experiments: add a YAML in `configs/` instead of changing defaults in `TrainConfig`.
- Never commit `.env` or secrets. Secrets live in Modal Secrets.
- Package versions are pinned in the Modal images in `ml/app.py` and `ml/serve.py`; change them deliberately.
- Don't run GPU jobs (`modal run`, `modal deploy`) without the user asking: they cost money.
