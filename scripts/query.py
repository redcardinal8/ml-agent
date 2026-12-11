"""Send a prompt to the deployed model.

    uv run python scripts/query.py "Write a haiku about GPUs"
Reads API_KEY and SERVE_URL from .env (or the environment).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from openai import OpenAI


def load_env(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def main() -> None:
    load_env()
    prompt = " ".join(sys.argv[1:]) or "Say hello in five words."
    client = OpenAI(
        base_url=os.environ["SERVE_URL"].rstrip("/") + "/v1",
        api_key=os.environ["API_KEY"],
        timeout=600,
    )
    start = time.time()
    resp = client.chat.completions.create(
        model="ml-agent", messages=[{"role": "user", "content": prompt}], max_tokens=256
    )
    print(resp.choices[0].message.content)
    print(
        f"\n[{time.time() - start:.1f}s, {resp.usage.completion_tokens} tokens; "
        "the first call after idle includes a cold start]"
    )


if __name__ == "__main__":
    main()
