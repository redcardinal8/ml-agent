"""Parsing Slack message text into commands. Pure functions, no Slack or Modal imports."""

from __future__ import annotations

import re
from dataclasses import dataclass

HELP = """Commands:
• `runs`: list recent training runs and what's in production
• `configs`: list training configs
• `train <config>`: start a training run, e.g. `train exp1` (results posted here when done)
• `promote <run_id>`: deploy a run (asks for approval)
• `rollback`: revert to the previous production model (asks for approval)
• `ask <prompt>`: query the deployed model
• `help`: this message"""

MENTION_RE = re.compile(r"<@[A-Z0-9]+>")


@dataclass
class Command:
    name: str
    arg: str = ""


def parse(text: str) -> Command:
    text = MENTION_RE.sub("", text or "").strip()
    if not text:
        return Command("help")
    name, _, arg = text.partition(" ")
    return Command(name.lower(), arg.strip())


def parse_allowlist(raw: str) -> set[str]:
    return {u.strip() for u in (raw or "").split(",") if u.strip()}
