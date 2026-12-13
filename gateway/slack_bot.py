"""Slack bot (Phase 2): fixed commands, no LLM yet. Runs on your laptop via Socket Mode.

    uv run modal deploy -m ml.app      # once, and after changing ml/
    uv run python -m gateway.slack_bot

DM the bot, or @mention it in a channel it's been invited to. It replies in a thread.
"""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor

from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

from gateway import commands, ops
from gateway.env import load_env, require
from ml.report import format_runs, format_summary

load_env()
require("SLACK_BOT_TOKEN", "SLACK_APP_TOKEN", "SLACK_ALLOWED_USERS")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("slack_bot")

ALLOWED_USERS = commands.parse_allowlist(os.environ["SLACK_ALLOWED_USERS"])
app = App(token=os.environ["SLACK_BOT_TOKEN"])
# Slack needs an ack within 3 seconds, so real work runs on these threads.
workers = ThreadPoolExecutor(max_workers=8)


class Reply:
    """Posts into one Slack thread."""

    def __init__(self, client, channel: str, thread_ts: str):
        self.client, self.channel, self.thread_ts = client, channel, thread_ts

    def say(self, text: str, blocks: list | None = None) -> None:
        self.client.chat_postMessage(
            channel=self.channel, thread_ts=self.thread_ts, text=text, blocks=blocks
        )

    def react(self, ts: str, emoji: str) -> None:
        try:
            self.client.reactions_add(channel=self.channel, timestamp=ts, name=emoji)
        except Exception:  # cosmetic; ignore e.g. "already_reacted"
            pass


def code(text: str) -> str:
    return f"```{text}```"


def run_safely(reply: Reply, fn, *args) -> None:
    """Run fn on a worker thread and turn any error into a Slack message."""

    def wrapper():
        try:
            fn(reply, *args)
        except ops.UserError as e:
            reply.say(f":warning: {e}")
        except Exception as e:
            log.exception("command failed")
            reply.say(f":x: {type(e).__name__}: {str(e)[:1500]}")

    workers.submit(wrapper)


# ---------- commands ----------


def cmd_runs(reply: Reply, _arg: str) -> None:
    reply.say(code(format_runs(ops.get_registry())))


def cmd_configs(reply: Reply, _arg: str) -> None:
    reply.say("Configs: " + ", ".join(f"`{c}`" for c in ops.list_configs()))


def cmd_train(reply: Reply, arg: str) -> None:
    if not arg:
        raise ops.UserError("Usage: `train <config>`, e.g. `train exp1`")
    run_id, call = ops.start_training(arg)
    reply.say(f":rocket: Started `{run_id}`. I'll post results in this thread when it's done.")
    result = call.get()  # blocks this worker thread until train + eval finish on Modal
    reply.say(
        ":white_check_mark: Training finished.\n"
        + code(format_summary(result))
        + f"\nTo deploy: `promote {run_id}`"
    )


def approval_blocks(text: str, value: dict) -> list:
    v = json.dumps(value)
    return [
        {"type": "section", "text": {"type": "mrkdwn", "text": text}},
        {
            "type": "actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Approve"},
                    "style": "primary",
                    "action_id": "approve",
                    "value": v,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Reject"},
                    "style": "danger",
                    "action_id": "reject",
                    "value": v,
                },
            ],
        },
    ]


def cmd_promote(reply: Reply, arg: str) -> None:
    if not arg:
        raise ops.UserError("Usage: `promote <run_id>` (see `runs`)")
    reg = ops.get_registry()
    run = ops.check_promotable(arg, reg)
    prod = reg["production"]
    new_loss = run.get("metrics", {}).get("eval_loss")
    old_loss = reg["runs"].get(prod, {}).get("metrics", {}).get("eval_loss") if prod else None
    fmt = lambda x: f"{x:.4f}" if x is not None else "n/a"  # noqa: E731
    text = (
        f"*Deploy `{arg}` to production?*\n"
        f"Current: `{prod or 'base model'}` (eval_loss {fmt(old_loss)})\n"
        f"New: `{arg}` (eval_loss {fmt(new_loss)})"
    )
    reply.say(text, blocks=approval_blocks(text, {"op": "promote", "run_id": arg}))


def cmd_rollback(reply: Reply, _arg: str) -> None:
    reg = ops.get_registry()
    if not reg["history"]:
        raise ops.UserError("Nothing to roll back.")
    target = reg["history"][-1]["previous"] or "base model"
    text = f"*Roll back production from `{reg['production']}` to `{target}`?*"
    reply.say(text, blocks=approval_blocks(text, {"op": "rollback"}))


def cmd_ask(reply: Reply, arg: str) -> None:
    if not arg:
        raise ops.UserError("Usage: `ask <prompt>`")
    reply.say(":hourglass_flowing_sand: Asking the model (a cold start can take ~2 min)...")
    reply.say(ops.ask(arg))


def cmd_help(reply: Reply, _arg: str) -> None:
    reply.say(commands.HELP)


COMMANDS = {
    "runs": cmd_runs,
    "configs": cmd_configs,
    "train": cmd_train,
    "promote": cmd_promote,
    "rollback": cmd_rollback,
    "ask": cmd_ask,
    "help": cmd_help,
}


# ---------- Slack event handlers ----------


def handle_message(event: dict, client) -> None:
    reply = Reply(client, event["channel"], event.get("thread_ts") or event["ts"])
    if event.get("user") not in ALLOWED_USERS:
        log.warning("ignored message from non-allowlisted user %s", event.get("user"))
        reply.say("Sorry, I only take commands from my owner.")
        return
    cmd = commands.parse(event.get("text", ""))
    log.info("command %s %r from %s", cmd.name, cmd.arg, event["user"])
    handler = COMMANDS.get(cmd.name)
    if handler is None:
        reply.say(f"Unknown command `{cmd.name}`.\n{commands.HELP}")
        return
    reply.react(event["ts"], "eyes")
    run_safely(reply, handler, cmd.arg)


@app.event("app_mention")
def on_mention(event, client):
    handle_message(event, client)


@app.event("message")
def on_message(event, client):
    # Only plain DMs from humans. Channel messages arrive via app_mention instead;
    # bot messages and edits/deletes (which have a subtype) are ignored.
    if event.get("channel_type") != "im" or event.get("bot_id") or event.get("subtype"):
        return
    handle_message(event, client)


def release(reply: Reply, op: str, run_id: str | None) -> None:
    if op == "promote":
        reg = ops.get_registry()
        ops.check_promotable(run_id, reg)  # re-check: state may have changed since the prompt
        ops.promote(run_id)
    else:
        reg = ops.rollback()
    prod = run_id if op == "promote" else (reg["production"] or "base model")
    reply.say(f"Production is now `{prod}`. Redeploying the inference server (~1-2 min)...")
    ops.deploy_serving()
    reply.say(f":white_check_mark: Deployed. New requests are served by `{prod}`.")


@app.action("approve")
@app.action("reject")
def on_approval(ack, body, client):
    ack()
    user = body["user"]["id"]
    msg = body["message"]
    channel = body["channel"]["id"]
    reply = Reply(client, channel, msg.get("thread_ts") or msg["ts"])
    if user not in ALLOWED_USERS:
        reply.say(f"<@{user}> isn't allowed to approve deployments.")
        return
    action = body["actions"][0]
    value = json.loads(action["value"])
    approved = action["action_id"] == "approve"
    original = msg["blocks"][0]["text"]["text"]
    verdict = (
        f":white_check_mark: Approved by <@{user}>"
        if approved
        else f":no_entry: Rejected by <@{user}>"
    )
    # Replace the buttons so the approval can't be clicked twice.
    client.chat_update(
        channel=channel,
        ts=msg["ts"],
        text=f"{original}\n{verdict}",
        blocks=[{"type": "section", "text": {"type": "mrkdwn", "text": f"{original}\n{verdict}"}}],
    )
    if approved:
        run_safely(reply, release, value["op"], value.get("run_id"))


def main() -> None:
    log.info("Starting Slack bot (Socket Mode); allowed users: %s", ", ".join(ALLOWED_USERS))
    SocketModeHandler(app, os.environ["SLACK_APP_TOKEN"]).start()


if __name__ == "__main__":
    main()
