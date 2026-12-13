import pytest

from gateway import commands, ops
from ml import registry
from ml.report import format_runs


def test_parse_strips_mentions_and_lowercases():
    assert commands.parse("<@U123ABC> Train exp1") == commands.Command("train", "exp1")
    assert commands.parse("ask  what is a GPU? ") == commands.Command("ask", "what is a GPU?")
    assert commands.parse("<@U123ABC>") == commands.Command("help")


def test_parse_allowlist():
    assert commands.parse_allowlist(" U1, U2 ,,") == {"U1", "U2"}
    assert commands.parse_allowlist("") == set()


@pytest.mark.parametrize("name", ["../secrets", "exp1.yaml", "a/b", ""])
def test_load_config_rejects_bad_names(name):
    with pytest.raises(ops.UserError):
        ops.load_config(name)


def test_load_config_unknown_lists_available():
    with pytest.raises(ops.UserError, match="exp1"):
        ops.load_config("does-not-exist")


def test_check_promotable():
    reg = registry.empty()
    registry.add_run(reg, "20261211-071503-exp1", {})
    with pytest.raises(ops.UserError, match="status"):
        ops.check_promotable("20261211-071503-exp1", reg)
    registry.finish_run(reg, "20261211-071503-exp1", "succeeded", {"eval_loss": 1.2})
    assert ops.check_promotable("20261211-071503-exp1", reg)["status"] == "succeeded"
    with pytest.raises(ops.UserError, match="Invalid"):
        ops.check_promotable("x; rm -rf /", reg)


def test_format_runs_marks_production():
    reg = registry.empty()
    registry.add_run(reg, "20261211-071503-exp1", {})
    registry.finish_run(reg, "20261211-071503-exp1", "succeeded", {"eval_loss": 1.2488})
    registry.promote(reg, "20261211-071503-exp1")
    out = format_runs(reg)
    assert "1.2488" in out and "← production" in out
