import pytest

from ml import registry


def _reg_with(*run_ids, status="succeeded"):
    reg = registry.empty()
    for r in run_ids:
        registry.add_run(reg, r, {"name": r})
        registry.finish_run(reg, r, status, {"eval_loss": 1.0})
    return reg


def test_promote_and_rollback():
    reg = _reg_with("a", "b")
    registry.promote(reg, "a")
    registry.promote(reg, "b")
    assert reg["production"] == "b"
    assert registry.rollback(reg) == "a"
    assert registry.rollback(reg) is None
    with pytest.raises(ValueError):
        registry.rollback(reg)


def test_cannot_promote_failed_or_unknown_run():
    reg = _reg_with("bad", status="failed")
    with pytest.raises(ValueError):
        registry.promote(reg, "bad")
    with pytest.raises(KeyError):
        registry.promote(reg, "missing")


def test_active_runs_ignores_stale_and_finished():
    from datetime import UTC, datetime, timedelta

    reg = _reg_with("done")
    registry.add_run(reg, "fresh", {})
    registry.add_run(reg, "stale", {})
    reg["runs"]["stale"]["created_at"] = (datetime.now(UTC) - timedelta(hours=5)).isoformat()
    assert registry.active_runs(reg) == ["fresh"]


def test_new_run_id_matches_pattern():
    assert registry.RUN_ID_RE.match(registry.new_run_id("exp1"))
