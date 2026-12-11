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
