from pathlib import Path

import pytest

from ml.config import TrainConfig


@pytest.mark.parametrize("path", sorted(Path("configs").glob("*.yaml")))
def test_repo_configs_load(path):
    cfg = TrainConfig.from_yaml(path)
    assert cfg.name == path.stem


def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("lerning_rate: 0.1\n")
    with pytest.raises(ValueError, match="lerning_rate"):
        TrainConfig.from_yaml(p)
