"""Training config: one YAML file per experiment in configs/."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class TrainConfig:
    name: str
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    dataset: str = "yahma/alpaca-cleaned"
    n_train: int = 2000
    n_eval: int = 200
    max_len: int = 512
    seed: int = 42

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # Optimization
    epochs: int = 1
    batch_size: int = 8
    grad_accum: int = 2
    lr: float = 2e-4
    lr_scheduler: str = "cosine"
    warmup_ratio: float = 0.05
    log_every: int = 10

    # Compute guardrails
    gpu: str = "L4"
    max_minutes: int = 60

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> TrainConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        import yaml  # local-only: Modal containers receive the parsed dict, not the YAML file

        data = yaml.safe_load(Path(path).read_text()) or {}
        data.setdefault("name", Path(path).stem)
        return cls.from_dict(data)
