"""Load the bundled Shenzhen experiment preset and optional TOML overrides."""

import math
import tomllib
from dataclasses import dataclass, fields
from importlib.resources import files
from pathlib import Path


@dataclass(frozen=True)
class SimulationSettings:
    horizon_seconds: int
    step_seconds: int
    decision_interval_seconds: int
    access_seconds: int
    transfer_estimate_seconds: int

    def __post_init__(self) -> None:
        if self.step_seconds != 1:
            raise ValueError("The Shenzhen SUMO runner uses one-second simulation steps.")


@dataclass(frozen=True)
class PolicySettings:
    hidden_dim: int
    embedding_dim: int


@dataclass(frozen=True)
class SelfPlaySettings:
    episodes: int
    sync_interval: int
    deferral_penalty: float
    individual_reward_weight: float
    epsilon: float
    learning_rate: float
    lr_step_episodes: int
    lr_decay_factor: float
    encoder_grad_clip: float
    policy_grad_clip: float
    unfinished_wait_seconds: float
    decision_batch_size: int

    def __post_init__(self) -> None:
        if self.lr_decay_factor > 1:
            raise ValueError("StepLR decay factor must be at most 1.")


@dataclass(frozen=True)
class EvaluationSettings:
    pcpr_percent: tuple[int, ...]


@dataclass(frozen=True)
class ExperimentSettings:
    simulation: SimulationSettings
    policy: PolicySettings
    self_play: SelfPlaySettings
    evaluation: EvaluationSettings


def load_settings(path: Path | None = None) -> ExperimentSettings:
    """Overlay an optional TOML file on the packaged paper defaults."""
    resource = files("shenzhen_repro").joinpath("shenzhen-paper.toml")
    sections = tomllib.loads(resource.read_text(encoding="utf-8"))
    if path is not None:
        with path.expanduser().open("rb") as handle:
            overrides = tomllib.load(handle)
        for section, values in overrides.items():
            if section not in sections or not isinstance(values, dict):
                raise ValueError(f"Unknown or invalid configuration section [{section}].")
            unexpected = values.keys() - sections[section].keys()
            if unexpected:
                raise ValueError(f"Unknown settings in [{section}]: {', '.join(sorted(unexpected))}")
            sections[section].update(values)

    for section, schema in (("simulation", SimulationSettings), ("policy", PolicySettings),
                            ("self_play", SelfPlaySettings)):
        for field in fields(schema):
            value = sections[section][field.name]
            if field.type is int:
                valid = type(value) is int and value > 0
            else:
                valid = type(value) in (int, float) and math.isfinite(value) and value > 0
            if not valid:
                raise ValueError(f"[{section}].{field.name} must be a positive {field.type.__name__}.")

    ratios = sections["evaluation"]["pcpr_percent"]
    if not isinstance(ratios, list) or not ratios or any(type(p) is not int or not 0 <= p <= 100 for p in ratios):
        raise ValueError("[evaluation].pcpr_percent must list integer percentages from 0 to 100.")
    return ExperimentSettings(
        SimulationSettings(**sections["simulation"]),
        PolicySettings(**sections["policy"]),
        SelfPlaySettings(**sections["self_play"]),
        EvaluationSettings(tuple(ratios)),
    )
