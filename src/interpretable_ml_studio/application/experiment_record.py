"""Data transfer object for persisted experiment runs."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ExperimentRecord:
    problem_id: str
    algorithm: str
    evaluation_type: str
    hyperparameters: dict[str, str]
    metrics: dict[str, float]
    feature_insights: list[tuple[str, float]] = field(default_factory=list)
    n_splits: int | None = None
    train_size: int | None = None
    test_size: int | None = None