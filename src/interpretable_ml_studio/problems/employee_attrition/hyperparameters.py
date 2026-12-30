"""Single source of truth for attrition experiment hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LogisticHyperparameters:
    learning_rate: float = 0.1
    max_iterations: int = 3_000

    def as_report_dict(self) -> dict[str, str]:
        return {
            "learning_rate": str(self.learning_rate),
            "max_iterations": str(self.max_iterations),
        }


@dataclass(frozen=True)
class DecisionTreeHyperparameters:
    max_depth: int = 5
    min_samples_split: int = 10

    def as_report_dict(self) -> dict[str, str]:
        return {
            "max_depth": str(self.max_depth),
            "min_samples_split": str(self.min_samples_split),
        }


@dataclass(frozen=True)
class EvaluationHyperparameters:
    test_ratio: float = 0.2
    random_seed: int = 42
    fold_count: int = 5


LOGISTIC_HYPERPARAMETERS = LogisticHyperparameters()
DECISION_TREE_HYPERPARAMETERS = DecisionTreeHyperparameters()
EVALUATION_HYPERPARAMETERS = EvaluationHyperparameters()
