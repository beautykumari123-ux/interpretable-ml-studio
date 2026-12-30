from __future__ import annotations

from pathlib import Path

import pytest

from interpretable_ml_studio.application import holdout_training
from interpretable_ml_studio.core.models.decision_tree import DecisionTreeClassifier
from interpretable_ml_studio.core.models.logistic_regression import LogisticRegression
from interpretable_ml_studio.infrastructure.repositories.experiment_repository import (
    InMemoryExperimentRepository,
)
from interpretable_ml_studio.interfaces import main as training_main
from tests.unit.support.attrition_frames import build_tiny_attrition_frame


class _FastLogisticRegression(LogisticRegression):
    def __init__(
        self,
        learning_rate: float = 0.1,
        max_iterations: int = 3_000,
        tolerance: float = 1e-6,
    ) -> None:
        super().__init__(
            learning_rate=learning_rate,
            max_iterations=min(max_iterations, 50),
            tolerance=tolerance,
        )


class _FastDecisionTreeClassifier(DecisionTreeClassifier):
    def __init__(
        self,
        max_depth: int = 5,
        min_samples_split: int = 10,
    ) -> None:
        super().__init__(max_depth=min(max_depth, 3), min_samples_split=2)


def test_run_trains_evaluates_and_writes_report(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    frame = build_tiny_attrition_frame(row_count=24)
    dataset_path = tmp_path / "data" / "raw" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
    dataset_path.parent.mkdir(parents=True)
    reports_dir = tmp_path / "reports"
    written_directories: list[Path] = []

    monkeypatch.setattr(
        training_main,
        "load_and_validate_employee_attrition_csv",
        lambda *_args, **_kwargs: frame,
    )
    repository = InMemoryExperimentRepository()
    monkeypatch.setattr(
        training_main,
        "create_experiment_repository",
        lambda: repository,
    )
    monkeypatch.setattr(training_main, "LogisticRegression", _FastLogisticRegression)
    monkeypatch.setattr(
        training_main, "DecisionTreeClassifier", _FastDecisionTreeClassifier
    )
    monkeypatch.setattr(holdout_training, "LogisticRegression", _FastLogisticRegression)
    monkeypatch.setattr(
        holdout_training, "DecisionTreeClassifier", _FastDecisionTreeClassifier
    )
    monkeypatch.setattr(training_main, "default_dataset_path", lambda: dataset_path)

    def fake_write_report(_report, output_directory: Path):
        output_directory.mkdir(parents=True, exist_ok=True)
        markdown_path = output_directory / "report.md"
        html_path = output_directory / "report.html"
        markdown_path.write_text("report", encoding="utf-8")
        html_path.write_text("<p>report</p>", encoding="utf-8")
        written_directories.append(output_directory)
        return markdown_path, html_path

    monkeypatch.setattr(training_main, "write_experiment_reports", fake_write_report)

    original_k_fold = training_main.k_fold_mean_metrics

    def faster_k_fold(frame, classifier_factory, **kwargs):
        return original_k_fold(
            frame,
            classifier_factory,
            n_splits=3,
            random_seed=kwargs.get("random_seed", 42),
        )

    monkeypatch.setattr(training_main, "k_fold_mean_metrics", faster_k_fold)

    training_main.run(dataset_path=dataset_path)

    output = capsys.readouterr().out
    assert "Logistic regression (test set):" in output
    assert "Decision tree (test set):" in output
    assert "MySQL: saved experiments with ids" in output
    assert len(repository.records) == 4
    assert written_directories == [reports_dir]
