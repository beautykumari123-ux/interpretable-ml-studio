from pathlib import Path

from interpretable_ml_studio.application.experiment_report import build_experiment_report
from interpretable_ml_studio.infrastructure.report_writers.experiment_report_writer import (
    write_experiment_reports,
)


def test_write_experiment_reports_creates_markdown_and_html(tmp_path: Path) -> None:
    report = build_experiment_report(
        dataset_path="data/raw/sample.csv",
        dataset_rows=100,
        attrition_yes_count=20,
        attrition_no_count=80,
        train_rows=80,
        test_rows=20,
        feature_count=21,
        fold_count=5,
        logistic_holdout_metrics={
            "accuracy": 0.86,
            "precision": 0.75,
            "recall": 0.39,
            "f1": 0.51,
        },
        tree_holdout_metrics={
            "accuracy": 0.80,
            "precision": 0.41,
            "recall": 0.20,
            "f1": 0.27,
        },
        logistic_cv_metrics={"accuracy": 0.87, "precision": 0.69, "recall": 0.33, "f1": 0.45},
        tree_cv_metrics={"accuracy": 0.83, "precision": 0.47, "recall": 0.25, "f1": 0.33},
        logistic_feature_insights=[("OverTime_No", 1.2)],
        tree_feature_insights=[("JobLevel", 0.15)],
        mysql_experiment_ids=[1, 2, 3, 4],
    )
    markdown_path, html_path = write_experiment_reports(report, tmp_path)
    markdown_text = markdown_path.read_text(encoding="utf-8")
    html_text = html_path.read_text(encoding="utf-8")

    assert markdown_path.exists() and html_path.exists()
    assert (tmp_path / "latest_report.md").exists()
    assert (tmp_path / "latest_report.html").exists()
    assert "Logistic Regression" in markdown_text
    assert "MySQL experiment ids" in markdown_text
    assert "<table>" in html_text
    assert "report-header" in html_text
    assert "stat-card" in html_text
    assert "bar-fill" in html_text
    assert "Model comparison" in html_text