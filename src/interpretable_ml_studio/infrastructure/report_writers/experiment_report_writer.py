"""Write experiment reports as Markdown and HTML."""

from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path

from interpretable_ml_studio.application.experiment_report import (
    ExperimentReportData,
    ModelEvaluationSection,
)

METRIC_ORDER = ("accuracy", "precision", "recall", "f1")


def write_experiment_reports(
    report: ExperimentReportData,
    output_directory: Path,
) -> tuple[Path, Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    markdown_path = output_directory / f"attrition_experiment_report_{stamp}.md"
    html_path = output_directory / f"attrition_experiment_report_{stamp}.html"

    markdown_path.write_text(_render_markdown(report), encoding="utf-8")
    html_path.write_text(_render_html(report), encoding="utf-8")

    latest_markdown = output_directory / "latest_report.md"
    latest_html = output_directory / "latest_report.html"
    latest_markdown.write_text(markdown_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_html.write_text(html_path.read_text(encoding="utf-8"), encoding="utf-8")

    return markdown_path, html_path


def _render_markdown(report: ExperimentReportData) -> str:
    lines = [
        "# Employee Attrition Experiment Report",
        "",
        f"- **Generated:** {report.generated_at_utc}",
        f"- **Dataset:** `{report.dataset_path}`",
        f"- **Rows:** {report.dataset_rows}",
        f"- **Attrition (Yes / No):** {report.attrition_yes_count} / "
        f"{report.attrition_no_count}",
        f"- **Train / test rows:** {report.train_rows} / {report.test_rows}",
        f"- **Feature matrix width:** {report.feature_count}",
        f"- **Cross-validation folds:** {report.fold_count}",
        "",
    ]
    if report.mysql_experiment_ids:
        ids = ", ".join(str(value) for value in report.mysql_experiment_ids)
        lines.extend([f"- **MySQL experiment ids:** {ids}", ""])

    for model in report.models:
        lines.extend(_markdown_model_section(model, report.fold_count))
    return "\n".join(lines) + "\n"


def _markdown_model_section(
    model: ModelEvaluationSection,
    fold_count: int,
) -> list[str]:
    lines = [
        f"## {model.algorithm}",
        "",
        "### Hyperparameters",
        "",
    ]
    for name, value in model.hyperparameters.items():
        lines.append(f"- `{name}`: {value}")
    lines.extend(["", "### Holdout test metrics", "", _markdown_metrics_table(model.holdout_metrics)])
    lines.extend(
        [
            "",
            f"### {fold_count}-fold CV mean metrics",
            "",
            _markdown_metrics_table(model.cv_mean_metrics),
            "",
            "### Top feature insights",
            "",
        ]
    )
    for feature_name, score in model.top_feature_insights:
        lines.append(f"- `{feature_name}`: {score:.4f}")
    lines.append("")
    return lines


def _markdown_metrics_table(metrics: dict[str, float]) -> str:
    header = "| metric | value |"
    separator = "| --- | ---: |"
    rows = [header, separator]
    for name in METRIC_ORDER:
        if name in metrics:
            rows.append(f"| {name} | {metrics[name]:.4f} |")
    return "\n".join(rows)


_HTML_STYLES = """
    :root {
      --bg: #f1f5f9;
      --card: #ffffff;
      --text: #0f172a;
      --muted: #64748b;
      --primary: #1e40af;
      --primary-light: #dbeafe;
      --accent: #0ea5e9;
      --border: #e2e8f0;
      --best: #ecfdf5;
      --best-text: #047857;
    }
    * { box-sizing: border-box; }
    body {
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      margin: 0;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
    }
    .page {
      max-width: 1080px;
      margin: 0 auto;
      padding: 1.5rem 1.25rem 3rem;
    }
    .report-header {
      background: linear-gradient(135deg, #1e3a8a 0%, #1e40af 45%, #0369a1 100%);
      color: #fff;
      border-radius: 16px;
      padding: 2rem 2rem 1.5rem;
      margin-bottom: 1.5rem;
      box-shadow: 0 10px 25px rgba(30, 64, 175, 0.25);
    }
    .report-header h1 {
      margin: 0 0 0.35rem;
      font-size: 1.85rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .report-header .subtitle {
      margin: 0;
      opacity: 0.92;
      font-size: 1rem;
    }
    .report-header .timestamp {
      margin-top: 1rem;
      font-size: 0.875rem;
      opacity: 0.85;
    }
    .stat-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 1rem;
      margin-bottom: 1.5rem;
    }
    .stat-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem 1.1rem;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }
    .stat-card .label {
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin-bottom: 0.35rem;
    }
    .stat-card .value {
      font-size: 1.35rem;
      font-weight: 700;
      color: var(--primary);
    }
    .stat-card .hint {
      font-size: 0.8rem;
      color: var(--muted);
      margin-top: 0.25rem;
    }
    .panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.35rem 1.5rem;
      margin-bottom: 1.25rem;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .panel h2 {
      margin: 0 0 1rem;
      font-size: 1.25rem;
      color: var(--text);
      border-bottom: 2px solid var(--primary-light);
      padding-bottom: 0.5rem;
    }
    .panel h3 {
      margin: 1.25rem 0 0.65rem;
      font-size: 0.95rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .badge-row { margin: 0.75rem 0 0; }
    .badge {
      display: inline-block;
      background: var(--primary-light);
      color: var(--primary);
      font-size: 0.8rem;
      font-weight: 600;
      padding: 0.25rem 0.65rem;
      border-radius: 999px;
      margin-right: 0.35rem;
    }
  .badge.mysql { background: #fef3c7; color: #b45309; }
    .meta-line {
      font-size: 0.9rem;
      color: var(--muted);
      margin: 0 0 0.5rem;
      word-break: break-all;
    }
    table {
      border-collapse: collapse;
      width: 100%;
      margin: 0.5rem 0;
      font-size: 0.92rem;
    }
    th, td {
      border: 1px solid var(--border);
      padding: 0.55rem 0.75rem;
    }
    th {
      background: #f8fafc;
      font-weight: 600;
      text-align: left;
    }
    td.num { text-align: right; font-variant-numeric: tabular-nums; }
    tr:nth-child(even) td { background: #fafbfc; }
    td.best {
      background: var(--best);
      color: var(--best-text);
      font-weight: 700;
    }
    .model-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 1.25rem;
    }
    .model-card {
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.15rem 1.25rem;
      background: #fafbfc;
    }
    .model-card h3 {
      margin: 0 0 0.75rem;
      font-size: 1.1rem;
      color: var(--primary);
      text-transform: none;
      letter-spacing: 0;
    }
    .param-list {
      list-style: none;
      padding: 0;
      margin: 0 0 1rem;
    }
    .param-list li {
      font-size: 0.88rem;
      padding: 0.35rem 0;
      border-bottom: 1px dashed var(--border);
    }
    .param-list code {
      background: #e2e8f0;
      padding: 0.1rem 0.35rem;
      border-radius: 4px;
      font-size: 0.82rem;
    }
    .bar-row {
      margin-bottom: 0.65rem;
    }
    .bar-label {
      display: flex;
      justify-content: space-between;
      font-size: 0.8rem;
      margin-bottom: 0.2rem;
    }
    .bar-label code { font-size: 0.78rem; }
    .bar-track {
      height: 8px;
      background: #e2e8f0;
      border-radius: 4px;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      background: linear-gradient(90deg, var(--primary), var(--accent));
      border-radius: 4px;
    }
    .report-footer {
      text-align: center;
      font-size: 0.8rem;
      color: var(--muted);
      margin-top: 2rem;
      padding-top: 1rem;
      border-top: 1px solid var(--border);
    }
    @media print {
      body { background: #fff; }
      .page { padding: 0; max-width: none; }
      .report-header { box-shadow: none; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
      .panel, .stat-card, .model-card { break-inside: avoid; box-shadow: none; }
    }
"""


def _render_html(report: ExperimentReportData) -> str:
    model_cards = "\n".join(
        _html_model_card(model, report.fold_count) for model in report.models
    )
    mysql_badges = ""
    if report.mysql_experiment_ids:
        id_badges = "".join(
            f'<span class="badge mysql">#{value}</span>'
            for value in report.mysql_experiment_ids
        )
        mysql_badges = f'<div class="badge-row">{id_badges}</div>'

    attrition_rate = (
        100.0 * report.attrition_yes_count / report.dataset_rows
        if report.dataset_rows
        else 0.0
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Employee Attrition Experiment Report</title>
  <style>{_HTML_STYLES}</style>
</head>
<body>
  <div class="page">
    <header class="report-header">
      <h1>Employee Attrition Experiment Report</h1>
      <p class="subtitle">Interpretable ML Studio · classical models from scratch</p>
      <p class="timestamp">Generated {report.generated_at_utc}</p>
    </header>

    <div class="stat-grid">
      {_html_stat_card("Dataset rows", str(report.dataset_rows), "IBM HR sample")}
      {_html_stat_card("Attrition Yes", str(report.attrition_yes_count), f"{attrition_rate:.1f}% of workforce")}
      {_html_stat_card("Train / test", f"{report.train_rows} / {report.test_rows}", "80/20 holdout")}
      {_html_stat_card("Features (X)", str(report.feature_count), f"{report.fold_count}-fold CV")}
    </div>

    <section class="panel">
      <h2>Run metadata</h2>
      <p class="meta-line"><strong>Dataset path:</strong> {html.escape(report.dataset_path)}</p>
      <p class="meta-line"><strong>Stored in MySQL:</strong> {"Yes" if report.mysql_experiment_ids else "No (.env not configured or save failed)"}</p>
      {mysql_badges}
    </section>

    <section class="panel">
      <h2>Model comparison</h2>
      <h3>Holdout test set</h3>
      {_html_comparison_table(report.models, metric_source="holdout")}
      <h3>{report.fold_count}-fold cross-validation (mean)</h3>
      {_html_comparison_table(report.models, metric_source="cv")}
    </section>

    <section class="panel">
      <h2>Per-model details</h2>
      <div class="model-grid">
        {model_cards}
      </div>
    </section>

    <footer class="report-footer">
      Logistic regression &amp; decision tree implemented in NumPy · metrics &amp; splits manual · experiment history in MySQL
    </footer>
  </div>
</body>
</html>
"""


def _html_stat_card(label: str, value: str, hint: str) -> str:
    return f"""
    <div class="stat-card">
      <div class="label">{label}</div>
      <div class="value">{value}</div>
      <div class="hint">{hint}</div>
    </div>"""


def _html_comparison_table(
    models: tuple[ModelEvaluationSection, ...],
    metric_source: str,
) -> str:
    if len(models) < 2:
        return ""
    headers = "".join(f"<th>{model.algorithm}</th>" for model in models)
    body_rows: list[str] = []
    for metric_name in METRIC_ORDER:
        values = [
            (
                model.holdout_metrics.get(metric_name, 0.0)
                if metric_source == "holdout"
                else model.cv_mean_metrics.get(metric_name, 0.0)
            )
            for model in models
        ]
        best_value = max(values)
        cells = []
        for value in values:
            css_class = "num best" if value == best_value else "num"
            cells.append(f'<td class="{css_class}">{value:.4f}</td>')
        body_rows.append(
            f"<tr><td><strong>{metric_name}</strong></td>{''.join(cells)}</tr>"
        )
    return f"""
    <table>
      <thead><tr><th>Metric</th>{headers}</tr></thead>
      <tbody>{"".join(body_rows)}</tbody>
    </table>
    """


def _html_model_card(model: ModelEvaluationSection, fold_count: int) -> str:
    hyperparameter_items = "".join(
        f"<li><code>{html.escape(name)}</code> &nbsp;{html.escape(value)}</li>"
        for name, value in model.hyperparameters.items()
    )
    return f"""
      <article class="model-card">
        <h3>{html.escape(model.algorithm)}</h3>
        <ul class="param-list">{hyperparameter_items}</ul>
        <h3>Top feature insights</h3>
        {_html_feature_bars(model.top_feature_insights)}
      </article>
    """


def _html_feature_bars(insights: list[tuple[str, float]]) -> str:
    if not insights:
        return "<p class='meta-line'>No insights recorded.</p>"
    max_score = max(score for _, score in insights) or 1.0
    rows = []
    for feature_name, score in insights:
        width = max(4.0, 100.0 * score / max_score)
        rows.append(
            f"""
        <div class="bar-row">
          <div class="bar-label">
            <code>{html.escape(feature_name)}</code>
            <span>{score:.4f}</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width: {width:.1f}%"></div>
          </div>
        </div>
        """
        )
    return "".join(rows)