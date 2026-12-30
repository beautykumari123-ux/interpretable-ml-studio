from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from interpretable_ml_studio.application.attrition_prediction import AttritionPrediction
from interpretable_ml_studio.interfaces import predict_cli
from interpretable_ml_studio.problems.employee_attrition.constants import FEATURE_COLUMNS
from tests.unit.support.attrition_frames import build_tiny_attrition_frame


def _patch_predict_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    frame,
    *,
    allowed_indices: np.ndarray | None = None,
) -> None:
    monkeypatch.setattr(
        predict_cli,
        "load_and_validate_employee_attrition_csv",
        lambda *_args, **_kwargs: frame,
    )
    monkeypatch.setattr(
        predict_cli,
        "holdout_test_row_indices",
        lambda _frame: (
            np.asarray(allowed_indices)
            if allowed_indices is not None
            else np.array([0])
        ),
    )
    monkeypatch.setattr(
        predict_cli,
        "predict_attrition_holdout",
        lambda _frame, _rows, _algorithm: [
            AttritionPrediction(label="No", probability_yes=0.25)
        ],
    )


def test_predict_cli_row_index_prints_prediction(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = build_tiny_attrition_frame(row_count=20)
    _patch_predict_dependencies(monkeypatch, frame)

    predict_cli.main(["--row-index", "0"])

    output = capsys.readouterr().out
    assert "Prediction: No" in output
    assert "P(Yes): 0.2500" in output


def test_predict_cli_show_actual_prints_label(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = build_tiny_attrition_frame(row_count=20)
    _patch_predict_dependencies(monkeypatch, frame)
    monkeypatch.setattr(
        predict_cli,
        "predict_attrition_holdout",
        lambda _frame, _rows, _algorithm: [
            AttritionPrediction(label="Yes", probability_yes=0.9)
        ],
    )

    predict_cli.main(["--row-index", "0", "--show-actual"])

    output = capsys.readouterr().out
    assert "Actual:" in output


def test_predict_cli_rejects_training_row_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = build_tiny_attrition_frame(row_count=20)
    _patch_predict_dependencies(monkeypatch, frame, allowed_indices=np.array([5, 7]))

    with pytest.raises(ValueError, match="holdout test split"):
        predict_cli.main(["--row-index", "0"])


def test_predict_cli_requires_one_input_mode() -> None:
    with pytest.raises(SystemExit):
        predict_cli.main([])


def test_predict_cli_features_json_integration(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    frame = build_tiny_attrition_frame(row_count=20)
    payload = frame.iloc[0][list(FEATURE_COLUMNS)].to_dict()
    json_path = tmp_path / "employee.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        predict_cli,
        "load_and_validate_employee_attrition_csv",
        lambda *_args, **_kwargs: frame,
    )
    monkeypatch.setattr(
        predict_cli,
        "predict_attrition_holdout",
        lambda _frame, feature_rows, _algorithm: [
            AttritionPrediction(label="No", probability_yes=0.1)
        ],
    )

    predict_cli.main(["--features-json", str(json_path)])

    assert "Prediction:" in capsys.readouterr().out
