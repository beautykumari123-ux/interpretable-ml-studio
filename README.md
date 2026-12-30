# interpretable-ml-studio

Clean Code classical ML system in Python: Logistic Regression and Decision Tree from scratch.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

Download `WA_Fn-UseC_-HR-Employee-Attrition.csv` into `data/raw/` (see [docs/DATASET.md](docs/DATASET.md)). Do not commit the CSV into git.

## Run training + evaluation

```powershell
python -m interpretable_ml_studio
pytest tests/unit -v
```

## Predict Yes/No for one employee

Uses the same stratified holdout training split, then predicts from features only (no label required). Pick **one** input mode:

```powershell
# Holdout-test row from the CSV (original zero-based index; training rows are rejected)
python -m interpretable_ml_studio.predict --row-index 0 --show-actual

# Decision tree on another holdout-test row
python -m interpretable_ml_studio.predict --algorithm decision_tree --row-index 10

# JSON file with the 18 feature fields (see docs/examples/sample_employee.json)
python -m interpretable_ml_studio.predict --features-json docs/examples/sample_employee.json

# Interactive prompts (categories validated against the CSV)
python -m interpretable_ml_studio.predict --interactive
```

`--row-index` must be a row from the stratified 20% holdout test set so `--show-actual` compares against data the model did not train on.

Optional: copy `.env` from `docs/MYSQL_SETUP.md` to persist experiment runs in MySQL.

After each training run, open `reports/latest_report.html` (or the timestamped `.md` / `.html` files in `reports/`). Use the browser Print dialog to save a PDF if needed.
