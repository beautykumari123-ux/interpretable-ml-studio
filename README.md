# interpretable-ml-studio

Clean Code classical ML system in Python: Logistic Regression and Decision Tree from scratch.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

Download `WA_Fn-UseC_-HR-Employee-Attrition.csv` into `data/raw/` (see [docs/DATASET.md](docs/DATASET.md)).

## Run training + evaluation

```powershell
python -m interpretable_ml_studio
pytest tests/unit -v
```

## Predict Yes/No for one employee

Uses the same holdout training split, then predicts from features only (no label required):

```powershell
python -m interpretable_ml_studio.predict --row-index 0 --show-actual
python -m interpretable_ml_studio.predict --algorithm decision_tree --row-index 10
```

Or pass a JSON file with the 18 feature fields (`--features-json path\to\employee.json`).

Optional: copy `.env` from `docs/MYSQL_SETUP.md` to persist experiment runs in MySQL.
