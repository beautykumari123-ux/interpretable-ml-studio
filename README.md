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

Optional: copy `.env` from `docs/MYSQL_SETUP.md` to persist experiment runs in MySQL.
