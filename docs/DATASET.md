# IBM HR Employee Attrition dataset

- **File:** `data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv`
- **Source:** IBM HR Analytics Employee Attrition & Performance (Kaggle / course distribution)
- **Rows:** 1,470 (validated when loading via CLI with full dataset)
- **Target:** `Attrition` — `Yes` → 1, `No` → 0

## Selected features (18)

See `interpretable_ml_studio.problems.employee_attrition.constants.FEATURE_COLUMNS`.

Place the CSV in `data/raw/` before running:

```powershell
python -m interpretable_ml_studio
```

Do **not** commit the CSV into the repository. Keep it local (or redistribute only under the dataset license). If an older branch commit still contains the file blob, rewrite history with `git filter-repo` / BFG before merging to `main`, or confirm redistribution is allowed.

## Preprocessing (18 → model matrix)

`AttritionPreprocessor` z-scores 16 numeric features and drop-first one-hot encodes
`OverTime` and `BusinessTravel`, plus an explicit `__unknown__` bucket for levels
absent from the fit split. Non-finite numeric values are rejected.

The training CLI (`python -m interpretable_ml_studio`) fits the preprocessor on the
**train split only**, then evaluates holdout metrics on the held-out test rows and
runs stratified K-fold CV on the **training frame only**.
