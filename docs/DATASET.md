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

## Preprocessing (18 → model matrix)

`AttritionPreprocessor` z-scores 16 numeric features and one-hot encodes `OverTime` and
`BusinessTravel`. The smoke CLI fits on the full dataset for convenience; training code must
`fit` on the train split only to avoid leakage.