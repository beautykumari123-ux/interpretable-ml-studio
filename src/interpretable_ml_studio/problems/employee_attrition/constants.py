"""Dataset contract for the IBM HR attrition use case."""

DATASET_FILENAME = "WA_Fn-UseC_-HR-Employee-Attrition.csv"

TARGET_COLUMN = "Attrition"

ATTRITION_YES = "Yes"
ATTRITION_NO = "No"

EXPECTED_ROW_COUNT = 1470

FEATURE_COLUMNS: tuple[str, ...] = (
    # Compensation
    "MonthlyIncome",
    "PercentSalaryHike",
    "StockOptionLevel",
    # Workload
    "OverTime",
    "WorkLifeBalance",
    "BusinessTravel",
    # Career development
    "YearsSinceLastPromotion",
    "YearsInCurrentRole",
    "TrainingTimesLastYear",
    "JobLevel",
    # Job satisfaction
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "JobInvolvement",
    "RelationshipSatisfaction",
    # Employee experience
    "YearsAtCompany",
    "TotalWorkingYears",
    "YearsWithCurrManager",
    # Workplace
    "DistanceFromHome",
)

REQUIRED_COLUMNS: tuple[str, ...] = FEATURE_COLUMNS + (TARGET_COLUMN,)