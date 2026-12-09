"""Settings shared by all analyses. Changing anything here changes the reported results."""

SEED = 42

N_SPLITS = 10
N_REPEATS = 10

TARGET = "TYPE"
ID_COLUMN = "SUBJECT_ID"

# CA72-4: 68.8% missing. NEU: missing in 89 of 178 benign tumours but only 2 of 171
# cancers, so whether it was measured would act as a predictor of its own.
EXCLUDED_COLUMNS = ["CA72-4", "NEU"]

# Values outside these ranges are treated as missing. The 19 calcium values below
# 1.5 mmol/L (0.92-1.13) look like ionised rather than total calcium.
PLAUSIBLE_RANGES = {"Ca": (1.5, 3.5)}  # serum calcium, mmol/L

# Threshold for the threshold-dependent metrics in Table 2 (chosen post hoc; exploratory).
DECISION_THRESHOLD = 0.60

N_BOOTSTRAP = 2000

# Comparator settings (fixed; no hyperparameter search). Conservative values for a small
# dataset: shallow trees, shrinkage and subsampling limit overfitting.
RANDOM_FOREST = dict(n_estimators=50, max_depth=3)
XGBOOST = dict(n_estimators=25, max_depth=2, learning_rate=0.05,
               subsample=0.5, colsample_bytree=0.9)
DECISION_TREE = dict(max_depth=5)

# Sensitivity analysis (Supplementary Table S5): the same models at library defaults.
LIBRARY_DEFAULTS = {"RandomForest": {}, "XGBoost": {}, "CART": {}}
