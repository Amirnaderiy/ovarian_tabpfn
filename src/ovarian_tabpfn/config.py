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

# Comparators run at library defaults (no hyperparameter search):
# random forest 100 fully grown trees; XGBoost 100 rounds, depth 6, learning rate 0.3;
# logistic regression L2 with C = 1; decision tree without depth limit.
RANDOM_FOREST = {}
XGBOOST = {}
DECISION_TREE = {}

# Settings used in the first version of the paper and in an earlier development
# script, kept for Supplementary Table S5.
EARLIER_SETTINGS = {
    "first_version": {
        "RandomForest": dict(n_estimators=50, max_depth=3),
        "XGBoost": dict(n_estimators=25, max_depth=2, learning_rate=0.05, subsample=0.5, colsample_bytree=0.9),
        "CART": dict(max_depth=5),
    },
    "development_script": {
        "RandomForest": dict(n_estimators=500),
        "XGBoost": dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9),
    },
}
