"""Analyses added in the second revision (Supplementary Tables S1 and S3-S6).

S1  missing values by outcome class for every variable
S3  all models refitted in the 324 patients with both HE4 and CA125 measured, plus ROMA
S4  spread of AUC and Brier score across the ten repeats; calcium kept as recorded
S5  random forest, XGBoost and decision tree at library default settings
S6  all models tuned by nested cross-validation (inner 5-fold grid search)

TabPFN-3 is run only when --model-path (or TABPFN_MODEL_PATH) is given; otherwise
its per-repeat predictions are read from --tabpfn-dir:
    tabpfn_main_per_repeat.npy, tabpfn_cc324_per_repeat.npy, tabpfn_rawCa_per_repeat.npy
(arrays of shape 10 x n, one row per repeat) and nested_tabpfn_predictions.csv.

    python scripts/06_second_revision.py --data "data/Supplementary data 1.xlsx" --tabpfn-dir results/tabpfn
"""

import argparse
import os
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from ovarian_tabpfn import models, stats
from ovarian_tabpfn.config import LIBRARY_DEFAULTS, N_SPLITS, SEED
from ovarian_tabpfn.cv import splits
from ovarian_tabpfn.data import load_dataset, prepare

COMPARATORS = ["RandomForest", "XGBoost", "LogReg", "CART"]

# Small grids fixed in advance; each contains the library default.
GRIDS = {
    "LogReg": {"logisticregression__C": [1, 0.01, 0.1, 10]},
    "CART": {"decisiontreeclassifier__max_depth": [None, 3, 5, 7],
             "decisiontreeclassifier__min_samples_leaf": [1, 5, 10]},
    "XGBoost": {"xgbclassifier__n_estimators": [100, 300], "xgbclassifier__max_depth": [6, 2, 4],
                "xgbclassifier__learning_rate": [0.3, 0.03, 0.1]},
    "RandomForest": {"randomforestclassifier__max_depth": [None, 3, 6],
                     "randomforestclassifier__min_samples_leaf": [1, 5],
                     "randomforestclassifier__max_features": ["sqrt", 0.33]},
}
TABPFN_GRID = {"n_estimators": [8, 16, 32], "softmax_temperature": [0.75, 0.9, 1.0]}
# Starting point for the grid search: library defaults, with 300 trees for the random forest.
NESTED_BASE = {"LogReg": None, "CART": {}, "XGBoost": {}, "RandomForest": {"n_estimators": 300}}


def per_repeat(make_model, X, y, folds):
    """Out-of-fold probabilities, one row per repeat (folds come in blocks of N_SPLITS)."""
    y = np.asarray(y)
    p = np.full((len(folds) // N_SPLITS, len(y)), np.nan)
    for i, (train, test) in enumerate(folds):
        model = make_model().fit(X.iloc[train], y[train])
        p[i // N_SPLITS, test] = model.predict_proba(X.iloc[test])[:, 1]
    return p


def summary(y, p, reference=None):
    low, high = stats.bootstrap_ci(y, p)
    intercept, slope = stats.calibration_intercept_slope(y, p)
    row = {"auc": roc_auc_score(y, p), "auc_lo": low, "auc_hi": high, "brier": brier_score_loss(y, p),
           "intercept": intercept, "slope": slope}
    if reference is not None:
        row["delong_p"] = stats.delong(y, reference, p)
    return row


def compare(y, preds):
    """Table with DeLong tests against TabPFN-3 and Holm adjustment over the comparators."""
    ref = preds["TabPFN3"]
    table = pd.DataFrame({name: summary(y, p, None if name == "TabPFN3" else ref)
                          for name, p in preds.items()}).T
    others = [m for m in table.index if m != "TabPFN3"]
    table.loc[others, "holm_p"] = stats.holm(table.loc[others, "delong_p"].to_numpy())
    return table


def missingness(raw, clean, y):
    rows = []
    for col in raw.columns.drop(["SUBJECT_ID", "TYPE"], errors="ignore"):
        miss = raw[col].isna()
        rows.append({"variable": col, "missing_total": int(miss.sum()),
                     "missing_cancer": int(miss[y == 1].sum()), "missing_benign": int(miss[y == 0].sum())})
    extra = clean["Ca"].isna() & raw["Ca"].notna()
    rows.append({"variable": "Ca, values < 1.5 mmol/L set to missing", "missing_total": int(extra.sum()),
                 "missing_cancer": int(extra[y == 1].sum()), "missing_benign": int(extra[y == 0].sum())})
    return pd.DataFrame(rows)


def nested(name, X, y, folds, model_path=None):
    """Hyperparameters chosen in each outer training fold by an inner stratified 5-fold grid search."""
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    y = np.asarray(y)
    total, count, chosen = np.zeros(len(y)), np.zeros(len(y)), []
    for train, test in folds:
        if name == "TabPFN3":
            search = GridSearchCV(models.tabpfn(model_path), TABPFN_GRID, scoring="roc_auc", cv=inner)
        else:
            search = GridSearchCV(models.build(name, None, NESTED_BASE[name]), GRIDS[name],
                                  scoring="roc_auc", cv=inner, n_jobs=2)
        search.fit(X.iloc[train], y[train])
        total[test] += search.predict_proba(X.iloc[test])[:, 1]
        count[test] += 1
        chosen.append(search.best_params_)
    return total / count, chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/Supplementary data 1.xlsx")
    parser.add_argument("--model-path", default=os.environ.get("TABPFN_MODEL_PATH"))
    parser.add_argument("--tabpfn-dir", default="results/tabpfn")
    parser.add_argument("--out", default="results/second_revision")
    parser.add_argument("--skip-nested", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tdir = Path(args.tabpfn_dir)

    X, y, df = prepare(args.data)
    raw = load_dataset(args.data)
    yv = y.to_numpy()
    folds = splits(X, y)

    def tabpfn_repeats(tag, data, target, fold_list):
        if args.model_path:
            p = per_repeat(partial(models.tabpfn, args.model_path), data, target, fold_list)
            tdir.mkdir(parents=True, exist_ok=True)
            np.save(tdir / f"tabpfn_{tag}_per_repeat.npy", p)
            return p
        return np.load(tdir / f"tabpfn_{tag}_per_repeat.npy")

    # S1
    missingness(raw, df, yv).to_csv(out / "S1_missingness_by_class.csv", index=False)

    # main analysis (fixed settings), per repeat
    rep = {"TabPFN3": tabpfn_repeats("main", X, y, folds)}
    for name in COMPARATORS:
        print(name)
        rep[name] = per_repeat(partial(models.build, name), X, y, folds)
    main_preds = {k: v.mean(axis=0) for k, v in rep.items()}
    compare(yv, main_preds).to_csv(out / "main_fixed_settings.csv")

    # S4: spread across repeats and calcium as recorded
    spread = pd.DataFrame({k: {"auc_averaged": roc_auc_score(yv, v.mean(0)),
                               "auc_repeat_mean": np.mean([roc_auc_score(yv, r) for r in v]),
                               "auc_repeat_sd": np.std([roc_auc_score(yv, r) for r in v], ddof=1),
                               "auc_repeat_min": min(roc_auc_score(yv, r) for r in v),
                               "auc_repeat_max": max(roc_auc_score(yv, r) for r in v),
                               "brier_repeat_mean": np.mean([brier_score_loss(yv, r) for r in v]),
                               "brier_repeat_sd": np.std([brier_score_loss(yv, r) for r in v], ddof=1)}
                           for k, v in rep.items()}).T
    X_raw_ca = raw[X.columns]
    ca = {"TabPFN3": tabpfn_repeats("rawCa", X_raw_ca, y, folds).mean(0)}
    for name in COMPARATORS:
        ca[name] = per_repeat(partial(models.build, name), X_raw_ca, y, folds).mean(0)
    spread["auc_raw_calcium"] = [roc_auc_score(yv, ca[k]) for k in spread.index]
    spread["delong_p_vs_main"] = [stats.delong(yv, main_preds[k], ca[k]) for k in spread.index]
    spread.to_csv(out / "S4_repeats_and_calcium.csv")

    # S5: library defaults
    rows = []
    for name, params in LIBRARY_DEFAULTS.items():
        p = per_repeat(partial(models.build, name, None, params), X, y, folds).mean(0)
        rows.append({"model": name, **summary(yv, p, main_preds["TabPFN3"])})
    rows.append({"model": "LogReg", **summary(yv, main_preds["LogReg"], main_preds["TabPFN3"])})
    table = pd.DataFrame(rows).set_index("model")
    table["holm_p"] = stats.holm(table["delong_p"].to_numpy())
    table.to_csv(out / "S5_library_defaults.csv")

    # S3: complete cases (HE4 and CA125 measured), every model refitted within the subset
    keep = (df["HE4"].notna() & df["CA125"].notna()).to_numpy()
    Xc, yc = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    folds_c = splits(Xc, yc)
    cc = {"TabPFN3": tabpfn_repeats("cc324", Xc, yc, folds_c).mean(0)}
    for name in COMPARATORS:
        cc[name] = per_repeat(partial(models.build, name), Xc, yc, folds_c).mean(0)
    table = compare(yc.to_numpy(), cc)
    post = (df["Menopause"] == df.groupby("Menopause")["Age"].median().idxmax()).to_numpy()[keep]
    roma = stats.roma(df["HE4"][keep], df["CA125"][keep], post)
    table.loc["ROMA", ["auc", "delong_p"]] = [roc_auc_score(yc, roma), stats.delong(yc.to_numpy(), cc["TabPFN3"], roma)]
    table.to_csv(out / "S3_complete_cases.csv")

    # S6: nested cross-validation
    if not args.skip_nested:
        preds, chosen = {}, []
        if args.model_path:
            preds["TabPFN3"], picks = nested("TabPFN3", X, y, folds, args.model_path)
            chosen += [{"model": "TabPFN3", "fold": i + 1, **c} for i, c in enumerate(picks)]
        else:
            preds["TabPFN3"] = pd.read_csv(tdir / "nested_tabpfn_predictions.csv")["TabPFN3_prob"].to_numpy()
        for name in COMPARATORS:
            print(f"nested {name}")
            preds[name], picks = nested(name, X, y, folds)
            chosen += [{"model": name, "fold": i + 1, **{k.split("__")[1]: v for k, v in c.items()}}
                       for i, c in enumerate(picks)]
        compare(yv, preds).to_csv(out / "S6_nested.csv")
        pd.DataFrame(chosen).to_csv(out / "S6_selected_configurations.csv", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
