"""SHAP for TabPFN-3 in the patients with both HE4 and CA125 measured.

In this dataset HE4 and CA125 are missing only in cancers, so a missing value can
itself carry signal. Refitting on the 324 complete cases and explaining it with the
same Kernel SHAP settings as Figure 3 shows how much of each marker's importance
comes from measured values.

Kernel SHAP on CPU takes a few minutes per patient, so every explained patient is
saved as soon as it is done. If the run stops, start it again with the same
arguments and it continues where it left off.

    python scripts/05_shap_complete_cases.py --model-path path/to/checkpoint.ckpt
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ovarian_tabpfn import models
from ovarian_tabpfn.config import SEED
from ovarian_tabpfn.data import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/Supplementary data 1.xlsx")
    parser.add_argument("--model-path")
    parser.add_argument("--background", type=int, default=50)
    parser.add_argument("--explain", type=int, default=100)
    parser.add_argument("--nsamples", type=int, default=200)
    parser.add_argument("--out", default="results/shap_complete_cases")
    args = parser.parse_args()

    import shap

    out = Path(args.out)
    per_patient = out / "per_patient"
    per_patient.mkdir(parents=True, exist_ok=True)

    X, y, _ = prepare(args.data)
    complete = X.HE4.notna() & X.CA125.notna()
    X, y = X[complete].reset_index(drop=True), y[complete].to_numpy()
    print(f"{len(X)} patients with HE4 and CA125 ({y.sum()} cancers)")

    # Keep the sampled patients on disk so that a resumed run explains the same ones.
    samples_file = out / "samples.npz"
    if samples_file.exists():
        saved = np.load(samples_file, allow_pickle=True)
        assert list(saved["features"]) == list(X.columns), "column order changed since the first run"
        background = pd.DataFrame(saved["background"], columns=X.columns)
        to_explain = pd.DataFrame(saved["data"], columns=X.columns)
    else:
        background = shap.sample(X, args.background, random_state=SEED)
        to_explain = shap.sample(X, args.explain, random_state=SEED).reset_index(drop=True)
        np.savez(samples_file, background=background.values, data=to_explain.values,
                 features=np.array(X.columns))

    model = models.tabpfn(args.model_path).fit(X, y)
    explainer = shap.KernelExplainer(
        lambda d: model.predict_proba(pd.DataFrame(d, columns=X.columns))[:, 1], background)

    start = time.time()
    for i in range(len(to_explain)):
        target = per_patient / f"patient_{i + 1:03d}.npy"
        if target.exists():
            continue
        np.random.seed(SEED + i)  # Kernel SHAP samples coalitions with numpy's global generator
        values = np.asarray(explainer.shap_values(to_explain.iloc[[i]], nsamples=args.nsamples, silent=True))
        np.save(target, values.reshape(-1))
        print(f"patient {i + 1}/{len(to_explain)} done ({(time.time() - start) / 60:.1f} min)", flush=True)

    values = np.vstack([np.load(per_patient / f"patient_{i + 1:03d}.npy") for i in range(len(to_explain))])
    np.savez(out / "shap_values.npz", values=values, data=to_explain.values, features=np.array(X.columns))

    importance = pd.Series(np.abs(values).mean(axis=0), index=X.columns).sort_values(ascending=False)
    importance.rename("mean_abs_shap").to_csv(out / "shap_importance.csv", index_label="feature")
    json.dump({"patients": len(X), "explained": len(to_explain), "background": len(background),
               "nsamples": args.nsamples, "checkpoint": Path(args.model_path).name if args.model_path else "default"},
              open(out / "settings.json", "w"), indent=1)
    print("\nTop 10 features:\n" + importance.head(10).round(4).to_string())


if __name__ == "__main__":
    main()
