"""Predict the four optima from the 74 descriptors (Fig. 3, Fig. S9).

ExtraTrees (300 trees, minimum leaf size 2, all features per split).

Expected: R2 random CV 0.89 / 0.65 / 0.62 / 0.23 and new lineage 0.67 / 0.55 / 0.60 / -0.15 for temperature / pH / salinity / pressure.

Run: python 01_predict_optima.py
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import RepeatedKFold

from common import N_JOBS, OUT, SEED, TARGETS, load, target_values

N_REPEATS = 20

def fit_predict(X, y, tr, te, seed):
    model = ExtraTreesRegressor(300, min_samples_leaf=2, max_features=1.0, random_state=seed, n_jobs=1)
    return te, model.fit(X[tr], y[tr]).predict(X[te])


df, features, _ = load()
X = df[features].to_numpy(float)
phylum = df["phylum"].to_numpy()
rows, predictions = [], pd.DataFrame({"genome_id": df["genome_id"]})
for tn, (name, column, log10) in enumerate(TARGETS, start=1):
    y = target_values(df, column, log10)
    # random cross-validation
    splits = list(RepeatedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=SEED).split(X))
    out = Parallel(n_jobs=N_JOBS)(delayed(fit_predict)(X, y, tr, te, SEED + 100_000 + tn * 10_000 + (i // 5) * 100 + i % 5)
                                  for i, (tr, te) in enumerate(splits))
    P = np.zeros((N_REPEATS, len(y)))
    for i, (te, pred) in enumerate(out):
        P[i // 5, te] = pred
    r2 = np.mean([r2_score(y, P[r]) for r in range(N_REPEATS)])
    mae = mean_absolute_error(y, P.mean(axis=0))
    # leave-one-phylum-out
    folds = [(np.where(phylum != p)[0], np.where(phylum == p)[0]) for p in sorted(set(phylum)) if (phylum != p).sum() > 5]
    pooled = np.zeros((3, len(y)))
    for k, seed in enumerate((0, 1, 2)):
        for te, pred in Parallel(n_jobs=N_JOBS)(delayed(fit_predict)(X, y, tr, te, seed + tn * 1000) for tr, te in folds):
            pooled[k, te] = pred
    r2_lineage = r2_score(y, pooled.mean(axis=0))
    rows.append({"target": name, "r2_random_cv": r2, "mae_random_cv": mae, "r2_new_lineage": r2_lineage})
    predictions[f"{name}_observed"] = y
    predictions[f"{name}_predicted_random_cv"] = P.mean(axis=0)
    predictions[f"{name}_predicted_new_lineage"] = pooled.mean(axis=0)
    print(f"{name:12s} R2 random CV {r2:.3f}   MAE {mae:.2f}   R2 new lineage {r2_lineage:.3f}", flush=True)
pd.DataFrame(rows).to_csv(OUT / "predict_optima_summary.csv", index=False)
predictions.to_csv(OUT / "predict_optima_predictions.csv", index=False)
