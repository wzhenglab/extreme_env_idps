"""Which protein group carries the signal? (Fig. 4A)

Run: python 02_descriptor_groups.py
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold

from common import N_JOBS, OUT, SEED, TARGETS, group_features, load, target_values

N_REPEATS = 20

def fit_predict(X, y, tr, te, seed):
    model = ExtraTreesRegressor(300, min_samples_leaf=2, max_features=1.0, random_state=seed, n_jobs=1)
    return te, model.fit(X[tr], y[tr]).predict(X[te])


df, features, _ = load()
G = {g: group_features(features, g) for g in ("protein", "idr", "membrane", "sp_nonmem", "other_nonmem")}
SETS = {"whole protein": G["protein"],
        "+ IDR": G["protein"] + G["idr"],
        "+ membrane": G["protein"] + G["membrane"],
        "+ signal-peptide non-membrane": G["protein"] + G["sp_nonmem"],
        "+ other non-membrane": G["protein"] + G["other_nonmem"],
        "+ IDR and all location groups": sum(G.values(), [])}
rows = []
for tn, (name, column, log10) in enumerate(TARGETS, start=1):
    y = target_values(df, column, log10)
    splits = list(RepeatedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=SEED).split(y))
    scores = {}
    for label, cols in SETS.items():
        X = df[cols].to_numpy(float)
        out = Parallel(n_jobs=N_JOBS)(delayed(fit_predict)(X, y, tr, te, SEED + tn * 10_000 + i) for i, (tr, te) in enumerate(splits))
        P = np.zeros((N_REPEATS, len(y)))
        for i, (te, pred) in enumerate(out):
            P[i // 5, te] = pred
        scores[label] = np.mean([r2_score(y, P[r]) for r in range(N_REPEATS)])
    for label, r2 in scores.items():
        rows.append({"target": name, "predictors": label, "r2": r2, "gain_over_whole_protein": r2 - scores["whole protein"]})
    print(name, {k: round(v, 3) for k, v in scores.items()}, flush=True)
table = pd.DataFrame(rows)
table.to_csv(OUT / "descriptor_groups.csv", index=False)
print(table.round(3).to_string(index=False))
