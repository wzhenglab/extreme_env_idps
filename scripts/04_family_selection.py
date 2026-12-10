"""Nested selection of descriptor families (Fig. 4B, 4C).

Run:   python 04_family_selection.py
"""
import argparse
import time
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold

from common import N_JOBS, OUT, SEED, TARGETS, load, make_families, target_values

parser = argparse.ArgumentParser()
parser.add_argument("--targets", nargs="+", default=[t[0] for t in TARGETS], choices=[t[0] for t in TARGETS])
parser.add_argument("--outer-repeats", type=int, default=5)
parser.add_argument("--max-outer-splits", type=int, default=None, help="stop after this many outer splits (quick check)")
args = parser.parse_args()
BEAM, CHUNK = 40, 40

df, features, _ = load()
families = make_families(features); names = list(families)
family_columns = [[features.index(f) for f in families[n]] for n in names]
X_all = df[features].to_numpy(float)
columns_of = lambda combo: sum((family_columns[i] for i in combo), [])
t0 = time.time()


def model(seed):
    return ExtraTreesRegressor(200, min_samples_leaf=2, max_features=1.0, random_state=seed, n_jobs=1)


def score_subset(X, y, cols, splits, seed):
    """pooled out-of-fold R2 of a column subset, averaged over the 2 inner repeats"""
    r2 = []
    for r in range(2):
        pred = np.empty(len(y))
        for f in range(5):
            tr, te = splits[r * 5 + f]
            pred[te] = model(seed + r * 100 + f).fit(X[tr][:, cols], y[tr]).predict(X[te][:, cols])
        r2.append(r2_score(y, pred))
    return float(np.mean(r2))


def score_combinations(par, X, y, combos, splits, seed):
    chunks = [combos[i:i + CHUNK] for i in range(0, len(combos), CHUNK)]
    out = par(delayed(lambda cc: [score_subset(X, y, columns_of(c), splits, seed) for c in cc])(cc) for cc in chunks)
    return np.array([s for o in out for s in o])


def predict(X, y, tr, te, cols, seed):
    return model(seed).fit(X[tr][:, cols], y[tr]).predict(X[te][:, cols])


singles = {k: list(combinations(range(len(names)), k)) for k in (1, 2, 3)}
summary, frequency = [], {}
with Parallel(n_jobs=N_JOBS) as par:
    for tn, (target, column, log10) in enumerate(TARGETS, start=1):
        if target not in args.targets:
            continue
        y = target_values(df, column, log10); X = X_all; n = len(y); seed = SEED + 1000 * tn
        outer = list(RepeatedKFold(n_splits=5, n_repeats=args.outer_repeats, random_state=seed + 21).split(np.arange(n)))
        n_outer = len(outer) if args.max_outer_splits is None else min(len(outer), args.max_outer_splits)
        pred = np.zeros((4, args.outer_repeats, n)); pred_all = np.zeros((args.outer_repeats, n)); winners = []
        for i in range(n_outer):
            tr, te = outer[i]
            inner = list(RepeatedKFold(n_splits=5, n_repeats=2, random_state=seed + 100 + i).split(np.arange(len(tr))))
            sc = {k: score_combinations(par, X[tr], y[tr], singles[k], inner, seed) for k in (1, 2, 3)}
            top = np.argsort(-sc[3])[:BEAM]
            combos4 = sorted({tuple(sorted(set(singles[3][j]) | {f})) for j in top for f in range(len(names)) if f not in singles[3][j]})
            sc[4] = score_combinations(par, X[tr], y[tr], combos4, inner, seed)
            candidates = {**singles, 4: combos4}
            for k in (1, 2, 3, 4):
                j = int(np.argmax(sc[k])); combo = candidates[k][j]
                winners.append({"outer_split": i, "size": k, "families": "; ".join(names[a] for a in combo), "inner_score": sc[k][j]})
                pred[k - 1, i // 5, te] = predict(X, y, tr, te, columns_of(combo), seed + 7)
            pred_all[i // 5, te] = predict(X, y, tr, te, list(range(X.shape[1])), seed + 7)
            pd.DataFrame(winners).to_csv(OUT / f"family_selection_winners_{target}.csv", index=False)
            print(f"[{(time.time() - t0) / 60:6.1f} min] {target}: outer split {i + 1}/{n_outer} done", flush=True)
        done_repeats = n_outer // 5
        if done_repeats:                                   # R2 needs complete outer repeats (all five folds)
            row = {"target": target, "outer_repeats_completed": done_repeats}
            for k in (1, 2, 3, 4):
                row[f"nested_r2_{k}_families"] = np.mean([r2_score(y, pred[k - 1, r]) for r in range(done_repeats)])
            row["nested_r2_all_74"] = np.mean([r2_score(y, pred_all[r]) for r in range(done_repeats)])
            summary.append(row); print(pd.DataFrame([row]).round(3).to_string(index=False), flush=True)
        w3 = pd.DataFrame(winners).query("size == 3")
        for fam in names:
            frequency.setdefault(fam, {})[target] = float(w3.families.map(lambda s: fam in s.split("; ")).mean())
if summary:
    pd.DataFrame(summary).to_csv(OUT / "family_selection_nested_r2.csv", index=False)
pd.DataFrame(frequency).T.rename_axis("family").sort_values(list(next(iter(frequency.values()))), ascending=False).to_csv(OUT / "family_selection_frequency_size3.csv")
