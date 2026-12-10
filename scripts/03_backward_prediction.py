"""Backward prediction: what can be inferred from the four optima? (Fig. 5A)

Run: python 03_backward_prediction.py
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold
from sklearn.metrics import balanced_accuracy_score, r2_score

from common import METADATA, N_JOBS, OUT, SEED, load

REPEATS = 20
df, features, _ = load()
meta = pd.read_excel(METADATA, sheet_name="analysis_metadata").set_index("RefSeq_accn").loc[df["genome_id"]].reset_index()
optima = pd.DataFrame({"temperature": df["temperature_opt_C"], "pH": df["pH_opt"], "salinity": df["salinity_opt_percent_NaCl"],
                       "log10_pressure": np.log10(df["pressure_opt_MPa"])}).astype(float)
oxygen = meta["Oxygen_Relationship"].map({"Obligate aerobe": "aerobe", "Aerobe": "aerobe", "Obligate anaerobe": "anaerobe", "Facultative anaerobe": "facultative"})
isolation = meta["isolation_type"].astype(str).str.split(" - ").str[0].replace({"Animal": np.nan})
counts = df["phylum"].value_counts()
phylum7 = df["phylum"].where(df["phylum"].map(counts) >= 5, "other phyla")
REGRESSION = {"GC content": df["gc_percent"], "Membrane-protein fraction": df["frac_proteins_membrane"],
              "Signal-peptide non-membrane fraction": df["frac_proteins_sp_nonmem"], "Other non-membrane fraction": df["frac_proteins_other_nonmem"],
              "IDR residue fraction": df["idr_residue_fraction_of_proteome"], "Disorder per protein": df["protein_unit_mean_fraction_disordered"],
              "Mean IDR length": df["mean_idr_length"], "log10 proteome size": df["log10_total_proteome_residues"]}
CLASSIFICATION = {"Domain": df["domain"], "Oxygen relationship": oxygen, "Isolation habitat": isolation, "Phylum": phylum7}
TASKS = [(k, "regression", np.asarray(v, float)) for k, v in REGRESSION.items()] + [(k, "classification", v.to_numpy(object)) for k, v in CLASSIFICATION.items()]
phylum_onehot = pd.get_dummies(df["phylum"]).to_numpy(float)


def fit_one(kind, X, y, tr, te, seed, classes):
    if kind == "regression":
        model = ExtraTreesRegressor(300, min_samples_leaf=2, max_features=1.0, random_state=seed, n_jobs=1).fit(X[tr], y[tr])
        return te, model.predict(X[te])
    model = ExtraTreesClassifier(300, min_samples_leaf=2, max_features=1.0, class_weight="balanced", random_state=seed, n_jobs=1).fit(X[tr], y[tr])
    proba = np.zeros((len(te), len(classes))); proba[:, np.searchsorted(classes, model.classes_)] = model.predict_proba(X[te])
    return te, proba


def score(kind, X, y, seed):
    classes = np.unique(y) if kind == "classification" else None
    if kind == "classification":
        splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=REPEATS, random_state=SEED).split(X, y))
    else:
        splits = list(RepeatedKFold(n_splits=5, n_repeats=REPEATS, random_state=SEED).split(X))
    out = Parallel(n_jobs=N_JOBS)(delayed(fit_one)(kind, X, y, tr, te, seed + i, classes) for i, (tr, te) in enumerate(splits))
    P = np.zeros((REPEATS, len(y), len(classes))) if kind == "classification" else np.zeros((REPEATS, len(y)))
    for i, (te, pred) in enumerate(out):
        P[i // 5, te] = pred
    if kind == "classification":
        return np.mean([balanced_accuracy_score(y, classes[np.argmax(P[r], axis=1)]) for r in range(REPEATS)])
    return np.mean([r2_score(y, P[r]) for r in range(REPEATS)])


rows = []
for tn, (name, kind, values) in enumerate(TASKS, start=1):
    ok = np.array([not (isinstance(v, float) and np.isnan(v)) for v in values]) if kind == "classification" else np.isfinite(values)
    y, seed = values[ok], SEED + 100 * tn
    result = {"property": name, "metric": "balanced accuracy" if kind == "classification" else "R2", "n_genomes": int(ok.sum()),
              "optima": score(kind, optima.to_numpy()[ok], y, seed)}
    if name not in ("Domain", "Phylum"):
        result["phylum_only"] = score(kind, phylum_onehot[ok], y, seed)
        result["optima_plus_phylum"] = score(kind, np.c_[optima.to_numpy()[ok], phylum_onehot[ok]], y, seed)
    rows.append(result)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in result.items()}, flush=True)
table = pd.DataFrame(rows)
table.to_csv(OUT / "backward_prediction.csv", index=False)
print(table.round(3).to_string(index=False))
