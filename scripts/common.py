"""Shared helpers: load the released tables and define targets, descriptor groups and the model."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent            # the folder with the Excel tables
DESCRIPTORS = ROOT / "Descriptors.xlsx"
METADATA = ROOT / "Metadata.xlsx"
OUT = Path(__file__).resolve().parent / "output"; OUT.mkdir(exist_ok=True)
SEED = 20260921
N_JOBS = int(os.environ.get("N_JOBS", os.cpu_count() or 1))

# (name, column, log10-transformed)
TARGETS = [("temperature", "temperature_opt_C", False), ("pH", "pH_opt", False),
           ("salinity", "salinity_opt_percent_NaCl", False), ("pressure", "pressure_opt_MPa", True)]
GROUPS = {"protein": "protein_unit_mean_", "idr": "idr_unit_mean_", "membrane": "membrane_unit_mean_",
          "sp_nonmem": "sp_nonmem_unit_mean_", "other_nonmem": "other_nonmem_unit_mean_"}


def load():
    """Descriptor table (one row per genome) and the list of the 74 descriptor columns (14 architecture + 5 x 12)."""
    df = pd.read_excel(DESCRIPTORS)
    features = list(df.columns[list(df.columns).index("gc_percent") + 1:])
    assert len(features) == 74
    architecture = features[:14]
    return df, features, architecture


def group_features(features, group):
    cols = [f for f in features[14:] if f.startswith(GROUPS[group])]     # the first 14 columns are the architecture descriptors
    assert len(cols) == 12
    return cols


def target_values(df, column, log10):
    y = df[column].to_numpy(float)
    return np.log10(y) if log10 else y


def make_families(features):
    """The 28 descriptor families (a partition of the 74 descriptors): proteome size, IDR/disorder architecture, location sizes (the fractions of proteins
    in each location class) and, for each of the five protein groups, charge, polar, hydropathy/patterning, aromatic and other-residue families."""
    architecture = features[:14]
    size = ["log10_total_proteome_residues", "log10_protein_count", "mean_protein_length"]
    location = ["frac_proteins_membrane", "frac_proteins_sp_nonmem", "frac_proteins_other_nonmem"]
    families = {"Proteome size": size, "IDR/disorder architecture": [f for f in architecture if f not in size + location], "Location sizes": location}
    short = {"protein": "Prot", "idr": "IDR", "membrane": "Memb", "sp_nonmem": "SP-nonmem", "other_nonmem": "Other-nonmem"}
    for group, prefix in GROUPS.items():
        a = lambda *names: [prefix + n for n in names]
        families[f"{short[group]} charge"] = a("aa_frac_charged", "aa_frac_positive", "aa_frac_negative", "cider_ncpr", "cider_kappa", "cider_scd")
        families[f"{short[group]} polar"] = a("aa_frac_polar")
        families[f"{short[group]} hydropathy/patterning"] = a("aa_frac_hydrophobic", "cider_mean_hydropathy", "cider_shd")
        families[f"{short[group]} aromatic"] = a("aa_frac_aromatic")
        families[f"{short[group]} other residues"] = a("aa_frac_other")
    assert sorted(sum(families.values(), [])) == sorted(features) and len(families) == 28
    return families
