"""Sensitivity experiment for the smoothing parameter m of item_diff (report only; the adopted m is not changed; rules in the "Protocol" section of README.md, registered before running).

    python3 src/experiments/m_sensitivity/run_m_sensitivity.py > results/03_process/m_sensitivity_run.log 2>&1

Setting: student grouping, the existing split and inner fold (seed 42); only m is changed, one skill at a time while the other keeps the adopted value.
    Adopted value (47 -> 5, 311 -> 20), 47 in {4, 6} (311 = 20), 311 in {16, 24} (47 = 5), 5 settings in total.
Feature sets: R0d, R1. Models: LR (StandardScaler + LogisticRegression(C=np.inf)),
    RF (300 trees, sqrt, seed 42; R0d uses depth 8 / leaf 5, R1 uses depth None / leaf 50, no new search).
Criterion (fixed in advance): for each (model, feature set), if every setting has |delta A ROC-AUC| < 0.002 relative to the adopted value, and for every setting
    R1 - R0d is better in 5/5 folds -> "insensitive"; otherwise "sensitive". Overall insensitive only if all four (model, feature set) are insensitive.

Outputs (aggregate numbers only): results/02_analysis/m_sensitivity_cv.csv (long format), m_sensitivity_verdict.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # src/
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from cv import N_FOLDS, run_cv  # noqa: E402
from evaluate import per_fold_auc  # noqa: E402
from features_r1 import ITEM_M, R0D_FEATURES, R1_FEATURES, load_r1_frame, make_fold_features  # noqa: E402
from run_r1_lr import make_model as make_lr  # noqa: E402
from run_rf import make_rf  # noqa: E402

MAX_ABS_DELTA = 0.002            # Criterion (fixed in advance): |delta A ROC-AUC| must be smaller than this value
OUT_CV = "results/02_analysis/m_sensitivity_cv.csv"
OUT_VERDICT = "results/02_analysis/m_sensitivity_verdict.csv"
ADOPTED = "adopted"
# (setting name, m of 47, m of 311); the adopted value is counted only once
SETTINGS = [(ADOPTED, 5, 20), ("m47=4", 4, 20), ("m47=6", 6, 20), ("m311=16", 5, 16), ("m311=24", 5, 24)]
# (model, feature set) -> (feature columns, model function); RF uses the existing best setting, no new search
CELLS = {
    ("LR", "R0d"): (R0D_FEATURES, make_lr),
    ("LR", "R1"): (R1_FEATURES, make_lr),
    ("RF", "R0d"): (R0D_FEATURES, make_rf(8, 5)),
    ("RF", "R1"): (R1_FEATURES, make_rf(None, 50)),
}
LR_FOLDS = "results/02_analysis/r1_lr_folds.csv"
RF_GRID = "results/02_analysis/rf_grid_auc.csv"
RF_BEST = {"R0d": ("8", 5), "R1": ("None", 50)}     # (max_depth string, min_samples_leaf)
TOL = 1e-9


# ---------------------------------------------------------------- criterion (separate function, easy to test the boundary)

def cell_verdict(max_abs_delta: float, min_folds_better: int) -> str:
    """Verdict of one (model, feature set). max_abs_delta = the maximum |delta A ROC-AUC| over the non-adopted settings;
    min_folds_better = the minimum over all settings (including the adopted value) of the number of folds where R1 - R0d is better."""
    ok = (max_abs_delta < MAX_ABS_DELTA) and (min_folds_better >= N_FOLDS)
    return "insensitive" if ok else "sensitive"


def overall_verdict(cell_verdicts) -> str:
    """Overall insensitive only if all four (model, feature set) are insensitive."""
    return "insensitive" if all(v == "insensitive" for v in cell_verdicts) else "sensitive"


# ---------------------------------------------------------------- experiment

def caching_builder(m_map):
    """The features of the same fold are computed only once (shared by R0d and R1); m is given by m_map."""
    cache = {}

    def build(train, val):
        key = tuple(sorted(val["fold"].unique()))
        if key not in cache:
            cache[key] = make_fold_features(train, val, m_map)
        return cache[key]
    return build


def run_setting(tv, m47, m311):
    """One m setting: returns {(model, feature set): A ROC-AUC of each fold (Series, index = fold)}."""
    builder = caching_builder({"47": m47, "311": m311})
    return {cell: per_fold_auc(run_cv(tv, feats, make, feature_builder=builder).oof)
            for cell, (feats, make) in CELLS.items()}


def check_adopted_matches_existing(auc):
    """The per-fold A ROC-AUC of the adopted value must equal the existing result (difference < 1e-9), otherwise stop."""
    lr = pd.read_csv(LR_FOLDS, float_precision="round_trip")
    grid = pd.read_csv(RF_GRID, float_precision="round_trip", dtype={"max_depth": str}, keep_default_na=False)  # "None" is a string, not missing
    worst = 0.0
    for (mt, fs), s in auc.items():
        if mt == "LR":
            old = lr[lr["model"] == fs].set_index("fold")["roc_auc"]
        else:
            d, leaf = RF_BEST[fs]
            row = grid[(grid["features"] == fs) & (grid["max_depth"] == d) & (grid["min_samples_leaf"] == leaf)]
            assert len(row) == 1, (fs, d, leaf)
            old = pd.Series({k: row.iloc[0][f"fold{k}"] for k in range(N_FOLDS)})
        diff = float(np.max(np.abs(s.to_numpy() - old.loc[s.index].to_numpy())))
        worst = max(worst, diff)
        assert diff < TOL, f"the adopted value does not match the existing result: {mt} {fs} max difference {diff:.2e}"
    print(f"[m_sens] the adopted value matches the existing result: max difference of the per-fold A ROC-AUC of the 4 groups {worst:.1e} < {TOL:.0e}", flush=True)


def build_tables(all_auc):
    """all_auc: {setting: {(model, feature set): AUC of each fold}} -> (long-format table, verdict table)."""
    rows = []
    for name, m47, m311 in SETTINGS:
        auc = all_auc[name]
        for mt in ["LR", "RF"]:
            series = {"R0d": auc[(mt, "R0d")], "R1": auc[(mt, "R1")]}
            series["R1 - R0d"] = series["R1"] - series["R0d"]
            for fs, s in series.items():
                ref = {"R0d": all_auc[ADOPTED][(mt, "R0d")], "R1": all_auc[ADOPTED][(mt, "R1")]}
                ref["R1 - R0d"] = ref["R1"] - ref["R0d"]
                base = dict(setting=name, m_47=m47, m_311=m311, model_type=mt, features=fs, metric="A_roc_auc")
                for f in s.index:
                    rows.append(dict(base, fold=str(f), value=s[f], delta_vs_adopted=s[f] - ref[fs][f]))
                rows.append(dict(base, fold="mean", value=s.mean(), delta_vs_adopted=s.mean() - ref[fs].mean(),
                                 n_folds_better=int((s > 0).sum()) if fs == "R1 - R0d" else np.nan))
    cv = pd.DataFrame(rows)
    mean = cv[cv["fold"] == "mean"]
    vrows = []
    for (mt, fs) in CELLS:
        d = mean[(mean["model_type"] == mt) & (mean["features"] == fs) & (mean["setting"] != ADOPTED)]
        pair = mean[(mean["model_type"] == mt) & (mean["features"] == "R1 - R0d")]
        mad, minb = float(d["delta_vs_adopted"].abs().max()), int(pair["n_folds_better"].min())
        vrows.append(dict(model_type=mt, features=fs, max_abs_delta_auc=mad, min_folds_better_r1_minus_r0d=minb,
                          verdict=cell_verdict(mad, minb)))
    vt = pd.DataFrame(vrows)
    vt = pd.concat([vt, pd.DataFrame([dict(model_type="all", features="all", verdict=overall_verdict(vt["verdict"]))])],
                   ignore_index=True)
    vt["min_folds_better_r1_minus_r0d"] = vt["min_folds_better_r1_minus_r0d"].astype("Int64")   # integer (the total row is missing)
    return cv, vt


def main() -> None:
    t0 = time.time()
    df = load_r1_frame()
    tv = df[df["role"] == "trainval"].reset_index(drop=True)          # explicitly drop the test rows
    assert (tv["role"] == "trainval").all() and len(tv) == 30516
    assert ITEM_M == {"47": 5, "311": 20}                              # the adopted value was not touched
    print(f"[m_sens] trainval {len(tv):,} rows (dropped {len(df) - len(tv):,} test rows)", flush=True)

    all_auc = {}
    for name, m47, m311 in SETTINGS:
        all_auc[name] = run_setting(tv, m47, m311)
        if name == ADOPTED:
            check_adopted_matches_existing(all_auc[name])
        for cell, s in all_auc[name].items():
            print(f"[m_sens] {name:8s} (m47={m47}, m311={m311}) {cell[0]} {cell[1]:3s} A ROC-AUC "
                  f"{s.mean():.4f}   (cumulative {time.time() - t0:.0f}s)", flush=True)

    cv, vt = build_tables(all_auc)
    cv.to_csv(OUT_CV, index=False)
    vt.to_csv(OUT_VERDICT, index=False)
    pd.set_option("display.width", 200)
    print("\n=== mean A ROC-AUC of each setting, difference from the adopted value ===")
    print(cv[cv["fold"] == "mean"].drop(columns=["fold", "metric"]).to_string(index=False, float_format=lambda x: f"{x:+.5f}"))
    print("\n=== criterion ===")
    print(vt.to_string(index=False))
    assert not ({"user_id", "school_id"} & (set(cv.columns) | set(vt.columns)))      # aggregates only
    print(f"\n[m_sens] done ({time.time() - t0:.0f}s); wrote {OUT_CV}, {OUT_VERDICT}", flush=True)


if __name__ == "__main__":
    main()
