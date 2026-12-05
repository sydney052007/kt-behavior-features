"""5-fold LR comparison of R0 / R0d / R1 (W3). Uses only trainval students; test is never touched.

    python3 src/experiments/lr/run_r1_lr.py
Three feature sets, the same model (StandardScaler + LogisticRegression(C=np.inf)),
and exactly the same evaluation as R0 (A / B / C of evaluate.py). The features of R0d and R1 are computed inside each fold
once with make_fold_features(train, val) (statistics come only from that fold's training rows).

Outputs (aggregate numbers only):
    results/02_analysis/r1_lr_cv.csv       three sets x A / B / C (long format, with an extra column model)
    results/02_analysis/r1_lr_paired.csv   paired differences (per-fold delta-AUC for A, paired bootstrap delta-AUC for C)
    results/02_analysis/r1_lr_coef.csv     standardized LR coefficients of R1 (mean and standard deviation over the 5 folds)
OOF predictions (student level) are stored in data/interim/oof_cmp_<model>.csv, not in git.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # src/
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from cv import run_cv  # noqa: E402
from evaluate import evaluate, paired_delta_c, per_fold_auc  # noqa: E402
from features import R0_FEATURES  # noqa: E402
from features_r1 import R0D_FEATURES, R1_FEATURES, load_r1_frame, make_fold_features  # noqa: E402

FEATURE_SETS = {"R0": R0_FEATURES, "R0d": R0D_FEATURES, "R1": R1_FEATURES}
R0_REFERENCE = "results/02_analysis/r0_lr_cv.csv"      # The earlier R0 result (without StandardScaler), used to confirm the numbers did not change


def make_model():
    # No regularization (C=np.inf); StandardScaler is fit only on the training rows of each fold (guaranteed by the Pipeline)
    return Pipeline([("scale", StandardScaler()),
                     ("lr", LogisticRegression(C=np.inf, max_iter=1000))])


def run_one(tv, name):
    """Run the 5-fold CV of one feature set; returns (CVResult, number of convergence warnings)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = run_cv(tv, FEATURE_SETS[name], make_model, feature_builder=make_fold_features)
    n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    res.oof.to_csv(f"data/interim/oof_cmp_{name}.csv", index=False)
    return res, n_conv


def check_r0_unchanged(table):
    """After adding StandardScaler to R0, every metric of A must equal the earlier one (to 3 decimals)."""
    ref = pd.read_csv(R0_REFERENCE)
    ref = ref[ref["eval"] == "A"].set_index("metric")
    new = table[table["eval"] == "A"].set_index("metric")
    bad = []
    for m in ["roc_auc", "pr_auc", "f1", "accuracy"]:
        for col in ["value", "std"]:
            if round(ref.at[m, col], 3) != round(new.at[m, col], 3):
                bad.append(f"{m}.{col}: before {ref.at[m, col]:.4f} -> now {new.at[m, col]:.4f}")
    return bad


def main() -> None:
    df = load_r1_frame()
    n_test = int((df["role"] == "test").sum())
    tv = df[df["role"] == "trainval"].reset_index(drop=True)      # explicitly drop the test rows
    assert (tv["role"] == "trainval").all() and tv["fold"].between(0, 4).all()
    print(f"[r1_lr] dropped {n_test:,} test rows; using {len(tv):,} trainval rows")

    results, tables, n_warn = {}, [], {}
    for name in FEATURE_SETS:
        results[name], n_warn[name] = run_one(tv, name)
        t = evaluate(results[name].oof, results[name].thresholds)
        t.insert(0, "model", name)
        tables.append(t)
        if name == "R0":
            bad = check_r0_unchanged(t)
            if bad:
                print("\n[stop] After adding StandardScaler, R0 differs from the earlier numbers:\n  " + "\n  ".join(bad))
                sys.exit(1)
            print("[r1_lr] check passed: A of R0 + StandardScaler equals the earlier one (3 decimals)")
    table = pd.concat(tables, ignore_index=True)
    table.to_csv("results/02_analysis/r1_lr_cv.csv", index=False)

    # ---- paired differences
    pairs = [("R0d", "R0"), ("R1", "R0d")]                  # (new, old)
    fold_auc = {n: per_fold_auc(results[n].oof) for n in FEATURE_SETS}
    paired = []
    for new, old in pairs:
        d = fold_auc[new] - fold_auc[old]
        row = dict(eval="A", comparison=f"{new} - {old}", group="all_rows",
                   delta_auc=d.mean(), std=d.std(ddof=1), n_folds_better=int((d > 0).sum()))
        row.update({f"fold{f}": d[f] for f in d.index})
        paired.append(row)
        c = paired_delta_c(results[old].oof, results[new].oof)
        for _, r in c.iterrows():
            paired.append(dict(eval="C", comparison=f"{new} - {old}", group=r["group"],
                               delta_auc=r["delta_auc"], ci_low=r["ci_low"], ci_high=r["ci_high"]))
    paired = pd.DataFrame(paired)
    paired.to_csv("results/02_analysis/r1_lr_paired.csv", index=False)

    # ---- R1 coefficients (standardized; one set per fold)
    coef = pd.DataFrame([m.named_steps["lr"].coef_[0] for m in results["R1"].models],
                        columns=R1_FEATURES)
    coef_sum = pd.DataFrame({"mean": coef.mean(), "std": coef.std(ddof=1)})
    coef_sum.to_csv("results/02_analysis/r1_lr_coef.csv")

    # ---- print
    pd.set_option("display.width", 220)
    print("\n=== A all rows (mean +/- standard deviation over the 5 folds) ===")
    a = table[table["eval"] == "A"]
    for m in ["roc_auc", "pr_auc", "f1", "accuracy", "acc_baseline_all_correct", "threshold"]:
        cells = [f"{a[(a.model == n) & (a.metric == m)]['value'].iloc[0]:.4f} ± "
                 f"{a[(a.model == n) & (a.metric == m)]['std'].iloc[0]:.4f}" for n in FEATURE_SETS]
        print(f"  {m:26s}" + "   ".join(f"{n}: {c}" for n, c in zip(FEATURE_SETS, cells)))

    print("\n=== B position buckets (merged OOF) ===")
    b = table[table["eval"] == "B"].pivot_table(index=["group", "metric"], columns="model",
                                                values="value", sort=False)[list(FEATURE_SETS)]
    b["n_rows"] = table[(table["eval"] == "B") & (table.model == "R0")].set_index(["group", "metric"])["n_rows"]
    print(b.round(4).to_string())

    print("\n=== C fixed cut points (95% cluster bootstrap CI) ===")
    c = table[(table["eval"] == "C") & table["metric"].isin(["roc_auc", "pr_auc"])]
    for g in c["group"].unique():
        n_rows = c[(c.group == g) & (c.model == "R0")]["n_rows"].iloc[0]
        n_stu = c[(c.group == g) & (c.model == "R0")]["n_students"].iloc[0]
        wr = table[(table["eval"] == "C") & (table.group == g) & (table.metric == "wrong_rate") & (table.model == "R0")]["value"].iloc[0]
        print(f"  {g} (sequences {n_rows}, students {n_stu}, wrong rate {wr:.3f})")
        for m in ["roc_auc", "pr_auc"]:
            cells = []
            for n in FEATURE_SETS:
                r = c[(c.group == g) & (c.model == n) & (c.metric == m)].iloc[0]
                cells.append(f"{n}: {r['value']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]")
            print(f"    {m:8s}" + "   ".join(cells))

    print("\n=== paired difference delta-AUC ===")
    for _, r in paired[paired["eval"] == "A"].iterrows():
        folds = ", ".join(f"{r[f'fold{f}']:+.4f}" for f in range(5))
        print(f"  A {r['comparison']:9s} per fold: [{folds}]  mean {r['delta_auc']:+.4f}  std {r['std']:.4f}  "
              f"folds where new is better {int(r['n_folds_better'])}/5")
    for _, r in paired[paired["eval"] == "C"].iterrows():
        print(f"  C {r['group']:5s} {r['comparison']:9s} ΔAUC {r['delta_auc']:+.4f}  95% CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")

    print("\n=== number of convergence warnings (ConvergenceWarning) ===")
    print("  " + "  ".join(f"{n}: {k}" for n, k in n_warn.items()))

    print("\n=== LR coefficients of R1 (standardized; mean +/- standard deviation over the 5 folds) ===")
    for f_, r in coef_sum.iterrows():
        print(f"  {f_:14s} {r['mean']:+.4f} ± {r['std']:.4f}")
    print("\n[r1_lr] saved results/02_analysis/r1_lr_cv.csv, r1_lr_paired.csv, r1_lr_coef.csv")


if __name__ == "__main__":
    main()
