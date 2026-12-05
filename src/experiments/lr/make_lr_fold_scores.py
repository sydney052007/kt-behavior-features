"""Add the absolute per-fold ROC-AUC and PR-AUC of LR (R0 / R0d / R1) for A (same split of the student grouping).

    python3 src/experiments/lr/make_lr_fold_scores.py
The procedure is identical to run_r1_lr.py (StandardScaler + LogisticRegression(C=np.inf), make_fold_features called in every fold,
the same split_users.csv); it only saves the score of each fold; it does not save OOF predictions and does not overwrite any file in data/interim.
Output results/02_analysis/r1_lr_folds.csv (long format: model, fold, n_rows, roc_auc, pr_auc),
and prints the mean and standard deviation over the 5 folds compared with results/02_analysis/r1_lr_cv.csv (passes only if the difference is < 1e-9).
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # src/
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from cv import run_cv  # noqa: E402
from evaluate import per_fold_metric  # noqa: E402
from features_r1 import load_r1_frame, make_fold_features  # noqa: E402
from run_r1_lr import FEATURE_SETS, make_model  # noqa: E402

OUT_PATH = "results/02_analysis/r1_lr_folds.csv"
REF_PATH = "results/02_analysis/r1_lr_cv.csv"


def main() -> None:
    df = load_r1_frame()
    tv = df[df["role"] == "trainval"].reset_index(drop=True)        # trainval only; test is never touched
    assert (tv["role"] == "trainval").all() and tv["fold"].between(0, 4).all()
    rows = []
    for name, feats in FEATURE_SETS.items():
        res = run_cv(tv, feats, make_model, feature_builder=make_fold_features)
        roc, pr = per_fold_metric(res.oof), per_fold_metric(res.oof, "pr_auc")
        n = res.oof.groupby("fold").size()
        rows += [dict(model=name, fold=int(f), n_rows=int(n[f]), roc_auc=roc[f], pr_auc=pr[f]) for f in roc.index]
    out = pd.DataFrame(rows)
    out.to_csv(OUT_PATH, index=False)

    ref = pd.read_csv(REF_PATH)
    ref = ref[ref["eval"] == "A"].set_index(["model", "metric"])
    print("=== absolute score of each fold ===")
    print(out.pivot(index="fold", columns="model", values=["roc_auc", "pr_auc"]).round(4).to_string())
    print("\n=== comparison with r1_lr_cv.csv (mean and standard deviation over the 5 folds) ===")
    worst = 0.0
    for name in FEATURE_SETS:
        for m in ["roc_auc", "pr_auc"]:
            g = out[out.model == name][m]
            d_mean = abs(g.mean() - ref.at[(name, m), "value"])
            d_std = abs(g.std(ddof=1) - ref.at[(name, m), "std"])
            worst = max(worst, d_mean, d_std)
            print(f"  {name:4s} {m:8s} mean {g.mean():.10f} vs csv {ref.at[(name, m), 'value']:.10f} (diff {d_mean:.1e})"
                  f"   std {g.std(ddof=1):.10f} vs {ref.at[(name, m), 'std']:.10f} (diff {d_std:.1e})")
    assert worst < 1e-9, f"does not match r1_lr_cv.csv (max difference {worst:.2e})"
    print(f"\ncomparison passed: max difference {worst:.1e} < 1e-9; saved {OUT_PATH}")


if __name__ == "__main__":
    main()
