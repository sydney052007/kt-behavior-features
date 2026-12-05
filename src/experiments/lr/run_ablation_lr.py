"""LR ablation (additive / subtractive). Features, StandardScaler pipeline and evaluation are the same as in run_r1_lr.py.

    python3 src/experiments/lr/run_ablation_lr.py
The features of each fold are computed only once (make_fold_features, statistics come only from that fold's training rows)
and shared by all feature sets, so every set uses exactly the same folds and validation rows.
Every delta is "this set - the reference set": the delta of a subtractive ablation is negative if removing that group of features makes the model worse.

Outputs (aggregate numbers only):
    results/02_analysis/ablation_lr_cv.csv      A / B / C of every set (long format, with an extra column model)
    results/02_analysis/ablation_lr_paired.csv  paired delta-AUC of every (set, reference set) (per fold for A, paired bootstrap for C)
    results/02_analysis/ablation_lr_steps.csv   delta-AUC of each step R0 -> R0d -> R1
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # src/
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from cv import run_cv  # noqa: E402
from evaluate import evaluate, paired_delta_c, per_fold_auc  # noqa: E402
from features import R0_FEATURES  # noqa: E402
from features_r1 import R0D_FEATURES, R1_FEATURES, load_r1_frame, make_fold_features  # noqa: E402
from run_r1_lr import make_model  # noqa: E402  (StandardScaler + LogisticRegression(C=np.inf))

HINT = ["hint_rate", "last_hint"]
TIME = ["mean_log_time", "last_log_time"]
ATT = ["mean_log_att", "last_log_att"]
SCAFFOLD = ["scaffold_rate"]


def _minus(cols, drop):
    return [c for c in cols if c not in drop]


# name -> feature columns. The first three are the reference sets (R0, R0d, R1).
FEATURE_SETS = {
    "R0": R0_FEATURES,
    "R0d": R0D_FEATURES,
    "R1": R1_FEATURES,
    # additive
    "R0+item_diff": R0_FEATURES + ["item_diff"],
    "R0+last_correct": R0_FEATURES + ["last_correct"],
    "R0d+hint": R0D_FEATURES + HINT,
    "R0d+time": R0D_FEATURES + TIME,
    "R0d+att": R0D_FEATURES + ATT,
    "R0d+scaffold": R0D_FEATURES + SCAFFOLD,
    "R0d+mean_only": R0D_FEATURES + ["hint_rate", "mean_log_time", "mean_log_att", "scaffold_rate"],
    "R0d+last_only": R0D_FEATURES + ["last_hint", "last_log_time", "last_log_att"],
    # subtractive (relative to R1)
    "R1-hint": _minus(R1_FEATURES, HINT),
    "R1-time": _minus(R1_FEATURES, TIME),
    "R1-att": _minus(R1_FEATURES, ATT),
    "R1-scaffold": _minus(R1_FEATURES, SCAFFOLD),
}
# (this set, reference set)
COMPARISONS = [
    ("R0+item_diff", "R0"), ("R0+item_diff", "R0d"),
    ("R0+last_correct", "R0"), ("R0+last_correct", "R0d"),
    ("R0d+hint", "R0d"), ("R0d+time", "R0d"), ("R0d+att", "R0d"), ("R0d+scaffold", "R0d"),
    ("R0d+mean_only", "R0d"), ("R0d+last_only", "R0d"),
    ("R1-hint", "R1"), ("R1-time", "R1"), ("R1-att", "R1"), ("R1-scaffold", "R1"),
]
STEPS = [("R0d", "R0"), ("R1", "R0d"), ("R1", "R0")]     # R0 -> R0d -> R1, the last row is the total
PREV_RESULT = "results/02_analysis/r1_lr_cv.csv"


def caching_builder():
    """Wrap make_fold_features: compute each fold only once and share it among all feature sets.
    The validation fold number is the key (the training rows are the other folds, so the key maps to exactly one train/val pair)."""
    cache = {}

    def build(train, val):
        key = tuple(sorted(val["fold"].unique()))
        if key not in cache:
            cache[key] = make_fold_features(train, val)
        return cache[key]
    return build


def run_sets(tv, names):
    """Run the 5-fold CV for every feature set in names; returns {name: (CVResult, number of convergence warnings)}."""
    builder = caching_builder()
    out = {}
    for name in names:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = run_cv(tv, FEATURE_SETS[name], make_model, feature_builder=builder)
        out[name] = (res, sum(issubclass(w.category, ConvergenceWarning) for w in caught))
    return out


def compare(results, new, ref):
    """Paired differences of (set, reference set): per-fold differences for A + paired cluster bootstrap for C. Returns a list of dicts."""
    a_new, a_ref = per_fold_auc(results[new][0].oof), per_fold_auc(results[ref][0].oof)
    d = a_new - a_ref
    rows = [dict(model=new, reference=ref, eval="A", group="all_rows", delta_auc=d.mean(),
                 std=d.std(ddof=1), n_folds_better=int((d > 0).sum()),
                 **{f"fold{f}": d[f] for f in d.index})]
    c = paired_delta_c(results[ref][0].oof, results[new][0].oof)
    for _, r in c.iterrows():
        rows.append(dict(model=new, reference=ref, eval="C", group=r["group"], delta_auc=r["delta_auc"],
                         ci_low=r["ci_low"], ci_high=r["ci_high"]))
    return rows


def main() -> None:
    df = load_r1_frame()
    n_test = int((df["role"] == "test").sum())
    tv = df[df["role"] == "trainval"].reset_index(drop=True)       # explicitly drop the test rows
    assert (tv["role"] == "trainval").all() and tv["fold"].between(0, 4).all()
    print(f"[ablation] dropped {n_test:,} test rows; using {len(tv):,} trainval rows; {len(FEATURE_SETS)} feature sets")

    results = run_sets(tv, list(FEATURE_SETS))

    # The validation rows of all sets must be exactly the same as R0 (same fold, same rows, same order)
    base = results["R0"][0].oof[["order_id", "fold"]]
    for name, (res, _) in results.items():
        assert res.oof[["order_id", "fold"]].equals(base), f"the folds / validation rows of {name} differ from the other sets"

    tables = []
    for name, (res, _) in results.items():
        t = evaluate(res.oof, res.thresholds)
        t.insert(0, "model", name)
        tables.append(t)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv("results/02_analysis/ablation_lr_cv.csv", index=False)

    # Check against the R0 / R0d / R1 results of the previous run_r1_lr.py (A's AUC to 4 decimals)
    prev = pd.read_csv(PREV_RESULT)
    for name in ["R0", "R0d", "R1"]:
        for m in ["roc_auc", "pr_auc"]:
            now = table[(table.model == name) & (table["eval"] == "A") & (table.metric == m)]["value"].iloc[0]
            old = prev[(prev.model == name) & (prev["eval"] == "A") & (prev.metric == m)]["value"].iloc[0]
            assert round(now, 4) == round(old, 4), f"{name} {m} differs from {PREV_RESULT}: {old:.4f} -> {now:.4f}"
    print("[ablation] check passed: A of R0 / R0d / R1 equals the result of run_r1_lr.py (4 decimals)")

    paired = pd.DataFrame([r for new, ref in COMPARISONS for r in compare(results, new, ref)])
    paired.to_csv("results/02_analysis/ablation_lr_paired.csv", index=False)
    steps = pd.DataFrame([dict(step=f"{ref} -> {new}", **{k: v for k, v in r.items() if k not in ("model", "reference")})
                          for new, ref in STEPS for r in compare(results, new, ref)])
    steps.to_csv("results/02_analysis/ablation_lr_steps.csv", index=False)

    # ---- print
    pd.set_option("display.width", 220)
    print("\n=== A: ROC-AUC / PR-AUC of each set (mean +/- standard deviation over the 5 folds) ===")
    a = table[table["eval"] == "A"].set_index(["model", "metric"])
    for name in FEATURE_SETS:
        r, p = a.loc[(name, "roc_auc")], a.loc[(name, "pr_auc")]
        print(f"  {name:16s} ROC {r['value']:.4f} ± {r['std']:.4f}   PR {p['value']:.4f} ± {p['std']:.4f}"
              f"   ({len(FEATURE_SETS[name])} features)")

    print("\n=== A: paired delta-AUC (this set - reference set; differences over the 5 folds) ===")
    for _, r in paired[paired["eval"] == "A"].iterrows():
        folds = ", ".join(f"{r[f'fold{f}']:+.4f}" for f in range(5))
        print(f"  {r['model']:16s} vs {r['reference']:4s} [{folds}]  mean {r['delta_auc']:+.4f}  "
              f"std {r['std']:.4f}  better {int(r['n_folds_better'])}/5")

    print("\n=== C: paired delta-AUC and 95% cluster bootstrap CI ===")
    for _, r in paired[paired["eval"] == "C"].iterrows():
        print(f"  {r['model']:16s} vs {r['reference']:4s} {r['group']:5s} {r['delta_auc']:+.4f}  "
              f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")

    print("\n=== Summary: delta-AUC of each step R0 -> R0d -> R1 ===")
    for step in steps["step"].unique():
        s = steps[steps.step == step]
        ra = s[s["eval"] == "A"].iloc[0]
        line = f"  {step:11s} A {ra['delta_auc']:+.4f} ± {ra['std']:.4f} ({int(ra['n_folds_better'])}/5 fold)"
        for _, rc in s[s["eval"] == "C"].iterrows():
            line += f" | {rc['group']} {rc['delta_auc']:+.4f} [{rc['ci_low']:+.4f}, {rc['ci_high']:+.4f}]"
        print(line)

    print("\n=== number of convergence warnings ===")
    bad = {n: k for n, (_, k) in results.items() if k}
    print("  all 0" if not bad else f"  {bad}")
    print("\n[ablation] saved results/02_analysis/ablation_lr_cv.csv, ablation_lr_paired.csv, ablation_lr_steps.csv")


if __name__ == "__main__":
    main()
