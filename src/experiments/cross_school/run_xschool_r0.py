"""Cross-school supplementary experiment: LR on R0 (without item_diff, last_correct) under the school-group split, to check whether the gain R0 -> R0d transfers to new schools.

    python3 src/experiments/cross_school/run_xschool_r0.py > results/03_process/xschool_r0_run.log 2>&1
Rules in the "Protocol" section of README.md, registered before running, not changed because of results:
  * The grouping reuses data/split_groups.csv (35 groups, 5 folds); it is not regenerated; test students are never touched.
  * R0 features = R0_FEATURES; LR = StandardScaler + LogisticRegression(C=np.inf).
  * The per-fold ROC-AUC of R0d reuses results/02_analysis/xschool_a_folds.csv. The paired bootstrap of C needs the per-row predictions of R0d,
    which were not saved at that time, so the LR R0d is recomputed here under the same grouping (LR is deterministic), and it continues only if the per-fold AUCs
    equal xschool_a_folds.csv.
  * Reading rule (unweighted 5-fold mean delta-AUC of A = R0d - R0): >= +0.06 transferable; < +0.04 a considerable part is a school / class effect; in between no conclusion.
Outputs (results/0*/xschool_r0_*.csv, aggregate numbers only, no user_id or school_id).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # src/
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from cv import run_cv  # noqa: E402
from evaluate import paired_delta_c, per_fold_metric  # noqa: E402
from features import R0_FEATURES  # noqa: E402
from features_r1 import R0D_FEATURES  # noqa: E402
from run_r1_lr import make_model as make_lr  # noqa: E402
from run_xschool import by_cluster, caching_builder  # noqa: E402
from xschool import load_xschool_frame  # noqa: E402

FOLD_COLS = [f"fold{k}" for k in range(5)]
HIGH, LOW = 0.06, 0.04                    # Thresholds of the reading rule (fixed before running)


def classify(delta_mean: float) -> str:
    """Apply the pre-registered reading rule to the unweighted 5-fold mean delta-AUC of A."""
    if delta_mean >= HIGH:
        return "most of the gain of item_diff transfers to new schools"
    if delta_mean < LOW:
        return "a considerable part of the gain of item_diff is a school / class effect"
    return "in between: report as is, no conclusion"


def student_split_reference():
    """Reference value under the student split: recomputed from the existing csv (the rounded value is not used)."""
    cv = pd.read_csv("results/02_analysis/r1_lr_cv.csv")
    cv = cv[(cv["eval"] == "A") & (cv["metric"] == "roc_auc")].set_index("model")
    p = pd.read_csv("results/02_analysis/r1_lr_paired.csv")
    p = p[(p["eval"] == "A") & (p["comparison"] == "R0d - R0")].iloc[0]
    ref = dict(r0=cv.at["R0", "value"], r0d=cv.at["R0d", "value"],
               diff_folds=p[FOLD_COLS].to_numpy(float), diff_mean=p["delta_auc"], diff_std=p["std"],
               n_better=int(p["n_folds_better"]))
    assert abs((ref["r0d"] - ref["r0"]) - ref["diff_mean"]) < 1e-9          # the two csv files agree with each other
    return ref


def main() -> None:
    tv = load_xschool_frame()                                    # trainval only; fold = cross-school fold
    assert (tv["role"] == "trainval").all() and len(tv) == 30516
    assert "item_diff" not in R0_FEATURES and "last_correct" not in R0_FEATURES
    grp_of = tv.set_index("order_id")["grp"]
    print(f"[xschool_r0] trainval {len(tv):,} rows; {tv['grp'].nunique()} groups", flush=True)

    r0 = run_cv(tv, R0_FEATURES, make_lr)                        # The R0 features are ready-made causal features and need no training-set statistics
    r0d = run_cv(tv, R0D_FEATURES, make_lr, feature_builder=caching_builder())
    r0_oof = r0.oof.assign(grp=r0.oof["order_id"].map(grp_of).to_numpy())
    r0d_oof = r0d.oof.assign(grp=r0d.oof["order_id"].map(grp_of).to_numpy())

    # The per-fold ROC-AUC of R0d reuses xschool_a_folds.csv; the recomputed values must equal it
    old = pd.read_csv("results/02_analysis/xschool_a_folds.csv")
    old = old[(old.model_type == "LR") & (old.features == "R0d")].set_index("fold").sort_index()
    r0d_auc = old["roc_auc"]
    assert np.abs(per_fold_metric(r0d_oof).to_numpy() - r0d_auc.to_numpy()).max() < 1e-9, "the recomputed R0d differs from xschool_a_folds.csv"
    rows_per_fold = old["n_rows"].astype(float)

    roc, pr = per_fold_metric(r0_oof), per_fold_metric(r0_oof, "pr_auc")
    d = r0d_auc - roc
    weighted = float(np.average(d.to_numpy(), weights=rows_per_fold.to_numpy()))
    verdict = classify(d.mean())

    fold_tab = pd.DataFrame({"fold": roc.index, "n_rows": rows_per_fold.to_numpy().astype(int), "r0_roc_auc": roc.to_numpy(),
                             "r0_pr_auc": pr.to_numpy(), "r0d_roc_auc": r0d_auc.to_numpy(), "diff_roc_auc": d.to_numpy()})
    fold_tab.to_csv("results/02_analysis/xschool_r0_a_folds.csv", index=False)
    summary = pd.DataFrame([
        dict(item="R0 ROC-AUC", mean=roc.mean(), std=roc.std(ddof=1)),
        dict(item="R0 PR-AUC", mean=pr.mean(), std=pr.std(ddof=1)),
        dict(item="R0d ROC-AUC (reused from xschool_a_folds.csv)", mean=r0d_auc.mean(), std=r0d_auc.std(ddof=1)),
        dict(item="R0d − R0 ROC-AUC (unweighted mean)", mean=d.mean(), std=d.std(ddof=1), n_folds_better=int((d > 0).sum()),
             weighted_mean=weighted, verdict=verdict)])
    summary.to_csv("results/02_analysis/xschool_r0_a_summary.csv", index=False)

    # ---- side-by-side with the student-split reference
    ref = student_split_reference()
    side = pd.DataFrame([
        dict(split="student split (existing csv)", r0_roc_auc=ref["r0"], r0d_roc_auc=ref["r0d"], diff_mean=ref["diff_mean"],
             diff_std=ref["diff_std"], n_folds_better=ref["n_better"], **{f"diff_fold{k}": v for k, v in enumerate(ref["diff_folds"])}),
        dict(split="school-group split (this experiment)", r0_roc_auc=roc.mean(), r0d_roc_auc=r0d_auc.mean(), diff_mean=d.mean(),
             diff_std=d.std(ddof=1), n_folds_better=int((d > 0).sum()), **{f"diff_fold{int(k)}": d[k] for k in d.index})])
    side.to_csv("results/02_analysis/xschool_r0_vs_student_split.csv", index=False)

    big_fold = int(pd.read_csv("results/01_preprocessing/xschool_folds.csv").query("contains_largest_group").iloc[0]["fold"])
    f0 = pd.DataFrame([dict(fold=big_fold, n_rows=int(rows_per_fold[big_fold]), r0_roc_auc=roc[big_fold],
                            r0d_roc_auc=r0d_auc[big_fold], diff_roc_auc=d[big_fold])])
    f0.to_csv("results/02_analysis/xschool_r0_fold0.csv", index=False)

    c = paired_delta_c(by_cluster(r0_oof), by_cluster(r0d_oof))   # delta = R0d - R0; resampling unit = group
    c = c.rename(columns={"delta_auc": "delta_roc_auc"})
    c.to_csv("results/02_analysis/xschool_r0_paired_c.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== reading rule (pre-registered) ===")
    print(f"  >= {HIGH:+.2f}: most of the gain of item_diff transfers to new schools; < {LOW:+.2f}: a considerable part is a school / class effect; in between: report as is, no conclusion")
    print(f"\n=== reference value under the student split (recomputed from the csv) ===\n  R0 {ref['r0']:.6f}  R0d {ref['r0d']:.6f}  difference {ref['diff_mean']:+.6f}")
    print("\n=== A: R0 of each fold (school-group split) ===")
    print(fold_tab.round(4).to_string(index=False))
    print(f"  R0 ROC-AUC {roc.mean():.4f} ± {roc.std(ddof=1):.4f}; PR-AUC {pr.mean():.4f} ± {pr.std(ddof=1):.4f}")
    print(f"\n=== R0d - R0 (school-group split; delta-AUC) ===\n  per fold [" + ", ".join(f"{x:+.4f}" for x in d) + f"]\n"
          f"  unweighted mean {d.mean():+.4f}  std {d.std(ddof=1):.4f}  better {int((d > 0).sum())}/5  row-weighted mean {weighted:+.4f}")
    print(f"  reading (by the registered rule): {verdict}")
    print("\n=== side by side: student split vs school-group split ===")
    print(side[["split", "r0_roc_auc", "r0d_roc_auc", "diff_mean", "diff_std", "n_folds_better"]].round(4).to_string(index=False))
    print(f"\n=== fold {big_fold} containing the largest group ===")
    print(f0.round(4).to_string(index=False))
    print("\n=== C: paired delta-AUC of R0d - R0 (95% CI, cluster bootstrap with the group as the unit, 2000 resamples, seed 42) ===")
    for _, r in c.iterrows():
        print(f"  {r['group']:5s} {r['delta_roc_auc']:+.4f}  [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]  (sequences {int(r['n_rows'])})")


if __name__ == "__main__":
    main()
