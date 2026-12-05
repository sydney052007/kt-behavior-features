"""Organize the raw output of run_r1r.py into the aggregate csv files that are finally stored (reruns no experiment; only splits and computes differences).

    python3 src/experiments/variant_r1r/run_r1r.py > results/03_process/r1r_run.log 2>&1     # run the experiment first (raw output)
    python3 src/experiments/variant_r1r/finalize_r1r_results.py                    # then organize

Reads: results/02_analysis/r1r_paired.csv (raw, with the three analyses own_best / same_cfg_R1best / todo_pr),
       results/01_preprocessing/r1r_new_features.csv, results/02_analysis/r1r_a_summary.csv
Writes:
    r1r_paired.csv              keeps only own_best: R1r-R1, R0d_rel-R0d (LR and RF; per-fold A, t=6 / t=11 of C)
    r1r_paired_same_config.csv  supplement: RF with the best R1 setting on both sides
    r1_minus_r0d_pr_auc.csv     delta-PR-AUC of R1-R0d (LR and RF)
    r1r_feature_stats.csv       mean, standard deviation, minimum, maximum of the 4 new features, and correlation with correct
    r1r_vs_r0d_rel.csv          A comparison of R1r and R0d_rel (ROC-AUC, PR-AUC and differences)
All aggregate numbers only.
"""
import os

import pandas as pd

P01, P02 = "results/01_preprocessing/", "results/02_analysis/"      # preprocessing and description / final analysis tables


def main() -> None:
    paired = pd.read_csv(P02 + "r1r_paired.csv")
    assert {"own_best", "same_cfg_R1best", "todo_pr"} <= set(paired["analysis"]), \
        "r1r_paired.csv has already been organized; rerun run_r1r.py first and then run this script"

    paired[paired["analysis"] == "own_best"].to_csv(P02 + "r1r_paired.csv", index=False)
    paired[paired["analysis"] == "same_cfg_R1best"].to_csv(P02 + "r1r_paired_same_config.csv", index=False)
    paired[paired["analysis"] == "todo_pr"].to_csv(P02 + "r1_minus_r0d_pr_auc.csv", index=False)

    # summary of the new features: only renamed
    pd.read_csv(P01 + "r1r_new_features.csv").to_csv(P01 + "r1r_feature_stats.csv", index=False)
    os.remove(P01 + "r1r_new_features.csv")

    # A comparison of R1r and R0d_rel: difference = R1r - R0d_rel (both have the 4 relative features, so the difference is the extra contribution of the
    # 7 behavior features that R1 has over R0d "when the relative features are already present"). Only the difference of the per-fold means; no paired confidence interval.
    s = pd.read_csv(P02 + "r1r_a_summary.csv")
    s = s[s["features"].isin(["R1r", "R0d_rel"])]
    rows = []
    for mt in ["LR", "RF"]:
        a = s[(s.model_type == mt) & (s.features == "R1r")].iloc[0]
        b = s[(s.model_type == mt) & (s.features == "R0d_rel")].iloc[0]
        for metric in ["roc_auc", "pr_auc"]:
            rows.append(dict(model_type=mt, metric=metric,
                             r1r_setting=a["setting"], r0d_rel_setting=b["setting"],
                             r1r_mean=a[f"{metric}_mean"], r1r_std=a[f"{metric}_std"],
                             r0d_rel_mean=b[f"{metric}_mean"], r0d_rel_std=b[f"{metric}_std"],
                             diff_r1r_minus_r0d_rel=a[f"{metric}_mean"] - b[f"{metric}_mean"]))
    pd.DataFrame(rows).to_csv(P02 + "r1r_vs_r0d_rel.csv", index=False)
    print("wrote r1r_paired.csv, r1r_paired_same_config.csv, r1_minus_r0d_pr_auc.csv, "
          "r1r_feature_stats.csv, r1r_vs_r0d_rel.csv")


if __name__ == "__main__":
    main()
