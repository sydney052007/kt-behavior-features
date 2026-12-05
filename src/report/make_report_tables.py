"""Wide report tables: reshape the long-format files of results/02_analysis into wide format and write them to results/05_report_tables/.

    python3 src/report/make_report_tables.py
Principles:
  * All numbers are taken directly from the long-format files; no statistic is recomputed (only filtering, side-by-side placement and renaming columns).
  * Rows = comparison objects (model x feature set ...), columns = metrics; each metric has separate numeric columns (mean, sd, or value, ci_low, ci_high).
  * In addition each metric has a "formatted string column" (suffix _str, 4 decimals, a CI written as "0.7547 [0.7280, 0.7806]").
    Numeric columns are always numbers, string columns only hold the human-readable format; the two are kept separate.
  * A, B and C each get their own table, not merged (c_ablation has columns for both A and C as specified, no B).
  * The source files of each table are recorded in TABLES[table name]["sources"]; tests/report/test_report_tables.py checks that every number in a table can be found in its source files.
"""
import os

import numpy as np
import pandas as pd

R2 = "results/02_analysis/"
OUT = "results/05_report_tables/"
FEATS = ["R0", "R0d", "R1"]
FOLDS = [f"fold{k}" for k in range(5)]
# Text columns (for identification, not numeric); any other column that is not *_str must be numeric (or boolean)
ID_COLS = {"model_type", "features", "setting", "analysis", "comparison", "group", "reference", "split", "bucket",
           "max_depth", "setting_R0", "setting_R0d", "setting_R1", "segment_type", "segment", "model", "note"}


def rd(name):
    """Read the long-format files; max_depth has the string "None", which pandas must not treat as missing."""
    return pd.read_csv(R2 + name, dtype={"max_depth": str}, keep_default_na=False, na_values=[""])


def one(df, **kw):
    sel = df
    for k, v in kw.items():
        sel = sel[sel[k] == v]
    assert len(sel) == 1, (kw, len(sel))
    return sel.iloc[0]


# ---- formatted strings (4 decimals)
def f4(x): return f"{x:.4f}"
def pm(m, s): return f"{m:.4f} ± {s:.4f}"
def ci(v, lo, hi): return f"{v:.4f} [{lo:.4f}, {hi:.4f}]"
def spm(m, s): return f"{m:+.4f} ± {s:.4f}"
def sci(v, lo, hi): return f"{v:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def rf_setting(rf, model):
    r = rf[rf["model"] == model].iloc[0]
    return f"depth={r['max_depth']}, leaf={r['min_samples_leaf']}"


# ====================================================================== (a) main result tables: A and C
def table_a_main():
    lr, rf = rd("r1_lr_cv.csv"), rd("rf_cv.csv")
    A, C = [], []
    for mt, df in [("LR", lr), ("RF", rf)]:
        for fs in FEATS:
            setting = "StandardScaler+LR" if mt == "LR" else rf_setting(rf, fs)
            a = df[(df["model"] == fs) & (df["eval"] == "A")].set_index("metric")
            row = dict(model_type=mt, features=fs, setting=setting, n_rows=int(a.at["roc_auc", "n_rows"]),
                       n_students=int(a.at["roc_auc", "n_students"]))
            for m in ["roc_auc", "pr_auc", "f1", "accuracy"]:
                row[f"{m}_mean"], row[f"{m}_sd"] = a.at[m, "value"], a.at[m, "std"]
            row["acc_baseline_all_correct"] = a.at["acc_baseline_all_correct", "value"]
            for m in ["roc_auc", "pr_auc", "f1", "accuracy"]:
                row[f"{m}_str"] = pm(row[f"{m}_mean"], row[f"{m}_sd"])
            A.append(row)
            row = dict(model_type=mt, features=fs, setting=setting)
            for g, tag in [("t=6", "t6"), ("t=11", "t11")]:
                c = df[(df["model"] == fs) & (df["eval"] == "C") & (df["group"] == g)].set_index("metric")
                row[f"{tag}_n_rows"], row[f"{tag}_n_students"] = int(c.at["roc_auc", "n_rows"]), int(c.at["roc_auc", "n_students"])
                row[f"{tag}_wrong_rate"] = c.at["wrong_rate", "value"]
                for m in ["roc_auc", "pr_auc"]:
                    row[f"{tag}_{m}"], row[f"{tag}_{m}_ci_low"], row[f"{tag}_{m}_ci_high"] = \
                        c.at[m, "value"], c.at[m, "ci_low"], c.at[m, "ci_high"]
                for m in ["roc_auc", "pr_auc"]:
                    row[f"{tag}_{m}_str"] = ci(row[f"{tag}_{m}"], row[f"{tag}_{m}_ci_low"], row[f"{tag}_{m}_ci_high"])
            C.append(row)
    return pd.DataFrame(A), pd.DataFrame(C)


# ====================================================================== (b) paired differences: A and C
def table_b_paired():
    lr, rf = rd("r1_lr_paired.csv"), rd("rf_paired.csv")
    A, C = [], []
    specs = [("LR", "main", lr, "comparison", None)]
    for an in ["own_best", "R0d_best_cfg_for_all"]:
        specs.append(("RF", an, rf[rf["analysis"] == an], "comparison", an))
    for mt, an, df, _, _ in specs:
        for comp in ["R0d - R0", "R1 - R0d"]:
            a = one(df, comparison=comp, eval="A")
            row = dict(model_type=mt, analysis=an, comparison=comp, delta_mean=a["delta_auc"], delta_sd=a["std"],
                       n_folds_better=int(a["n_folds_better"]), **{k: a[k] for k in FOLDS})
            row["delta_str"] = spm(row["delta_mean"], row["delta_sd"])
            A.append(row)
            row = dict(model_type=mt, analysis=an, comparison=comp)
            for g, tag in [("t=6", "t6"), ("t=11", "t11")]:
                c = one(df, comparison=comp, eval="C", group=g)
                row[f"{tag}_delta"], row[f"{tag}_ci_low"], row[f"{tag}_ci_high"] = c["delta_auc"], c["ci_low"], c["ci_high"]
                row[f"{tag}_delta_str"] = sci(c["delta_auc"], c["ci_low"], c["ci_high"])
            C.append(row)
    return pd.DataFrame(A), pd.DataFrame(C)


# ====================================================================== (c) ablation
def table_c_ablation():
    cv, pr = rd("ablation_lr_cv.csv"), rd("ablation_lr_paired.csv")
    rows = []
    for _, a in pr[pr["eval"] == "A"].iterrows():
        g, ref = a["model"], a["reference"]
        s = cv[(cv["model"] == g) & (cv["eval"] == "A")].set_index("metric")
        row = dict(group=g, reference=ref,
                   roc_auc_mean=s.at["roc_auc", "value"], roc_auc_sd=s.at["roc_auc", "std"],
                   pr_auc_mean=s.at["pr_auc", "value"], pr_auc_sd=s.at["pr_auc", "std"],
                   delta_auc_mean=a["delta_auc"], delta_auc_sd=a["std"], n_folds_better=int(a["n_folds_better"]),
                   **{k: a[k] for k in FOLDS})
        for tag, gg in [("t6", "t=6"), ("t11", "t=11")]:
            c = one(pr, model=g, reference=ref, eval="C", group=gg)
            row[f"{tag}_delta"], row[f"{tag}_ci_low"], row[f"{tag}_ci_high"] = c["delta_auc"], c["ci_low"], c["ci_high"]
        row["roc_auc_str"], row["pr_auc_str"] = pm(row["roc_auc_mean"], row["roc_auc_sd"]), pm(row["pr_auc_mean"], row["pr_auc_sd"])
        row["delta_auc_str"] = spm(row["delta_auc_mean"], row["delta_auc_sd"])
        row["t6_delta_str"] = sci(row["t6_delta"], row["t6_ci_low"], row["t6_ci_high"])
        row["t11_delta_str"] = sci(row["t11_delta"], row["t11_ci_low"], row["t11_ci_high"])
        rows.append(row)
    return pd.DataFrame(rows)


# ====================================================================== (d) position buckets B
def table_d_position():
    out = {}
    for mt, name in [("LR", "r1_lr_cv.csv"), ("RF", "rf_cv.csv")]:
        df = rd(name)
        df = df[df["eval"] == "B"]
        rows = []
        for g in ["t=1", "t=2-4", "t=5-10", "t=11+"]:
            row = dict(bucket=g)
            n = {one(df, model=fs, group=g, metric="roc_auc")["n_rows"] for fs in FEATS}
            w = {one(df, model=fs, group=g, metric="wrong_rate")["value"] for fs in FEATS}
            assert len(n) == 1 and len(w) == 1                         # the three sets have the same number of rows and wrong rate
            row["n_rows"], row["wrong_rate"] = int(n.pop()), w.pop()
            for m in ["roc_auc", "pr_auc"]:
                for fs in FEATS:
                    row[f"{m}_{fs}"] = one(df, model=fs, group=g, metric=m)["value"]
            for m in ["roc_auc", "pr_auc"]:
                for fs in FEATS:
                    row[f"{m}_{fs}_str"] = f4(row[f"{m}_{fs}"])
            if mt == "RF":
                for fs in FEATS:
                    row[f"setting_{fs}"] = rf_setting(rd("rf_cv.csv"), fs)
            rows.append(row)
        out[mt] = pd.DataFrame(rows)
    return out


# ====================================================================== (e) cross-school side by side
def table_e_cross_school():
    lr, rf = rd("r1_lr_paired.csv"), rd("rf_paired.csv")
    rf = rf[rf["analysis"] == "own_best"]
    xp, vs, sm = rd("xschool_paired.csv"), rd("xschool_r0_vs_student_split.csv"), rd("xschool_r0_a_summary.csv")
    rows = []

    def add(comp, mt, split, delta, sd, better, folds, weighted=np.nan):
        row = dict(comparison=comp, model_type=mt, split=split, delta_mean=delta, delta_sd=sd,
                   n_folds_better=int(better), weighted_mean=weighted, **dict(zip(FOLDS, folds)))
        row["delta_str"] = spm(delta, sd)
        rows.append(row)
    for comp in ["R0d - R0", "R1 - R0d"]:
        for mt, src in [("LR", lr), ("RF", rf)]:
            a = one(src, comparison=comp, eval="A")
            add(comp, mt, "student_split", a["delta_auc"], a["std"], a["n_folds_better"], [a[k] for k in FOLDS])
            if comp == "R1 - R0d":
                x = one(xp, model_type=mt, comparison=comp, eval="A")
                add(comp, mt, "school_group", x["delta"], x["std"], x["n_folds_better"], [x[k] for k in FOLDS], x["weighted_mean"])
            elif mt == "LR":                                              # the school-group split of R0d - R0 exists only for LR
                v = vs[vs["split"] == "school-group split (this experiment)"].iloc[0]
                w = one(sm, item="R0d − R0 ROC-AUC (unweighted mean)")["weighted_mean"]
                add(comp, mt, "school_group", v["diff_mean"], v["diff_std"], v["n_folds_better"],
                    [v[f"diff_fold{k}"] for k in range(5)], w)
    df = pd.DataFrame(rows)                                            # rows were added in the order comparison x model x grouping
    return df.reset_index(drop=True)


# ====================================================================== (f) RF grid
def table_f_rf_grid():
    """One table each for R0 / R0d / R1 (source 02_analysis/rf_grid_auc.csv). The grids of R1r and R0d_rel are in 03_process and not included."""
    df = rd("rf_grid_auc.csv")
    out = {}
    for fs in FEATS:
        g = df[df["features"] == fs]
        rows = []
        for depth in ["8", "16", "None"]:
            row = dict(max_depth=depth)
            for leaf in [5, 20, 50]:
                r = one(g, max_depth=depth, min_samples_leaf=leaf)
                row[f"leaf{leaf}_mean"], row[f"leaf{leaf}_sd"] = r["roc_auc_mean"], r["roc_auc_std"]
                row[f"leaf{leaf}_is_best"] = bool(r["is_best"])
            for leaf in [5, 20, 50]:
                row[f"leaf{leaf}_str"] = pm(row[f"leaf{leaf}_mean"], row[f"leaf{leaf}_sd"]) + (" *" if row[f"leaf{leaf}_is_best"] else "")
            rows.append(row)
        out[fs] = pd.DataFrame(rows)
    return out


# ====================================================================== (g) absolute AUC of each fold (information ladder figure)
def table_g_fold_auc():
    lrf, grid = pd.read_csv(R2 + "r1_lr_folds.csv"), rd("rf_grid_auc.csv")
    rows = []
    for mt in ["LR", "RF"]:
        for fs in FEATS:
            if mt == "LR":
                g = lrf[lrf["model"] == fs].sort_values("fold")
                roc, prv, setting = g["roc_auc"].to_numpy(), g["pr_auc"].to_numpy(), "StandardScaler+LR"
            else:
                b = one(grid[grid["features"] == fs], is_best=True)
                roc, prv, setting = np.array([b[k] for k in FOLDS]), np.full(5, np.nan), f"depth={b['max_depth']}, leaf={b['min_samples_leaf']}"
            row = dict(model_type=mt, features=fs, setting=setting,
                       **{f"roc_{k}": v for k, v in zip(FOLDS, roc)}, **{f"pr_{k}": v for k, v in zip(FOLDS, prv)})
            rows.append(row)
    return pd.DataFrame(rows)


# ====================================================================== (h) error analysis: performance by segment
def na(x, fn):
    return "n/a" if pd.isna(x) else fn(x)


def table_h_error_segments():
    seg = rd("error_segments.csv")
    out = {}
    for mt in ["LR", "RF"]:
        d = seg[seg["model_type"] == mt]
        rows = []
        for stype, name in d[["segment_type", "segment"]].drop_duplicates().itertuples(index=False):
            sub = d[(d["segment_type"] == stype) & (d["segment"] == name)]
            g = lambda model, metric: one(sub, model=model, metric=metric)
            base = g("R0d", "roc_auc")
            dl = g("R1 - R0d", "delta_roc_auc")
            row = dict(segment_type=stype, segment=name, n_rows=int(base["n_rows"]), n_students=int(base["n_students"]), wrong_rate=base["wrong_rate"],
                       roc_auc_R0d=base["value"], roc_auc_R1=g("R1", "roc_auc")["value"],
                       pr_auc_R0d=g("R0d", "pr_auc")["value"], pr_auc_R1=g("R1", "pr_auc")["value"],
                       delta_roc_auc=dl["value"], delta_ci_low=dl["ci_low"], delta_ci_high=dl["ci_high"],
                       note=base["note"] if isinstance(base["note"], str) else np.nan)      # leave empty when there is no note (read back from csv as a missing value)
            for c in ["roc_auc_R0d", "roc_auc_R1", "pr_auc_R0d", "pr_auc_R1"]:
                row[f"{c}_str"] = na(row[c], f4)
            row["delta_str"] = "n/a" if pd.isna(dl["value"]) or pd.isna(dl["ci_low"]) else sci(dl["value"], dl["ci_low"], dl["ci_high"])
            rows.append(row)
        out[mt] = pd.DataFrame(rows)
    return out


# ====================================================================== (i) error analysis: confusion matrix and slip / guess
def table_i_error_confusion():
    c = rd("error_confusion.csv")
    rows = []
    for (mt, fs), g in c.groupby(["model_type", "model"], sort=False):
        v = lambda m: one(g, metric=m)
        slip, guess = v("slip (pred correct, actual wrong)"), v("guess (pred wrong, actual correct)")
        row = dict(model_type=mt, model=fs, TP=int(v("TP")["count"]), FP=int(v("FP")["count"]), FN=int(v("FN")["count"]), TN=int(v("TN")["count"]),
                   slip_count=int(slip["count"]), slip_share_of_all_rows=slip["share_of_all_rows"], slip_share_of_actual_wrong=slip["share_within_actual_class"],
                   guess_count=int(guess["count"]), guess_share_of_all_rows=guess["share_of_all_rows"], guess_share_of_actual_correct=guess["share_within_actual_class"])
        row["slip_str"] = f"{row['slip_share_of_all_rows']:.4f} of all rows ({row['slip_share_of_actual_wrong']:.4f} of actual wrong)"
        row["guess_str"] = f"{row['guess_share_of_all_rows']:.4f} of all rows ({row['guess_share_of_actual_correct']:.4f} of actual correct)"
        rows.append(row)
    return pd.DataFrame(rows)


# ====================================================================== (j) error analysis: calibration
def table_j_calibration():
    cal, ece = rd("error_calibration.csv"), rd("error_calibration_ece.csv")
    out = {}
    for mt in ["LR", "RF"]:
        d = cal[cal["model_type"] == mt]
        rows = []
        for b in sorted(d["bin"].unique()):
            row = dict(bin=int(b))
            first = one(d[d["model"] == "R0d"], bin=b)
            row["bin_low"], row["bin_high"] = first["bin_low"], first["bin_high"]
            for fs in ["R0d", "R1"]:
                r = one(d[d["model"] == fs], bin=b)
                row[f"n_rows_{fs}"], row[f"mean_pred_{fs}"], row[f"obs_correct_rate_{fs}"] = int(r["n_rows"]), r["mean_pred"], r["obs_correct_rate"]
            for fs in ["R0d", "R1"]:
                row[f"calibration_{fs}_str"] = "n/a" if row[f"n_rows_{fs}"] == 0 else f"{row[f'mean_pred_{fs}']:.4f} predicted vs {row[f'obs_correct_rate_{fs}']:.4f} observed"
            rows.append(row)
        out[mt] = pd.DataFrame(rows)
    e = ece.copy()
    e["ece_str"] = e["ece"].map(f4)
    out["ece"] = e[["model_type", "model", "ece", "n_rows", "ece_str"]]
    return out


# ====================================================================== (k) error analysis: high-confidence errors
def table_k_high_confidence():
    g, f = rd("error_high_conf_groups.csv"), rd("error_high_conf_features.csv")
    rows = []
    for _, r in g.iterrows():
        sub = f[(f["model_type"] == r["model_type"]) & (f["model"] == r["model"]) & (f["group"] == r["group"])]
        row = dict(model_type=r["model_type"], model=r["model"], group=r["group"], n_rows=int(r["n_rows"]), share_of_all_rows=r["share_of_all_rows"],
                   region_rows=int(r["region_rows"]), share_of_region=r["share_of_region"])
        for feat in ["position", "item_diff", "hint_rate", "last_correct", "log1p_c", "log1p_w", "has_history"]:
            x = one(sub, feature=feat)
            row[f"group_mean_{feat}"], row[f"all_rows_mean_{feat}"] = x["group_mean"], x["all_rows_mean"]
        row["share_str"] = f"{row['share_of_all_rows']:.4f} of all rows ({row['share_of_region']:.4f} of region)"
        for feat in ["position", "item_diff", "hint_rate", "last_correct", "log1p_c", "log1p_w", "has_history"]:
            row[f"{feat}_str"] = f"{row[f'group_mean_{feat}']:.4f} vs {row[f'all_rows_mean_{feat}']:.4f}"
        rows.append(row)
    return pd.DataFrame(rows)


# ====================================================================== build all tables
def build_all():
    a_A, a_C = table_a_main()
    b_A, b_C = table_b_paired()
    d = table_d_position()
    f = table_f_rf_grid()
    T = {
        "a_main_A": (a_A, ["r1_lr_cv.csv", "rf_cv.csv"], "Main result table (A): ROC-AUC, PR-AUC, F1, Accuracy of LR / RF x R0 / R0d / R1", "4. Main result table"),
        "a_main_C": (a_C, ["r1_lr_cv.csv", "rf_cv.csv"], "Main result table (C): ROC-AUC, PR-AUC and 95% CI at t=6, t=11", "4. Main result table"),
        "b_paired_A": (b_A, ["r1_lr_paired.csv", "rf_paired.csv"], "Paired differences (A): R0d-R0, R1-R0d; mean, standard deviation, per-fold differences, number of folds better", "1. Information ladder figure (increments); 4. Main result table"),
        "b_paired_C": (b_C, ["r1_lr_paired.csv", "rf_paired.csv"], "Paired differences (C): delta-AUC and 95% CI at t=6, t=11", "1. Information ladder figure (increments); 4. Main result table"),
        "c_ablation": (table_c_ablation(), ["ablation_lr_cv.csv", "ablation_lr_paired.csv"], "LR ablation: one row per set (against one reference set); AUC and delta-AUC of A, number of folds better, per-fold differences, and delta-AUC and CI of C at t=6 / t=11", "2. Marginal contribution of the behavior-feature groups"),
        "d_position_bins_LR": (d["LR"], ["r1_lr_cv.csv"], "Position buckets B (LR): buckets as rows, ROC-AUC and PR-AUC of R0 / R0d / R1 as columns", "5. Position-bucket B table"),
        "d_position_bins_RF": (d["RF"], ["rf_cv.csv"], "Position buckets B (RF, best setting of each set)", "5. Position-bucket B table"),
        "e_cross_school": (table_e_cross_school(), ["r1_lr_paired.csv", "rf_paired.csv", "xschool_paired.csv", "xschool_r0_vs_student_split.csv", "xschool_r0_a_summary.csv"],
                           "Cross-school: R0d-R0 and R1-R0d (LR, RF) under the student split and the school-group split side by side, per-fold differences", "3. Cross-school figure"),
        "g_fold_auc": (table_g_fold_auc(), ["r1_lr_folds.csv", "rf_grid_auc.csv"], "Absolute AUC of each fold: LR and RF (best setting) x R0 / R0d / R1", "1. Information ladder figure (per-fold values)"),
    }
    for fs, df in f.items():
        T[f"f_rf_grid_{fs}"] = (df, ["rf_grid_auc.csv"], f"RF grid ({fs}): A ROC-AUC with max_depth (rows) x min_samples_leaf (columns), * = best", "(supplement; no corresponding candidate)")
    # Error analysis (source: 02_analysis/error_*.csv)
    h = table_h_error_segments()
    for mt in ["LR", "RF"]:
        T[f"h_error_segments_{mt}"] = (h[mt], ["error_segments.csv"], f"Error analysis - performance by segment ({mt}): position / skill / item_diff tertiles / hint history, AUC of R0d and R1, delta-AUC of R1-R0d and 95% CI", "8. Error analysis")
    T["i_error_confusion"] = (table_i_error_confusion(), ["error_confusion.csv"], "Error analysis - confusion matrix and slip / guess (5 folds merged; wrong answer = positive class)", "8. Error analysis")
    j = table_j_calibration()
    for mt in ["LR", "RF"]:
        T[f"j_calibration_{mt}"] = (j[mt], ["error_calibration.csv"], f"Error analysis - calibration ({mt}): 10 equal-width bins, rows, mean predicted probability and observed correct rate of R0d and R1", "8. Error analysis")
    T["j_calibration_ece"] = (j["ece"], ["error_calibration_ece.csv"], "Error analysis - ECE (R0d, R1 x LR, RF)", "8. Error analysis")
    T["k_high_confidence"] = (table_k_high_confidence(), ["error_high_conf_groups.csv", "error_high_conf_features.csv"], "Error analysis - number of rows, share and feature means of the two high-confidence error groups (vs all rows)", "8. Error analysis")
    return {k: dict(df=v[0], sources=v[1], desc=v[2], candidate=v[3]) for k, v in T.items()}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    tables = build_all()
    for name, t in tables.items():
        t["df"].to_csv(OUT + name + ".csv", index=False)
        print(f"{name:24s} {len(t['df']):3d} rows x {t['df'].shape[1]:2d} columns   sources: {', '.join(t['sources'])}")
    print(f"\nsaved {len(tables)} tables to {OUT}")


if __name__ == "__main__":
    main()
