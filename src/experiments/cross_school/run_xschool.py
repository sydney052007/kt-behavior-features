"""Cross-school 5-fold: R0d vs R1, LR and RF (rules in the "Protocol" section of README.md, registered before running, not changed because of results).

    python3 src/experiments/cross_school/make_xschool_groups.py      # step 0: grouping (only needed once)
    python3 src/experiments/cross_school/run_xschool.py > results/03_process/xschool_run.log 2>&1
Models (fixed, no search): LR = StandardScaler + LogisticRegression(C=np.inf);
RF = 300 trees, sqrt, seed 42, n_jobs=-1; R0d uses max_depth=8, min_samples_leaf=5; R1 uses max_depth=None, min_samples_leaf=50.
Evaluation: A (each fold), B position buckets, C fixed cut points t=6 / 11 (the cluster bootstrap of C uses the "group" as the unit).

Outputs (results/0*/xschool_*.csv, aggregate numbers only, no user_id or school_id):
    xschool_cv.csv  xschool_a_folds.csv  xschool_paired.csv  xschool_fold0.csv  xschool_unseen_problems.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # src/
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from cv import run_cv  # noqa: E402
from evaluate import eval_a, eval_b, eval_c, paired_delta_c, per_fold_metric, to_wrong  # noqa: E402
from features_r1 import R0D_FEATURES, R1_FEATURES  # noqa: E402
from run_r1_lr import make_model as make_lr  # noqa: E402
from run_rf import make_rf  # noqa: E402
from xschool import load_xschool_frame, make_fold_features_xschool  # noqa: E402

FOLD_COLS = [f"fold{k}" for k in range(5)]
FEATURES = {"R0d": R0D_FEATURES, "R1": R1_FEATURES}
RF_SETTING = {"R0d": (8, 5), "R1": (None, 50)}          # (max_depth, min_samples_leaf); no new search


def caching_builder():
    """The features of the same fold are computed only once (the validation fold number is the key) and shared by the four models."""
    cache = {}

    def build(train, val):
        key = tuple(sorted(val["fold"].unique()))
        if key not in cache:
            cache[key] = make_fold_features_xschool(train, val)
        return cache[key]
    return build


def fold_table(res):
    """The A metrics of each fold (the threshold is res.thresholds chosen from the training rows of that fold)."""
    rows = []
    for f, g in res.oof.groupby("fold"):
        y, score = to_wrong(g["correct"], g["p_correct"])
        pred = (score >= res.thresholds[f]).astype(int)
        rows.append(dict(fold=f, n_rows=len(g), roc_auc=per_fold_metric(g)[f],
                         pr_auc=per_fold_metric(g, "pr_auc")[f], f1=f1_score(y, pred, zero_division=0),
                         accuracy=accuracy_score(y, pred), threshold=res.thresholds[f]))
    return pd.DataFrame(rows)


def by_cluster(oof):
    """The bootstrap of C uses the "group" as the unit: replace the user_id column with the group (the resampling unit of evaluate is this column)."""
    return oof.assign(user_id=oof["grp"])


def pair_rows(model_type, new, ref, new_oof, ref_oof, weights):
    d = per_fold_metric(new_oof) - per_fold_metric(ref_oof)
    base = dict(model_type=model_type, comparison=f"{new} - {ref}")
    rows = [dict(base, eval="A", group="all_rows", delta=d.mean(), std=d.std(ddof=1), n_folds_better=int((d > 0).sum()),
                 weighted_mean=float(np.average(d.to_numpy(), weights=weights.loc[d.index].to_numpy())),
                 **{f"fold{f}": d[f] for f in d.index})]
    for _, r in paired_delta_c(by_cluster(ref_oof), by_cluster(new_oof)).iterrows():
        rows.append(dict(base, eval="C", group=r["group"], delta=r["delta_auc"], ci_low=r["ci_low"], ci_high=r["ci_high"]))
    return rows


def main() -> None:
    t0 = time.time()
    tv = load_xschool_frame()                                    # trainval only; fold = cross-school fold
    assert (tv["role"] == "trainval").all() and len(tv) == 30516
    print(f"[xschool] trainval {len(tv):,} rows; {tv['grp'].nunique()} groups; rows per cross-school fold "
          f"{tv.groupby('fold').size().tolist()}", flush=True)
    builder = caching_builder()
    grp_of = tv.set_index("order_id")["grp"]

    runs = {}
    for mt in ["LR", "RF"]:
        for name, feats in FEATURES.items():
            maker = make_lr if mt == "LR" else make_rf(*RF_SETTING[name])
            res = run_cv(tv, feats, maker, feature_builder=builder)
            res = res._replace(models=None, oof=res.oof.assign(grp=res.oof["order_id"].map(grp_of).to_numpy()))
            runs[(mt, name)] = res
            a = per_fold_metric(res.oof)
            print(f"[run] {mt} {name:4s} A ROC-AUC {a.mean():.4f} ± {a.std(ddof=1):.4f}   (cumulative {time.time() - t0:.0f}s)", flush=True)

    # ---- A / B / C
    cv_rows, fold_rows = [], []
    for (mt, name), res in runs.items():
        meta = dict(model_type=mt, features=name,
                    setting="StandardScaler+LR" if mt == "LR" else f"depth={RF_SETTING[name][0]}, leaf={RF_SETTING[name][1]}")
        for r in eval_a(res.oof, res.thresholds) + eval_b(res.oof):
            cv_rows.append(dict(meta, **r))
        for r in eval_c(by_cluster(res.oof)):                    # CI: resample by group
            r = dict(r)
            r["n_clusters"] = r.pop("n_students")
            cut = int(r["group"].split("=")[1])
            r["n_students"] = res.oof.loc[res.oof["t"] == cut, "user_id"].nunique()
            cv_rows.append(dict(meta, **r))
        ft = fold_table(res)
        for _, r in ft.iterrows():
            fold_rows.append(dict(meta, **r.to_dict()))
    cv = pd.DataFrame(cv_rows)
    cv.to_csv("results/02_analysis/xschool_cv.csv", index=False)
    folds = pd.DataFrame(fold_rows)
    folds.to_csv("results/02_analysis/xschool_a_folds.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n=== A all rows (mean +/- standard deviation over the 5 folds) ===")
    a_tab = cv[cv["eval"] == "A"]
    for (mt, name) in runs:
        t = a_tab[(a_tab.model_type == mt) & (a_tab.features == name)].set_index("metric")
        print(f"  {mt} {name:4s} " + "   ".join(f"{m} {t.at[m, 'value']:.4f} ± {t.at[m, 'std']:.4f}"
                                                for m in ["roc_auc", "pr_auc", "f1", "accuracy"]) +
              f"   (baseline Accuracy {t.at['acc_baseline_all_correct', 'value']:.3f})")
    print("\n=== A ROC-AUC / PR-AUC of each fold ===")
    pv = folds.pivot_table(index="fold", columns=["model_type", "features"], values=["roc_auc", "pr_auc"])
    pv.insert(0, "rows", folds[(folds.model_type == "LR") & (folds.features == "R0d")].set_index("fold")["n_rows"])
    print(pv.round(4).to_string())
    print("\n=== B position buckets (merged OOF; ROC-AUC) ===")
    b = cv[(cv["eval"] == "B") & (cv.metric == "roc_auc")].pivot_table(index="group", columns=["model_type", "features"], values="value", sort=False)
    print(b.round(4).to_string())
    print("\n=== C fixed cut points (95% CI, cluster bootstrap with the group as the unit) ===")
    c = cv[(cv["eval"] == "C") & cv.metric.isin(["roc_auc", "pr_auc"])]
    for g in c["group"].unique():
        n = c[(c.group == g)].iloc[0]
        print(f"  {g} (sequences {int(n.n_rows)}, students {int(n.n_students)}, groups {int(n.n_clusters)})")
        for m in ["roc_auc", "pr_auc"]:
            print(f"    {m:8s}" + "   ".join(
                f"{mt} {nm}: {r['value']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]"
                for (mt, nm) in runs for r in [c[(c.group == g) & (c.model_type == mt) & (c.features == nm) & (c.metric == m)].iloc[0]]))

    # ---- paired comparison R1 - R0d
    weights = folds[(folds.model_type == "LR") & (folds.features == "R0d")].set_index("fold")["n_rows"].astype(float)
    paired = []
    for mt in ["LR", "RF"]:
        paired += pair_rows(mt, "R1", "R0d", runs[(mt, "R1")].oof, runs[(mt, "R0d")].oof, weights)
    paired = pd.DataFrame(paired)
    paired.to_csv("results/02_analysis/xschool_paired.csv", index=False)
    print("\n=== paired difference R1 - R0d (delta-AUC) ===")
    for _, r in paired[paired["eval"] == "A"].iterrows():
        print(f"  {r.model_type} A per fold [" + ", ".join(f"{r[f]:+.4f}" for f in FOLD_COLS) +
              f"]  unweighted mean {r.delta:+.4f}  std {r['std']:.4f}  better {int(r.n_folds_better)}/5  row-weighted mean {r.weighted_mean:+.4f}")
    for _, r in paired[paired["eval"] == "C"].iterrows():
        print(f"  {r.model_type} C {r.group:5s} {r.delta:+.4f}  [{r.ci_low:+.4f}, {r.ci_high:+.4f}]")

    # ---- the fold containing the largest group
    big_fold = int(pd.read_csv("results/01_preprocessing/xschool_folds.csv").query("contains_largest_group").iloc[0]["fold"])
    f0 = []
    for mt in ["LR", "RF"]:
        r0 = folds[(folds.model_type == mt) & (folds.features == "R0d") & (folds.fold == big_fold)].iloc[0]
        r1 = folds[(folds.model_type == mt) & (folds.features == "R1") & (folds.fold == big_fold)].iloc[0]
        f0.append(dict(model_type=mt, fold=big_fold, n_rows=int(r0.n_rows), roc_auc_R0d=r0.roc_auc, roc_auc_R1=r1.roc_auc,
                       delta_roc_auc=r1.roc_auc - r0.roc_auc, pr_auc_R0d=r0.pr_auc, pr_auc_R1=r1.pr_auc,
                       delta_pr_auc=r1.pr_auc - r0.pr_auc))
    f0 = pd.DataFrame(f0)
    f0.to_csv("results/02_analysis/xschool_fold0.csv", index=False)
    print(f"\n=== the fold containing the largest group (fold {big_fold}) ===")
    print(f0.round(4).to_string(index=False))

    # ---- share of problem_id in the validation rows that did not appear in the training set (cross-school vs the original student split)
    rows = []
    for k in range(5):
        row = dict(fold=k)
        for tag, col in [("xschool", "fold"), ("student_split", "student_fold")]:
            tr, va = tv[tv[col] != k], tv[tv[col] == k]
            unseen = ~va["problem_id"].isin(set(tr["problem_id"]))
            row[f"{tag}_val_rows"], row[f"{tag}_unseen_rows"], row[f"{tag}_unseen_frac"] = len(va), int(unseen.sum()), unseen.mean()
        rows.append(row)
    un = pd.DataFrame(rows)
    un.to_csv("results/01_preprocessing/xschool_unseen_problems.csv", index=False)
    print("\n=== share of the problem_id of the validation rows that did not appear in the training set ===")
    print(un[["fold", "xschool_val_rows", "xschool_unseen_rows", "xschool_unseen_frac",
              "student_split_val_rows", "student_split_unseen_rows", "student_split_unseen_frac"]].round(4).to_string(index=False))
    print(f"\n[xschool] done, {(time.time() - t0) / 60:.1f} minutes in total; saved results/0*/xschool_*.csv", flush=True)


if __name__ == "__main__":
    main()
