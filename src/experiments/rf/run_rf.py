"""RandomForest: R0 / R0d / R1 x 9 hyperparameter settings (W3-B). The features stay the same; only the model changes.

    python3 src/experiments/rf/run_rf.py > results/03_process/rf_run.log 2>&1
Model: RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=42, n_jobs=-1), no scaling.
Grid (fixed in advance): max_depth in {8, 16, None} x min_samples_leaf in {5, 20, 50}, 9 settings, each run for every feature set.
The selection criterion looks only at the 5-fold mean A ROC-AUC; no setting is adjusted afterwards because of results.

Outputs (aggregate numbers only, in subfolders of results/; see results/INDEX.md for the index):
    rf_grid_auc.csv          A ROC-AUC of 3 feature sets x 9 settings (with each fold, best marked)
    rf_cv.csv                A / B / C of the best setting of each set (long format)
    rf_paired.csv            paired differences (own best settings; plus the robustness check "R0d's best setting applied to all")
    rf_vs_lr.csv             RF and LR side by side
    rf_perm_importance.csv   permutation importance of the best R1 setting (diagnostic, not used for selection)
"""
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # src/
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from cv import run_cv  # noqa: E402
from evaluate import evaluate, paired_delta_c, per_fold_auc  # noqa: E402
from features import R0_FEATURES  # noqa: E402
from features_r1 import R0D_FEATURES, R1_FEATURES, load_r1_frame  # noqa: E402
from run_ablation_lr import caching_builder  # noqa: E402  (the features of the same fold are computed only once)

FEATURE_SETS = {"R0": R0_FEATURES, "R0d": R0D_FEATURES, "R1": R1_FEATURES}
GRID = list(itertools.product([8, 16, None], [5, 20, 50]))       # (max_depth, min_samples_leaf)
RF_SEED = 42
PERM_REPEATS = 5
# feature groups of the permutation importance (the columns of a group are shuffled together)
PERM_GROUPS = {
    "item_diff": ["item_diff"],
    "last_correct": ["last_correct"],
    "hint": ["hint_rate", "last_hint"],
    "time": ["mean_log_time", "last_log_time"],
    "att": ["mean_log_att", "last_log_att"],
    "scaffold": ["scaffold_rate"],
}
LR_CV, LR_PAIRED = "results/02_analysis/r1_lr_cv.csv", "results/02_analysis/r1_lr_paired.csv"
FOLD_COLS = [f"fold{k}" for k in range(5)]


def make_rf(max_depth, min_samples_leaf):
    """Return a "model function without parameters" for run_cv (every fold needs a fresh model)."""
    def make():
        return RandomForestClassifier(n_estimators=300, max_features="sqrt", max_depth=max_depth,
                                      min_samples_leaf=min_samples_leaf, random_state=RF_SEED, n_jobs=-1)
    return make


def cfg_name(cfg):
    return f"depth={cfg[0]}, leaf={cfg[1]}"


def run_grid(tv, builder):
    """3 feature sets x 9 settings; returns {(feature set, cfg): CVResult (the model is not kept, to save memory)}."""
    results, t0 = {}, time.time()
    for name, feats in FEATURE_SETS.items():
        for cfg in GRID:
            res = run_cv(tv, feats, make_rf(*cfg), feature_builder=builder)
            results[(name, cfg)] = res._replace(models=None)
            auc = per_fold_auc(res.oof)
            print(f"[grid] {name:4s} {cfg_name(cfg):22s} A ROC-AUC {auc.mean():.4f} ± {auc.std(ddof=1):.4f}"
                  f"   (cumulative {time.time() - t0:.0f}s)", flush=True)
    return results


def grid_table(results):
    rows = []
    for (name, cfg), res in results.items():
        auc = per_fold_auc(res.oof)
        rows.append(dict(features=name, max_depth=str(cfg[0]), min_samples_leaf=cfg[1], roc_auc_mean=auc.mean(),
                         roc_auc_std=auc.std(ddof=1), **{f"fold{f}": auc[f] for f in auc.index}))
    t = pd.DataFrame(rows)
    # Best setting of each feature set = the one with the highest mean A ROC-AUC
    t["is_best"] = t.groupby("features")["roc_auc_mean"].transform("max") == t["roc_auc_mean"]
    return t


def best_cfgs(results):
    out = {}
    for name in FEATURE_SETS:
        scores = {cfg: per_fold_auc(results[(name, cfg)].oof).mean() for cfg in GRID}
        out[name] = max(GRID, key=lambda c: scores[c])        # on ties take the earlier one in the grid
    return out


def paired_rows(analysis, new, ref, res_new, res_ref):
    """Per-fold differences of A + paired cluster bootstrap of C (t=6, t=11)."""
    d = per_fold_auc(res_new.oof) - per_fold_auc(res_ref.oof)
    rows = [dict(analysis=analysis, comparison=f"{new} - {ref}", eval="A", group="all_rows", delta_auc=d.mean(),
                 std=d.std(ddof=1), n_folds_better=int((d > 0).sum()), **{f"fold{f}": d[f] for f in d.index})]
    for _, r in paired_delta_c(res_ref.oof, res_new.oof).iterrows():
        rows.append(dict(analysis=analysis, comparison=f"{new} - {ref}", eval="C", group=r["group"],
                         delta_auc=r["delta_auc"], ci_low=r["ci_low"], ci_high=r["ci_high"]))
    return rows


def permutation_importance(tv, builder, cfg):
    """Best R1 setting: for the validation rows of each fold, the drop in AUC after one group of features is shuffled together (row order kept in sync)."""
    res = run_cv(tv, R1_FEATURES, make_rf(*cfg), feature_builder=builder)    # rerun once to get the model of each fold
    rows = {g: [] for g in PERM_GROUPS}
    for f in range(5):
        train, val = tv[tv["fold"] != f], tv[tv["fold"] == f]
        _, val_x, _ = builder(train, val)                      # cache: the same validation features as in the CV
        X, y = val_x[R1_FEATURES].reset_index(drop=True), val["correct"].to_numpy()
        model = res.models[f]
        col = list(model.classes_).index(1)
        base = roc_auc_score(y, model.predict_proba(X)[:, col])
        rng = np.random.default_rng(RF_SEED + f)
        for g, cols in PERM_GROUPS.items():
            drops = []
            for _ in range(PERM_REPEATS):
                Xp = X.copy()
                Xp[cols] = X[cols].to_numpy()[rng.permutation(len(X))]       # the columns of the same group use the same row permutation
                drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, col]))
            rows[g].append(float(np.mean(drops)))
    out = pd.DataFrame(rows).T
    out.columns = FOLD_COLS
    out.insert(0, "mean", out[FOLD_COLS].mean(axis=1))
    out.insert(1, "std", out[FOLD_COLS].std(axis=1, ddof=1))
    out.index.name = "group"
    return out.reset_index(), res


def main() -> None:
    t0 = time.time()
    df = load_r1_frame()
    n_test = int((df["role"] == "test").sum())
    tv = df[df["role"] == "trainval"].reset_index(drop=True)          # explicitly drop the test rows
    assert (tv["role"] == "trainval").all() and tv["fold"].between(0, 4).all()
    assert len(GRID) == 9 and len(set(GRID)) == 9
    print(f"[rf] dropped {n_test:,} test rows; using {len(tv):,} trainval rows; grid {len(GRID)} settings x {len(FEATURE_SETS)} feature sets", flush=True)

    builder = caching_builder()
    results = run_grid(tv, builder)

    # ---- 2. Full grid + best settings
    grid = grid_table(results)
    grid.to_csv("results/02_analysis/rf_grid_auc.csv", index=False)
    best = best_cfgs(results)
    print("\n=== 3 feature sets x 9 hyperparameter settings: mean A ROC-AUC (* = best of the set) ===")
    pivot = grid.assign(cfg=lambda d: "depth=" + d.max_depth + ", leaf=" + d.min_samples_leaf.astype(str))
    for name in FEATURE_SETS:
        print(f"  {name}")
        for _, r in pivot[pivot.features == name].iterrows():
            print(f"    {r['cfg']:22s} {r.roc_auc_mean:.4f} ± {r.roc_auc_std:.4f}{'  *' if r.is_best else ''}")
    print("  best setting:" + "; ".join(f"{n}: {cfg_name(c)}" for n, c in best.items()), flush=True)

    # ---- 3. A / B / C of the best setting of each set
    tables = []
    for name, cfg in best.items():
        t = evaluate(results[(name, cfg)].oof, results[(name, cfg)].thresholds)
        t.insert(0, "model", name)
        t.insert(1, "max_depth", str(cfg[0]))
        t.insert(2, "min_samples_leaf", cfg[1])
        tables.append(t)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv("results/02_analysis/rf_cv.csv", index=False)
    pd.set_option("display.width", 220)
    a = table[table["eval"] == "A"]
    print("\n=== A all rows (best setting of each set; mean +/- standard deviation over the 5 folds) ===")
    for m in ["roc_auc", "pr_auc", "f1", "accuracy", "acc_baseline_all_correct", "threshold"]:
        print(f"  {m:26s}" + "   ".join(
            f"{n}: {a[(a.model == n) & (a.metric == m)]['value'].iloc[0]:.4f} ± {a[(a.model == n) & (a.metric == m)]['std'].iloc[0]:.4f}"
            for n in FEATURE_SETS))
    print("\n=== B position buckets (merged OOF) ===")
    b = table[table["eval"] == "B"].pivot_table(index=["group", "metric"], columns="model", values="value", sort=False)[list(FEATURE_SETS)]
    b["n_rows"] = table[(table["eval"] == "B") & (table.model == "R0")].set_index(["group", "metric"])["n_rows"]
    print(b.round(4).to_string())
    print("\n=== C fixed cut points (95% cluster bootstrap CI) ===")
    c = table[(table["eval"] == "C") & table["metric"].isin(["roc_auc", "pr_auc"])]
    for g in c["group"].unique():
        print(f"  {g}")
        for m in ["roc_auc", "pr_auc"]:
            print(f"    {m:8s}" + "   ".join(
                f"{n}: {r['value']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]"
                for n in FEATURE_SETS for r in [c[(c.group == g) & (c.model == n) & (c.metric == m)].iloc[0]]))

    # ---- 4. Paired differences (own best settings) + 5. robustness (R0d's best setting applied to all)
    paired = []
    for new, ref in [("R0d", "R0"), ("R1", "R0d")]:
        paired += paired_rows("own_best", new, ref, results[(new, best[new])], results[(ref, best[ref])])
    cfg_d = best["R0d"]
    for new, ref in [("R0d", "R0"), ("R1", "R0d")]:
        paired += paired_rows("R0d_best_cfg_for_all", new, ref, results[(new, cfg_d)], results[(ref, cfg_d)])
    paired = pd.DataFrame(paired)
    paired.to_csv("results/02_analysis/rf_paired.csv", index=False)
    print("\n=== paired delta-AUC ===")
    for _, r in paired[paired["eval"] == "A"].iterrows():
        print(f"  [{r['analysis']}] A {r['comparison']:9s} per fold [" + ", ".join(f"{r[f]:+.4f}" for f in FOLD_COLS) +
              f"]  mean {r['delta_auc']:+.4f}  std {r['std']:.4f}  better {int(r['n_folds_better'])}/5")
    for _, r in paired[paired["eval"] == "C"].iterrows():
        print(f"  [{r['analysis']}] C {r['group']:5s} {r['comparison']:9s} {r['delta_auc']:+.4f}  [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")
    print(f"  (setting used for the robustness check = best setting of R0d: {cfg_name(cfg_d)})", flush=True)

    # ---- 6. Side by side with LR
    lr = pd.read_csv(LR_CV)
    lr = lr[lr["eval"] == "A"].set_index(["model", "metric"])
    lrp = pd.read_csv(LR_PAIRED)
    lrp = lrp[(lrp["eval"] == "A") & (lrp["comparison"] == "R1 - R0d")].iloc[0]
    side = []
    for name in ["R0d", "R1"]:
        rf_a = a[(a.model == name) & (a.metric == "roc_auc")].iloc[0]
        side.append(dict(item=f"{name} A ROC-AUC", lr_mean=lr.loc[(name, "roc_auc"), "value"], lr_std=lr.loc[(name, "roc_auc"), "std"],
                         rf_mean=rf_a["value"], rf_std=rf_a["std"], rf_setting=cfg_name(best[name])))
    rf_d = paired[(paired.analysis == "own_best") & (paired.comparison == "R1 - R0d") & (paired["eval"] == "A")].iloc[0]
    rf_d2 = paired[(paired.analysis == "R0d_best_cfg_for_all") & (paired.comparison == "R1 - R0d") & (paired["eval"] == "A")].iloc[0]
    side.append(dict(item="R1 - R0d A ΔAUC", lr_mean=lrp["delta_auc"], lr_std=lrp["std"], rf_mean=rf_d["delta_auc"],
                     rf_std=rf_d["std"], rf_setting="each one's best setting",
                     lr_folds_better=int(lrp["n_folds_better"]), rf_folds_better=int(rf_d["n_folds_better"]),
                     **{f"lr_{f}": lrp[f] for f in FOLD_COLS}, **{f"rf_{f}": rf_d[f] for f in FOLD_COLS}))
    side.append(dict(item="R1 - R0d A ΔAUC", lr_mean=lrp["delta_auc"], lr_std=lrp["std"], rf_mean=rf_d2["delta_auc"],
                     rf_std=rf_d2["std"], rf_setting=f"best setting of R0d ({cfg_name(cfg_d)})",
                     lr_folds_better=int(lrp["n_folds_better"]), rf_folds_better=int(rf_d2["n_folds_better"]),
                     **{f"lr_{f}": lrp[f] for f in FOLD_COLS}, **{f"rf_{f}": rf_d2[f] for f in FOLD_COLS}))
    side = pd.DataFrame(side)
    side.to_csv("results/02_analysis/rf_vs_lr.csv", index=False)
    print("\n=== RF and LR side by side (A) ===")
    for _, r in side.iterrows():
        print(f"  {r['item']:18s} LR {r.lr_mean:+.4f} ± {r.lr_std:.4f} | RF {r.rf_mean:+.4f} ± {r.rf_std:.4f}  ({r.rf_setting})")

    # ---- 7. permutation importance (diagnostic)
    perm, res_best = permutation_importance(tv, builder, best["R1"])
    # The rerun of the best R1 setting must be exactly equal to the result stored in the grid (reproducible)
    # (multithreaded summation with n_jobs=-1 has a floating-point error of about 1e-16, so compare to 1e-12; bit-identical is not required)
    assert np.abs(res_best.oof["p_correct"].to_numpy() - results[("R1", best["R1"])].oof["p_correct"].to_numpy()).max() < 1e-12, \
        "the rerun of the best R1 setting differs from the grid"
    perm.to_csv("results/02_analysis/rf_perm_importance.csv", index=False)
    print(f"\n=== permutation importance of the best R1 setting ({cfg_name(best['R1'])}): AUC drop (mean +/- standard deviation over the 5 folds; diagnostic) ===")
    for _, r in perm.iterrows():
        print(f"  {r['group']:13s} {r['mean']:+.4f} ± {r['std']:.4f}")

    print(f"\n[rf] done, {(time.time() - t0) / 60:.1f} minutes in total; saved results/0*/rf_*.csv", flush=True)


if __name__ == "__main__":
    main()
