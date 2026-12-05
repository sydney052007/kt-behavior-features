"""LR and RF evaluation of R1r (R1 + 4 behavior features relative to the item average) and R0d_rel (R0d + the same 4).

    python3 src/experiments/variant_r1r/run_r1r.py > results/03_process/r1r_run.log 2>&1
The features of R1r are a post-hoc variant designed after seeing the R1 results; only the following model settings and criterion were fixed in advance and
are not changed because of results (LR setting, RF grid, criterion):
  * Models: LR (StandardScaler + LogisticRegression(C=np.inf)); RF (300 trees, sqrt, seed 42, n_jobs=-1,
    grid max_depth in {8,16,None} x min_samples_leaf in {5,20,50}, 9 settings), selection looks only at the 5-fold mean A ROC-AUC.
  * The numbers of R1 and R0d reuse the existing results: LR reads data/interim/oof_cmp_*.csv; RF reruns only the best setting of each
    (R1: the best R1 entry in rf_grid_auc.csv; R0d: the best of R0d) and confirms that the per-fold AUCs equal the earlier ones.
  * Criterion: based on A of RF, the mean delta-AUC of R1r - R1 (each with its own best setting) >= +0.002 and at least 4/5 folds better
    -> "an improved version of R1"; otherwise -> "a variant without clear improvement".

Outputs (in subfolders of results/, aggregate numbers only; see results/INDEX.md for the index):
    r1r_new_features.csv  r1r_a_summary.csv  r1r_rf_grid.csv  r1r_cv.csv
    r1r_paired.csv        r1r_verdict.csv    r1r_perm_importance.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # src/
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from cv import run_cv  # noqa: E402
from evaluate import evaluate, paired_delta_c, per_fold_metric  # noqa: E402
from features_r1 import R0D_FEATURES, R1_FEATURES, load_r1_frame  # noqa: E402
from features_r1r import R0D_REL_FEATURES, R1R_FEATURES, REL_FEATURES, make_fold_features_r1r  # noqa: E402
from run_r1_lr import make_model as make_lr  # noqa: E402
from run_rf import GRID, PERM_REPEATS, RF_SEED, cfg_name, make_rf  # noqa: E402

FOLD_COLS = [f"fold{k}" for k in range(5)]
VARIANTS = {"R1r": R1R_FEATURES, "R0d_rel": R0D_REL_FEATURES}
PERM_GROUPS = {
    "item_diff": ["item_diff"], "last_correct": ["last_correct"],
    "hint": ["hint_rate", "last_hint"], "att": ["mean_log_att", "last_log_att"],
    "time": ["mean_log_time", "last_log_time"], "scaffold": ["scaffold_rate"],
    "rel_hint": ["rel_hint_mean", "rel_hint_last"], "rel_att": ["rel_att_mean", "rel_att_last"],
}
MIN_DELTA, MIN_FOLDS = 0.002, 4          # Criterion (fixed in advance)


def r1r_verdict(delta, n_folds_better) -> str:
    """Criterion (fixed in advance): mean delta-AUC >= MIN_DELTA and at least MIN_FOLDS folds better -> "an improved version of R1"."""
    ok = (delta >= MIN_DELTA) and (n_folds_better >= MIN_FOLDS)
    return "an improved version of R1" if ok else "a variant without clear improvement"


def caching_builder():
    """The features of the same fold are computed only once (the validation fold number is the key)."""
    cache = {}

    def build(train, val):
        key = tuple(sorted(val["fold"].unique()))
        if key not in cache:
            cache[key] = make_fold_features_r1r(train, val)
        return cache[key]
    return build


def pair_rows(analysis, model_type, new, ref, new_oof, ref_oof, metric="roc_auc"):
    """Per-fold differences of A + paired cluster bootstrap of C (t=6, t=11) (2000 resamples, seed 42)."""
    d = per_fold_metric(new_oof, metric) - per_fold_metric(ref_oof, metric)
    base = dict(analysis=analysis, model_type=model_type, comparison=f"{new} - {ref}", metric=metric)
    rows = [dict(base, eval="A", group="all_rows", delta=d.mean(), std=d.std(ddof=1),
                 n_folds_better=int((d > 0).sum()), **{f"fold{f}": d[f] for f in d.index})]
    for _, r in paired_delta_c(ref_oof, new_oof, metric=metric).iterrows():
        rows.append(dict(base, eval="C", group=r["group"], delta=r["delta_auc"], ci_low=r["ci_low"], ci_high=r["ci_high"]))
    return rows


def rerun_rf(tv, builder, feats, cfg):
    return run_cv(tv, feats, make_rf(*cfg), feature_builder=builder)


def main() -> None:
    t0 = time.time()
    df = load_r1_frame()
    n_test = int((df["role"] == "test").sum())
    tv = df[df["role"] == "trainval"].reset_index(drop=True)          # explicitly drop the test rows
    assert (tv["role"] == "trainval").all() and tv["fold"].between(0, 4).all()
    print(f"[r1r] dropped {n_test:,} test rows; using {len(tv):,} trainval rows", flush=True)
    builder = caching_builder()

    # ---- 1. Summary of the 4 new features (validation rows of the 5 folds merged)
    vals = [builder(tv[tv.fold != k], tv[tv.fold == k])[1] for k in range(5)]
    o = pd.concat(vals)
    nf = pd.DataFrame({"mean": o[REL_FEATURES].mean(), "std": o[REL_FEATURES].std(), "min": o[REL_FEATURES].min(),
                       "max": o[REL_FEATURES].max(), "corr_correct": o[REL_FEATURES].corrwith(o["correct"])})
    nf.index.name = "feature"
    nf.reset_index().to_csv("results/01_preprocessing/r1r_new_features.csv", index=False)
    print("\n=== 1. The 4 new features (validation rows of the 5 folds merged = trainval 30,516 rows) ===")
    print(nf.round(4).to_string(), flush=True)

    # ---- 2. LR (R1r, R0d_rel)
    lr = {}
    for name, feats in VARIANTS.items():
        lr[name] = run_cv(tv, feats, make_lr, feature_builder=builder)
    # ---- 2. RF grid (R1r, R0d_rel)
    grid_rows, rf_res = [], {}
    for name, feats in VARIANTS.items():
        for cfg in GRID:
            res = rerun_rf(tv, builder, feats, cfg)
            rf_res[(name, cfg)] = res._replace(models=None)
            auc = per_fold_metric(res.oof)
            grid_rows.append(dict(features=name, max_depth=str(cfg[0]), min_samples_leaf=cfg[1], roc_auc_mean=auc.mean(),
                                  roc_auc_std=auc.std(ddof=1), **{f"fold{f}": auc[f] for f in auc.index}))
            print(f"[grid] {name:8s} {cfg_name(cfg):22s} A ROC-AUC {auc.mean():.4f} ± {auc.std(ddof=1):.4f}"
                  f"   (cumulative {time.time() - t0:.0f}s)", flush=True)
    grid = pd.DataFrame(grid_rows)
    grid["is_best"] = grid.groupby("features")["roc_auc_mean"].transform("max") == grid["roc_auc_mean"]
    grid.to_csv("results/03_process/r1r_rf_grid.csv", index=False)
    best = {n: max(GRID, key=lambda c: per_fold_metric(rf_res[(n, c)].oof).mean()) for n in VARIANTS}

    # ---- Reference sets R1, R0d (reuse the existing results; RF reruns only each one's best setting and confirms reproducibility)
    # the max_depth column has the string "None"; pandas must not treat it as a missing value
    old_grid = pd.read_csv("results/02_analysis/rf_grid_auc.csv", dtype={"max_depth": str}, keep_default_na=False)
    ref_cfg = {}
    for n in ["R1", "R0d"]:
        r = old_grid[(old_grid.features == n) & old_grid.is_best].iloc[0]
        ref_cfg[n] = (None if r.max_depth == "None" else int(r.max_depth), int(r.min_samples_leaf))
    rf_ref = {}
    for n, feats in [("R1", R1_FEATURES), ("R0d", R0D_FEATURES)]:
        res = rerun_rf(tv, builder, feats, ref_cfg[n])
        r = old_grid[(old_grid.features == n) & old_grid.is_best].iloc[0]
        now = per_fold_metric(res.oof)
        diff = np.abs(now.to_numpy() - r[FOLD_COLS].to_numpy(float)).max()
        assert diff < 1e-9, f"{n} RF rerun differs from the earlier result (max difference {diff:.2e})"
        rf_ref[n] = res
        print(f"[reproduce] RF {n} {cfg_name(ref_cfg[n])}: max difference of per-fold AUC from the earlier result {diff:.1e}  OK", flush=True)
    lr_ref = {n: pd.read_csv(f"data/interim/oof_cmp_{n}.csv") for n in ["R1", "R0d"]}
    prev = pd.read_csv("results/02_analysis/r1_lr_cv.csv")
    for n in ["R1", "R0d"]:
        old = prev[(prev.model == n) & (prev["eval"] == "A") & (prev.metric == "roc_auc")]["value"].iloc[0]
        assert abs(per_fold_metric(lr_ref[n]).mean() - old) < 1e-9
    print("[reproduce] OOF of LR R1 / R0d equals results/02_analysis/r1_lr_cv.csv  OK", flush=True)

    # ---- 2. Summary of A + report all of A / B / C
    models = {("LR", n): (lr[n], VARIANTS[n], "StandardScaler+LR") for n in VARIANTS}
    models.update({("RF", n): (rf_res[(n, best[n])], VARIANTS[n], cfg_name(best[n])) for n in VARIANTS})
    summary, tables = [], []
    for (mt, n), (res, feats, cfg) in models.items():
        a, p = per_fold_metric(res.oof), per_fold_metric(res.oof, "pr_auc")
        summary.append(dict(model_type=mt, features=n, n_features=len(feats), setting=cfg, roc_auc_mean=a.mean(),
                            roc_auc_std=a.std(ddof=1), pr_auc_mean=p.mean(), pr_auc_std=p.std(ddof=1)))
        t = evaluate(res.oof, res.thresholds)
        t.insert(0, "model_type", mt); t.insert(1, "features", n); t.insert(2, "setting", cfg)
        tables.append(t)
    for mt, n, oof, cfg in [("LR", "R1", lr_ref["R1"], "StandardScaler+LR"), ("LR", "R0d", lr_ref["R0d"], "StandardScaler+LR"),
                            ("RF", "R1", rf_ref["R1"].oof, cfg_name(ref_cfg["R1"])), ("RF", "R0d", rf_ref["R0d"].oof, cfg_name(ref_cfg["R0d"]))]:
        oof = oof.oof if hasattr(oof, "oof") else oof
        a, p = per_fold_metric(oof), per_fold_metric(oof, "pr_auc")
        summary.append(dict(model_type=mt, features=n + " (reference)", n_features=len(R1_FEATURES if n == "R1" else R0D_FEATURES),
                            setting=cfg, roc_auc_mean=a.mean(), roc_auc_std=a.std(ddof=1), pr_auc_mean=p.mean(), pr_auc_std=p.std(ddof=1)))
    summary = pd.DataFrame(summary)
    summary.to_csv("results/02_analysis/r1r_a_summary.csv", index=False)
    pd.concat(tables, ignore_index=True).to_csv("results/02_analysis/r1r_cv.csv", index=False)
    print("\n=== 2. A ROC-AUC / PR-AUC (mean +/- standard deviation over the 5 folds; RF with each one's best setting) ===")
    for _, r in summary.iterrows():
        print(f"  {r.model_type} {r.features:10s} ROC {r.roc_auc_mean:.4f} ± {r.roc_auc_std:.4f}   "
              f"PR {r.pr_auc_mean:.4f} ± {r.pr_auc_std:.4f}   ({r.n_features} features; {r.setting})")
    print("\n  full RF grid (A ROC-AUC mean +/- standard deviation, * = best)")
    for n in VARIANTS:
        print(f"    {n}")
        for _, r in grid[grid.features == n].iterrows():
            print(f"      depth={r.max_depth}, leaf={r.min_samples_leaf:<3d} {r.roc_auc_mean:.4f} ± {r.roc_auc_std:.4f}{'  *' if r.is_best else ''}")
    a_tab = pd.concat(tables)
    print("\n  F1 / Accuracy / B / C are all written to results/02_analysis/r1r_cv.csv (F1 and Accuracy of A:)")
    for (mt, n), _ in models.items():
        t = a_tab[(a_tab.model_type == mt) & (a_tab.features == n) & (a_tab["eval"] == "A")].set_index("metric")
        print(f"    {mt} {n:8s} F1 {t.at['f1', 'value']:.4f} ± {t.at['f1', 'std']:.4f}   Accuracy {t.at['accuracy', 'value']:.4f} ± {t.at['accuracy', 'std']:.4f}")

    # ---- 3. Paired differences
    paired = []
    rf_best_oof = {n: rf_res[(n, best[n])].oof for n in VARIANTS}
    paired += pair_rows("own_best", "LR", "R1r", "R1", lr["R1r"].oof, lr_ref["R1"])
    paired += pair_rows("own_best", "RF", "R1r", "R1", rf_best_oof["R1r"], rf_ref["R1"].oof)
    paired += pair_rows("own_best", "LR", "R0d_rel", "R0d", lr["R0d_rel"].oof, lr_ref["R0d"])
    paired += pair_rows("own_best", "RF", "R0d_rel", "R0d", rf_best_oof["R0d_rel"], rf_ref["R0d"].oof)
    # Supplement (not the criterion): RF with the best setting of R1 on both sides
    paired += pair_rows("same_cfg_R1best", "RF", "R1r", "R1", rf_res[("R1r", ref_cfg["R1"])].oof, rf_ref["R1"].oof)
    # ---- 4. Earlier to-do: delta-PR-AUC of R1 - R0d
    paired += pair_rows("todo_pr", "LR", "R1", "R0d", lr_ref["R1"], lr_ref["R0d"], "pr_auc")
    paired += pair_rows("todo_pr", "RF", "R1", "R0d", rf_ref["R1"].oof, rf_ref["R0d"].oof, "pr_auc")
    paired = pd.DataFrame(paired)
    paired.to_csv("results/02_analysis/r1r_paired.csv", index=False)
    print("\n=== 3./4. paired differences (delta = left - right) ===")
    for _, r in paired[paired["eval"] == "A"].iterrows():
        print(f"  [{r.analysis}] {r.model_type} A {r.metric:7s} {r.comparison:14s} [" + ", ".join(f"{r[f]:+.4f}" for f in FOLD_COLS) +
              f"]  mean {r.delta:+.4f}  std {r['std']:.4f}  better {int(r.n_folds_better)}/5")
    for _, r in paired[paired["eval"] == "C"].iterrows():
        print(f"  [{r.analysis}] {r.model_type} C {r.metric:7s} {r.comparison:14s} {r.group:5s} {r.delta:+.4f}  [{r.ci_low:+.4f}, {r.ci_high:+.4f}]")

    # ---- Criterion (fixed in advance)
    v = paired[(paired.analysis == "own_best") & (paired.model_type == "RF") & (paired.comparison == "R1r - R1") & (paired["eval"] == "A")].iloc[0]
    verdict = r1r_verdict(v.delta, v.n_folds_better)
    pd.DataFrame([dict(rule=f"A of RF: mean ΔAUC of R1r − R1 >= {MIN_DELTA:+.3f} and at least {MIN_FOLDS}/5 folds better", delta_auc=v.delta,
                       n_folds_better=int(v.n_folds_better), verdict=verdict)]).to_csv("results/02_analysis/r1r_verdict.csv", index=False)
    print(f"\n=== criterion: A of RF, mean delta-AUC of R1r - R1 = {v.delta:+.4f} (threshold >= {MIN_DELTA:+.3f}), better {int(v.n_folds_better)}/5 (threshold >= {MIN_FOLDS})"
          f" -> [{verdict}]", flush=True)

    # ---- 5. Permutation importance of R1r with the best RF setting
    res = rerun_rf(tv, builder, R1R_FEATURES, best["R1r"])
    assert np.abs(res.oof["p_correct"].to_numpy() - rf_best_oof["R1r"]["p_correct"].to_numpy()).max() < 1e-12
    rows = {g: [] for g in PERM_GROUPS}
    for f in range(5):
        train, val = tv[tv.fold != f], tv[tv.fold == f]
        X, y = builder(train, val)[1][R1R_FEATURES].reset_index(drop=True), val["correct"].to_numpy()
        model = res.models[f]
        col = list(model.classes_).index(1)
        base = roc_auc_score(y, model.predict_proba(X)[:, col])
        rng = np.random.default_rng(RF_SEED + f)
        for g, cols in PERM_GROUPS.items():
            drops = []
            for _ in range(PERM_REPEATS):
                Xp = X.copy()
                Xp[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
                drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, col]))
            rows[g].append(float(np.mean(drops)))
    perm = pd.DataFrame(rows).T
    perm.columns = FOLD_COLS
    perm.insert(0, "mean", perm[FOLD_COLS].mean(axis=1)); perm.insert(1, "std", perm[FOLD_COLS].std(axis=1, ddof=1))
    perm.index.name = "group"
    perm.reset_index().to_csv("results/02_analysis/r1r_perm_importance.csv", index=False)
    print(f"\n=== 5. permutation importance of R1r (RF {cfg_name(best['R1r'])}; AUC drop, mean +/- standard deviation over the 5 folds; diagnostic) ===")
    for g, r in perm.iterrows():
        print(f"  {g:13s} {r['mean']:+.4f} ± {r['std']:.4f}")
    print(f"\n[r1r] done, {(time.time() - t0) / 60:.1f} minutes in total; saved results/0*/r1r_*.csv", flush=True)


if __name__ == "__main__":
    main()
