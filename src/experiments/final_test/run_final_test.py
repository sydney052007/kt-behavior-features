"""Final test evaluation (protocol: "Protocol" section of README.md, registered before running; may be run only once).

    python3 src/experiments/final_test/run_final_test.py                  # default: only a self-check on synthetic data, does not read data/
    python3 src/experiments/final_test/run_final_test.py --run-real-test > results/03_process/test_final_run.log 2>&1

The test rows of the real data are read only with --run-real-test. Before a real run it checks:
    (1) the git working tree is clean (only that log file may be untracked); (2) none of the four output files exists yet (if one exists it aborts and does not overwrite).

Procedure: train 6 models (R0 / R0d / R1 x LR / RF) on all of trainval (the RF hyperparameters are the ones chosen by the 5-fold CV, no new search);
the training-set statistics (p1, p99, item medians, fill values, item_diff) are recomputed on all of trainval;
the item_diff of the training rows uses the inner OOF, the test rows use all of trainval. The threshold for F1 / Accuracy is chosen from the final model's predictions on the training rows.
Outputs (aggregates only, no user_id or school_id; per-row predictions are not saved):
    test_final_a.csv          ROC-AUC / PR-AUC on all rows + cluster bootstrap interval, next to the 5-fold mean +/- standard deviation of A
    test_final_paired.csv     paired delta-AUC (all rows only) with interval and reading, 4 rows: R1 - R0d (primary, pre-registered),
                              R0d - R0 (secondary, descriptive, no multiplicity correction), one each for LR and RF; no paired differences for C are computed
    test_final_b_c.csv        B position buckets, C (t = 6, 11, with intervals)
    test_final_threshold.csv  threshold, F1, Accuracy, confusion matrix (descriptive)
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # src/
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from eval_final import eval_all_rows, interpret_delta, paired_delta_all  # noqa: E402
from evaluate import N_BOOT, eval_b, eval_c, select_threshold, to_wrong  # noqa: E402
from features import R0_FEATURES, SEQ  # noqa: E402
from features_r1 import (R0D_FEATURES, R1_FEATURES, fit_stats, item_diff_encode,  # noqa: E402
                         item_diff_train_oof, load_r1_frame, transform)
from run_r1_lr import make_model as make_lr  # noqa: E402
from run_rf import make_rf  # noqa: E402

OUT_DIR = "results/02_analysis/"
OUT_NAMES = ["test_final_a.csv", "test_final_paired.csv", "test_final_b_c.csv", "test_final_threshold.csv"]
LOG_PATH = "results/03_process/test_final_run.log"      # the log produced by redirecting stdout does not count as "working tree not clean"
FEATURE_SETS = {"R0": R0_FEATURES, "R0d": R0D_FEATURES, "R1": R1_FEATURES}
RF_CFG = {"R0": (8, 50), "R0d": (8, 5), "R1": (None, 50)}      # (max_depth, min_samples_leaf), reusing the choice of the 5-fold CV
MODEL_TYPES = ["LR", "RF"]
# (new, old, registered status): delta = new - old; the secondary one has no multiplicity correction, the report must say so
PAIRS = [("R1", "R0d", "primary (pre-registered)"), ("R0d", "R0", "secondary (descriptive)")]
CV_LR, CV_RF = "results/02_analysis/r1_lr_cv.csv", "results/02_analysis/rf_cv.csv"
N_TRAINVAL_STUDENTS, N_TEST_STUDENTS = 1481, 262


class GateError(RuntimeError):
    """A safety gate did not pass (working tree not clean, output files already exist, ...)."""


# ---------------------------------------------------------------- safety gate

def check_outputs_absent(out_dir=OUT_DIR):
    exist = [n for n in OUT_NAMES if os.path.exists(os.path.join(out_dir, n))]
    if exist:
        raise GateError(f"output files already exist, aborting (test may be run only once, nothing is overwritten): {exist}")


def check_clean_tree():
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], capture_output=True, text=True, check=True).stdout
    dirty = [ln for ln in out.splitlines() if not ln.rstrip().endswith(LOG_PATH)]
    if dirty:
        raise GateError("git working tree is not clean, aborting (please commit first):\n" + "\n".join(dirty))


# ---------------------------------------------------------------- features and models

def make_final_features(train, test):
    """Features used for the final model: all statistics come from all of trainval; test rows use only "their own past answers".

    The only difference from make_fold_features: the second input here "must" be the test rows
    (make_fold_features deliberately rejects test rows, so this is written separately). It reuses fit_stats, transform, item_diff_*.
    """
    assert (train["role"] == "trainval").all() and (test["role"] == "test").all()
    assert set(train["user_id"]).isdisjoint(set(test["user_id"])), "trainval and test students overlap"
    stats = fit_stats(train)
    train_feat = transform(train, stats, item_diff_train_oof(train))       # training rows: inner OOF
    test_feat = transform(test, stats, item_diff_encode(train, test))      # test rows: all of trainval; an item never seen = p_bar
    return train_feat, test_feat, stats


def fit_predict(train_feat, y_train, test_feat, features, make_model):
    """Train one final model on all of trainval; choose the threshold from its predictions on the training rows. Returns a dict (model, threshold, test predictions)."""
    model = make_model()
    model.fit(train_feat[features], y_train)
    col = list(model.classes_).index(1)                                    # the P(correct) column
    p_train = model.predict_proba(train_feat[features])[:, col]
    thr = select_threshold(y_train.to_numpy(), p_train)
    return dict(model=model, threshold=thr, p_train=p_train, p_test=model.predict_proba(test_feat[features])[:, col])


def make_model_for(model_type, fs):
    return make_lr if model_type == "LR" else make_rf(*RF_CFG[fs])


# ---------------------------------------------------------------- 5-fold reference values

def load_cv_reference():
    """Mean and standard deviation of the 5-fold A ROC-AUC / PR-AUC (existing result files); for RF, confirm that the registered hyperparameters were the ones used."""
    lr = pd.read_csv(CV_LR, keep_default_na=False, float_precision="round_trip")
    rf = pd.read_csv(CV_RF, keep_default_na=False, float_precision="round_trip", dtype={"max_depth": str})
    rows = []
    for fs in FEATURE_SETS:
        d, leaf = RF_CFG[fs]
        for mt, tab in [("LR", lr), ("RF", rf)]:
            sel = tab[(tab["model"] == fs) & (tab["eval"] == "A") & (tab["group"] == "all_rows")]
            if mt == "RF":
                sel = sel[(sel["max_depth"] == str(d)) & (sel["min_samples_leaf"] == leaf)]
            for metric in ["roc_auc", "pr_auc"]:
                r = sel[sel["metric"] == metric]
                assert len(r) == 1, (mt, fs, metric)
                rows.append(dict(model_type=mt, features=fs, metric=metric,
                                 cv_mean=float(r["value"].iloc[0]), cv_std=float(r["std"].iloc[0])))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main procedure (the input is one table containing trainval and test)

def run_final(df, cv_ref=None, n_boot=N_BOOT):
    """Returns {file name: summary table}. df needs role (trainval / test) and the columns the feature pipeline needs (see load_r1_frame).
    Writes no files and saves no per-row predictions; cv_ref = the result of load_cv_reference() (may be None, then the reference columns stay empty)."""
    train = df[df["role"] == "trainval"].reset_index(drop=True)
    test = df[df["role"] == "test"].reset_index(drop=True)
    assert len(train) > 0 and len(test) > 0
    train_feat, test_feat, _ = make_final_features(train, test)

    oofs, fits = {}, {}                      # in memory only; same format as the OOF of evaluate (fold all set to 0)
    for mt in MODEL_TYPES:
        for fs, feats in FEATURE_SETS.items():
            fit = fit_predict(train_feat, train["correct"], test_feat, feats, make_model_for(mt, fs))
            fits[(mt, fs)] = fit
            oofs[(mt, fs)] = test[["user_id", "skill_id", "order_id", "t", "correct"]].assign(
                fold=0, p_correct=fit["p_test"])

    a_rows, bc_rows, thr_rows, pair_rows = [], [], [], []
    for (mt, fs), oof in oofs.items():
        key = dict(model_type=mt, features=fs)
        a_rows += [dict(key, **r) for r in eval_all_rows(oof, n_boot=n_boot)]
        bc_rows += [dict(key, **r) for r in eval_b(oof) + eval_c(oof, n_boot=n_boot)]
        y, score = to_wrong(oof["correct"], oof["p_correct"])
        thr = fits[(mt, fs)]["threshold"]
        pred = (score >= thr).astype(int)                                  # score >= threshold -> predict wrong (positive class)
        thr_rows.append(dict(key, threshold=thr, f1=f1_score(y, pred, zero_division=0),
                             accuracy=accuracy_score(y, pred), acc_baseline_all_correct=accuracy_score(y, np.zeros_like(y)),
                             TP=int(((pred == 1) & (y == 1)).sum()), FP=int(((pred == 1) & (y == 0)).sum()),
                             FN=int(((pred == 0) & (y == 1)).sum()), TN=int(((pred == 0) & (y == 0)).sum()),
                             n_rows=len(oof)))
    for mt in MODEL_TYPES:
        for new, old, status in PAIRS:
            res = paired_delta_all(oofs[(mt, old)], oofs[(mt, new)], n_boot=n_boot)      # all rows only
            res.insert(0, "registered", status)
            res.insert(0, "comparison", f"{new} - {old}")
            res.insert(0, "model_type", mt)
            res["interpretation"] = [interpret_delta(lo, hi) for lo, hi in zip(res["ci_low"], res["ci_high"])]
            pair_rows.append(res)

    a = pd.DataFrame(a_rows)
    ref = cv_ref if cv_ref is not None else pd.DataFrame(columns=["model_type", "features", "metric", "cv_mean", "cv_std"])
    a = a.merge(ref, on=["model_type", "features", "metric"], how="left")
    a["test_minus_cv"] = a["value"] - a["cv_mean"]
    tables = {"test_final_a.csv": a, "test_final_paired.csv": pd.concat(pair_rows, ignore_index=True),
              "test_final_b_c.csv": pd.DataFrame(bc_rows), "test_final_threshold.csv": pd.DataFrame(thr_rows)}
    assert list(tables) == OUT_NAMES
    for name, t in tables.items():                                         # aggregates only: must not contain student / school level columns
        assert not ({"user_id", "school_id", "order_id", "p_correct"} & set(t.columns)), name
    return tables


def write_outputs(tables, out_dir=OUT_DIR):
    """First confirm that none of the four files exists, then create them in 'x' mode (never overwrites an existing file)."""
    check_outputs_absent(out_dir)
    for name, t in tables.items():
        with open(os.path.join(out_dir, name), "x", newline="") as f:
            t.to_csv(f, index=False)


# ---------------------------------------------------------------- synthetic data (for the self-check and tests; does not read data/)

def make_fake_frame(seed=0, n_trainval=60, n_test=25):
    """Synthetic data with the same columns as load_r1_frame: every student has both skills, 8-16 rows each. Returns a DataFrame including role."""
    rng = np.random.default_rng(seed)
    rows, order = [], 0
    for u in range(n_trainval + n_test):
        role = "trainval" if u < n_trainval else "test"
        for sk in ("47", "311"):
            c = w = 0
            for t in range(1, int(rng.integers(8, 17)) + 1):
                prob = int(rng.integers(1, 25)) + (0 if sk == "47" else 100)
                correct = int(rng.random() < 0.55 + 0.25 * (prob % 3 == 0) - 0.2 * (prob % 5 == 0))
                hint = 0 if correct else int(rng.integers(0, 3))
                rows.append(dict(
                    user_id=1000 + u, skill_id=sk, order_id=order, t=t, correct=correct,
                    fold=(u % 5) if role == "trainval" else -1, role=role,
                    log1p_c=np.log1p(c), log1p_w=np.log1p(w), skill_311=int(sk == "311"), has_history=int(t > 1),
                    problem_id=prob, hint_count=hint, first_action=2 if hint == 2 else 0,
                    attempt_count=int(rng.integers(1, 5)), ms_first_response=int(rng.integers(-1000, 60000))))
                order += 1
                c, w = c + correct, w + (1 - correct)
    return pd.DataFrame(rows).sort_values(SEQ + ["order_id"]).reset_index(drop=True)


def self_check():
    """Default mode: run the whole procedure once on synthetic data (small n_boot); does not read data/ and writes no files."""
    tables = run_final(make_fake_frame(), cv_ref=None, n_boot=30)
    for name, t in tables.items():
        print(f"[self-check] {name}: {len(t)} rows, columns {list(t.columns)}")
    print("[self-check] passed (synthetic data; data/ was not read, no file was written). A real run needs --run-real-test.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-real-test", action="store_true", help="read the real test rows and run the final evaluation (may be run only once)")
    if not ap.parse_args().run_real_test:
        self_check()
        return
    try:
        check_clean_tree()
        check_outputs_absent()
    except GateError as e:
        sys.exit(f"[final_test] {e}")
    df = load_r1_frame()
    n_tv, n_te = (df.loc[df["role"] == r, "user_id"].nunique() for r in ("trainval", "test"))
    assert (n_tv, n_te) == (N_TRAINVAL_STUDENTS, N_TEST_STUDENTS), (n_tv, n_te)
    print(f"[final_test] {n_tv} trainval and {n_te} test students; starting the final evaluation (this one time only)", flush=True)
    tables = run_final(df, cv_ref=load_cv_reference())
    write_outputs(tables)
    for name, t in tables.items():
        print(f"[final_test] wrote {OUT_DIR}{name} ({len(t)} rows)")
    print(tables["test_final_a.csv"].to_string(index=False))
    print(tables["test_final_paired.csv"].to_string(index=False))


if __name__ == "__main__":
    main()
