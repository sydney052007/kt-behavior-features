"""Tests of the final test evaluation procedure (run_final_test.py). Run directly with python3 tests/experiments/final_test/test_final_test.py.

Everything uses synthetic data (make_fake_frame); data/ is not read and the real test students are not touched.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
import run_final_test as rf  # noqa: E402  # the import only loads functions and constants; it reads no data and writes no files

N_BOOT = 40
_cache = {}


def _tables():
    if "t" not in _cache:
        ref = pd.DataFrame([dict(model_type=mt, features=fs, metric=m, cv_mean=0.7, cv_std=0.02)
                            for mt in rf.MODEL_TYPES for fs in rf.FEATURE_SETS for m in ("roc_auc", "pr_auc")])
        _cache["t"] = rf.run_final(rf.make_fake_frame(), cv_ref=ref, n_boot=N_BOOT)
    return _cache["t"]


def test_pipeline_runs_and_outputs_are_aggregates_only():
    t = _tables()
    assert list(t) == rf.OUT_NAMES
    a, p, bc, th = (t[n] for n in rf.OUT_NAMES)
    assert len(a) == 12 and set(a["metric"]) == {"roc_auc", "pr_auc"}               # 6 models x 2 metrics
    assert len(th) == 6 and len(p) == 4                                                 # 2 model types x 2 comparisons, all rows only
    assert set(p["comparison"]) == {"R1 - R0d", "R0d - R0"} and set(p["group"]) == {"all_rows"}
    assert set(p[p["comparison"] == "R1 - R0d"]["registered"]) == {"primary (pre-registered)"}      # primary and secondary must be clearly marked
    assert set(p[p["comparison"] == "R0d - R0"]["registered"]) == {"secondary (descriptive)"}
    assert (p["n_rows"] == a["n_rows"].iloc[0]).all() and "eval" not in p.columns         # no paired differences for C
    assert set(bc["eval"]) == {"B", "C"}
    for name, tab in t.items():
        assert not ({"user_id", "school_id", "order_id", "teacher_id", "student_class_id", "problem_id", "p_correct"}
                    & {c.lower() for c in tab.columns}), name
        assert len(tab) < 500, name                                                 # a summary table is small, not row-level data
    assert np.allclose(a["test_minus_cv"], a["value"] - 0.7)                         # placed next to the 5-fold values
    assert set(p["interpretation"]) <= {"improved", "worse", "cannot confirm"}
    # internal consistency of the confusion matrix: TP+FP+FN+TN = number of rows; F1 and Accuracy follow from it
    assert ((th["TP"] + th["FP"] + th["FN"] + th["TN"]) == th["n_rows"]).all()
    assert np.allclose(th["accuracy"], (th["TP"] + th["TN"]) / th["n_rows"])
    assert np.allclose(th["f1"], 2 * th["TP"] / (2 * th["TP"] + th["FP"] + th["FN"]))


def test_test_labels_never_influence_training():
    df = rf.make_fake_frame()
    shuffled = df.copy()
    m = (shuffled["role"] == "test").to_numpy()
    shuffled.loc[m, "correct"] = np.random.default_rng(99).integers(0, 2, int(m.sum()))   # shuffle all test answers
    assert not shuffled["correct"].equals(df["correct"])
    fits, feats = [], []
    for d in (df, shuffled):
        train, test = d[d["role"] == "trainval"].reset_index(drop=True), d[d["role"] == "test"].reset_index(drop=True)
        tr_f, te_f, st = rf.make_final_features(train, test)
        out = {}
        for mt in rf.MODEL_TYPES:
            for fs, cols in rf.FEATURE_SETS.items():
                out[(mt, fs)] = rf.fit_predict(tr_f, train["correct"], te_f, cols, rf.make_model_for(mt, fs))
        fits.append(out)
        feats.append((tr_f, te_f, st))
    assert feats[0][0].equals(feats[1][0]), "the features of the training rows were influenced by the test labels"
    assert feats[0][2]["fills"] == feats[1][2]["fills"] and feats[0][2]["p1"] == feats[1][2]["p1"]
    assert not feats[0][1]["last_correct"].equals(feats[1][1]["last_correct"])     # the history features of the test rows themselves really changed (not idle)
    for fs in rf.FEATURE_SETS:
        a, b = fits[0][("LR", fs)], fits[1][("LR", fs)]
        assert np.array_equal(a["model"].named_steps["lr"].coef_, b["model"].named_steps["lr"].coef_)   # coefficients are identical bit by bit
        assert a["threshold"] == b["threshold"]
        r, s = fits[0][("RF", fs)], fits[1][("RF", fs)]
        assert np.allclose(r["p_train"], s["p_train"], atol=1e-9)                   # RF multithreading has a floating-point error of about 1e-16
    # Only the evaluation needs the test labels: after shuffling, the AUC on test differs
    assert not np.allclose(fits[0][("LR", "R1")]["p_test"], fits[1][("LR", "R1")]["p_test"])


def test_final_features_reject_trainval_in_test_slot():
    df = rf.make_fake_frame()
    train = df[df["role"] == "trainval"].reset_index(drop=True)
    try:
        rf.make_final_features(train, train.head(50))
    except AssertionError:
        pass
    else:
        raise AssertionError("an error should be raised when the second input is not test rows")


def test_existing_outputs_abort_and_nothing_is_overwritten():
    t = _tables()
    with tempfile.TemporaryDirectory() as d:
        rf.write_outputs(t, d)
        assert sorted(os.listdir(d)) == sorted(rf.OUT_NAMES)
        before = {n: open(os.path.join(d, n)).read() for n in rf.OUT_NAMES}
        try:
            rf.write_outputs(t, d)
        except rf.GateError:
            pass
        else:
            raise AssertionError("it should abort when an output file already exists")
        assert before == {n: open(os.path.join(d, n)).read() for n in rf.OUT_NAMES}      # not overwritten
    with tempfile.TemporaryDirectory() as d:                                               # it must abort even if only one file exists, and write no other file
        open(os.path.join(d, rf.OUT_NAMES[2]), "w").close()
        try:
            rf.write_outputs(t, d)
        except rf.GateError:
            pass
        else:
            raise AssertionError("it should abort if any one of the output files exists")
        assert os.listdir(d) == [rf.OUT_NAMES[2]]


def test_clean_tree_gate():
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        try:
            os.chdir(d)
            subprocess.run(["git", "init", "-q"], check=True)
            rf.check_clean_tree()                                                       # empty clean working tree: passes
            os.makedirs("results/03_process")
            open(rf.LOG_PATH, "w").close()
            rf.check_clean_tree()                                                       # only the log file is untracked: allowed
            open("other.txt", "w").close()
            try:
                rf.check_clean_tree()
            except rf.GateError:
                pass
            else:
                raise AssertionError("it should abort when the working tree is not clean")
        finally:
            os.chdir(cwd)


def test_default_mode_runs_fake_self_check_without_data():
    """Default (no flag) runs on synthetic data only: it must succeed in an empty folder without data/ and produce no files."""
    script = os.path.abspath(os.path.join(HERE, "..", "..", "..", "src", "experiments", "final_test", "run_final_test.py"))
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([sys.executable, script], cwd=d, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-500:]
        assert "[self-check] passed" in r.stdout and os.listdir(d) == []


if __name__ == "__main__":
    tests = [test_pipeline_runs_and_outputs_are_aggregates_only, test_test_labels_never_influence_training,
             test_final_features_reject_trainval_in_test_slot, test_existing_outputs_abort_and_nothing_is_overwritten,
             test_clean_tree_gate, test_default_mode_runs_fake_self_check_without_data]
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            print(f"FAIL {t.__name__}: {e}")
            raise
    print(f"\nAll {len(tests)} tests passed")
