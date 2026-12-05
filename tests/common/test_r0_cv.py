"""Tests of the R0 + LR cross-validation and evaluation. Run directly with python3 tests/common/test_r0_cv.py.

Tests 1, 2 and 4 run run_cv once on the real features_r0.csv; 3 and 5 use small constructed examples.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from cv import run_cv  # noqa: E402
from evaluate import (_cluster_bootstrap_ci, cluster_resample_indices,  # noqa: E402
                      select_threshold)
from features import OUT_PATH, R0_FEATURES  # noqa: E402

_cache = {}


def _all_rows() -> pd.DataFrame:
    if "all" not in _cache:
        _cache["all"] = pd.read_csv(OUT_PATH, dtype={"skill_id": str})
    return _cache["all"]


def _cv():
    """Run the 5-fold CV once on the real data (LR is fast); the result is shared."""
    if "cv" not in _cache:
        tv = _all_rows().query("role == 'trainval'").reset_index(drop=True)
        _cache["cv"] = (tv, run_cv(tv, R0_FEATURES,
                                   lambda: LogisticRegression(C=np.inf, max_iter=1000)))
    return _cache["cv"]


def test_train_val_students_disjoint_within_each_fold():
    tv, res = _cv()
    assert len(res.fold_users) == 5
    for f, (tr, va) in res.fold_users.items():
        assert tr.isdisjoint(va), f"fold {f}: training and validation students overlap"
        # the validation students are exactly the students with fold == f; the training students are exactly the students of the other folds
        assert va == set(tv.loc[tv["fold"] == f, "user_id"])
        assert tr == set(tv.loc[tv["fold"] != f, "user_id"])


def test_no_test_students_in_any_train_or_val():
    allrows = _all_rows()
    test_users = set(allrows.loc[allrows["role"] == "test", "user_id"])
    assert len(test_users) > 0
    _, res = _cv()
    for f, (tr, va) in res.fold_users.items():
        assert tr.isdisjoint(test_users) and va.isdisjoint(test_users)
    assert set(res.oof["user_id"]).isdisjoint(test_users)
    # mix test rows in: run_cv must refuse immediately
    try:
        run_cv(allrows, R0_FEATURES, lambda: LogisticRegression(C=np.inf))
    except AssertionError:
        pass
    else:
        raise AssertionError("run_cv should refuse data containing test rows")


def test_threshold_uses_only_training_predictions():
    rng = np.random.default_rng(0)
    y_tr = rng.integers(0, 2, 300)
    p_tr = np.clip(0.5 + 0.3 * (y_tr - 0.5) + rng.normal(0, 0.2, 300), 0.01, 0.99)
    thr = select_threshold(y_tr, p_tr)
    # The signature of select_threshold only takes training data (no parameter for validation labels), so only two things are verified here:
    # (1) the same training input gives exactly the same result; (2) the threshold really is the maximum of the training F1.
    assert select_threshold(y_tr.copy(), p_tr.copy()) == thr

    def f1_at(t):
        score, y = 1 - p_tr, 1 - y_tr
        pred = score >= t
        tp = (pred & (y == 1)).sum()
        return 2 * tp / max(pred.sum() + y.sum(), 1)
    best = max(f1_at(t) for t in np.unique(1 - p_tr))
    assert abs(f1_at(thr) - best) < 1e-12


def test_oof_covers_every_trainval_row_exactly_once():
    tv, res = _cv()
    assert len(res.oof) == len(tv) == 30516
    assert res.oof["order_id"].is_unique
    assert set(res.oof["order_id"]) == set(tv["order_id"])
    assert res.oof["p_correct"].between(0, 1).all()
    # the predicted labels were not scrambled either
    merged = res.oof.merge(tv[["order_id", "correct", "fold"]], on="order_id", suffixes=("", "_tv"))
    assert (merged["correct"] == merged["correct_tv"]).all()
    assert (merged["fold"] == merged["fold_tv"]).all()


def _toy_cut(n_students=60, seed=1):
    rng = np.random.default_rng(seed)
    uid = np.repeat(np.arange(n_students), rng.integers(1, 3, n_students))  # some students have 2 rows
    y = rng.integers(0, 2, len(uid))
    score = np.clip(0.4 * y + rng.random(len(uid)) * 0.8, 0, 1)
    return y, score, uid


def test_bootstrap_is_reproducible_and_resamples_students():
    y, score, uid = _toy_cut()
    a = _cluster_bootstrap_ci(y, score, uid, n_boot=200, seed=7)
    b = _cluster_bootstrap_ci(y, score, uid, n_boot=200, seed=7)
    assert a == b, "rerunning with the fixed seed should give the same result"
    c = _cluster_bootstrap_ci(y, score, uid, n_boot=200, seed=8)
    assert a != c, "a different seed should give a different result (confirms the seed is really used)"

    # The resampling unit is the student: in every resample, all rows of one student appear the same number of times
    codes, _ = pd.factorize(uid)
    groups = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
    rng = np.random.default_rng(0)
    for _ in range(50):
        idx = cluster_resample_indices(groups, rng)
        counts = np.bincount(idx, minlength=len(uid))
        for g in groups:
            assert len(set(counts[g])) == 1, "the rows of one student were split apart"
        assert counts.sum() == len(idx)
    # the students of the two rows really exist, otherwise the check above is meaningless
    assert any(len(g) == 2 for g in groups)


if __name__ == "__main__":
    tests = [test_train_val_students_disjoint_within_each_fold,
             test_no_test_students_in_any_train_or_val,
             test_threshold_uses_only_training_predictions,
             test_oof_covers_every_trainval_row_exactly_once,
             test_bootstrap_is_reproducible_and_resamples_students]
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            print(f"FAIL {t.__name__}: {e}")
            raise
    print(f"\nAll {len(tests)} tests passed")
