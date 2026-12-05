"""Tests of the R0 / R0d / R1 cross-validation. Run directly with python3 tests/common/test_r1_cv.py.

Runs run_cv once with the real-data R1 features (features computed once inside each fold).
"""
import os
import sys
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from cv import run_cv  # noqa: E402
from features_r1 import R1_FEATURES, load_r1_frame, make_fold_features  # noqa: E402

_cache = {}


def _model():
    return Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(C=np.inf, max_iter=1000))])


def _all_rows():
    if "all" not in _cache:
        _cache["all"] = load_r1_frame()
    return _cache["all"]


def _tv():
    return _all_rows().query("role == 'trainval'").reset_index(drop=True)


def _cv():
    if "cv" not in _cache:
        tv = _tv()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _cache["cv"] = (tv, run_cv(tv, R1_FEATURES, _model, feature_builder=make_fold_features))
    return _cache["cv"]


def test_train_val_students_disjoint_within_each_fold():
    tv, res = _cv()
    assert len(res.fold_users) == 5
    for f, (tr, va) in res.fold_users.items():
        assert tr.isdisjoint(va), f"fold {f}: training and validation students overlap"
        assert va == set(tv.loc[tv["fold"] == f, "user_id"])
        assert tr == set(tv.loc[tv["fold"] != f, "user_id"])


def test_no_test_rows_anywhere():
    allrows = _all_rows()
    test_users = set(allrows.loc[allrows["role"] == "test", "user_id"])
    test_orders = set(allrows.loc[allrows["role"] == "test", "order_id"])
    assert test_users and test_orders
    _, res = _cv()
    for tr, va in res.fold_users.values():
        assert tr.isdisjoint(test_users) and va.isdisjoint(test_users)
    assert test_orders.isdisjoint(res.oof["order_id"])
    try:
        run_cv(allrows, R1_FEATURES, _model, feature_builder=make_fold_features)
    except AssertionError:
        pass
    else:
        raise AssertionError("run_cv should refuse data containing test rows")


def test_threshold_uses_only_training_rows():
    """Change the correct of the validation rows of fold 0 to random numbers: the threshold and model coefficients of fold 0 must be completely unchanged
    (they are determined only by the training rows of fold 0)."""
    tv, res = _cv()
    mod = tv.copy()
    rng = np.random.default_rng(0)
    m = mod["fold"] == 0
    mod.loc[m, "correct"] = rng.integers(0, 2, int(m.sum()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res2 = run_cv(mod, R1_FEATURES, _model, feature_builder=make_fold_features)
    assert res2.thresholds[0] == res.thresholds[0]
    assert np.array_equal(res2.models[0].named_steps["lr"].coef_, res.models[0].named_steps["lr"].coef_)
    # The training rows of the other folds contain the modified rows of fold 0, so their thresholds should differ (confirms this test is not idle)
    assert any(res2.thresholds[f] != res.thresholds[f] for f in range(1, 5))


def test_oof_covers_every_trainval_row_exactly_once():
    tv, res = _cv()
    assert len(res.oof) == len(tv) == 30516
    assert res.oof["order_id"].is_unique and set(res.oof["order_id"]) == set(tv["order_id"])
    assert res.oof["p_correct"].between(0, 1).all() and res.oof["p_correct"].notna().all()
    merged = res.oof.merge(tv[["order_id", "correct", "fold"]], on="order_id", suffixes=("", "_tv"))
    assert (merged["correct"] == merged["correct_tv"]).all() and (merged["fold"] == merged["fold_tv"]).all()


if __name__ == "__main__":
    tests = [test_train_val_students_disjoint_within_each_fold,
             test_no_test_rows_anywhere,
             test_threshold_uses_only_training_rows,
             test_oof_covers_every_trainval_row_exactly_once]
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            print(f"FAIL {t.__name__}: {e}")
            raise
    print(f"\nAll {len(tests)} tests passed")
