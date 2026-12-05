"""Tests of check_smoothing_m.py. Run directly with python3 tests/report/test_check_smoothing_m.py (pytest is not needed)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from check_smoothing_m import (OUT_TXT, assert_trainval_only, estimate, load_trainval, mle,  # noqa: E402
                               mom, problem_counts)
from features_r1 import ITEM_M  # noqa: E402

_cache = {}


def _tv():
    if "tv" not in _cache:
        _cache["tv"] = load_trainval()
    return _cache["tv"]


def _simulate(a=2.0, b=1.0, n_problems=3000, n_each=30, seed=0):
    """A simulated set of items with a known Beta(a, b) prior (m = a + b); checks that the estimator recovers m."""
    rng = np.random.default_rng(seed)
    p = rng.beta(a, b, n_problems)
    n = np.full(n_problems, float(n_each))
    return n, rng.binomial(n_each, p).astype(float)


def test_moments_recovers_known_m():
    n, k = _simulate()
    _, tau2, m = mom(n, k)
    assert tau2 > 0 and abs(m - 3.0) / 3.0 < 0.1, m


def test_mle_recovers_known_m():
    n, k = _simulate()
    pbar = k.sum() / n.sum()
    (a, b), ok = mle(n, k, (pbar * 5, (1 - pbar) * 5))
    assert ok and abs((a + b) - 3.0) / 3.0 < 0.1, (a, b)


def test_moments_nan_when_no_difficulty_spread():
    """When all items have the same correct rate (only sampling variation), tau2 <= 0 and m cannot be estimated -> NaN, no error is raised."""
    n = np.full(50, 100.0)
    k = np.full(50, 60.0)
    assert np.isnan(mom(n, k)[2])


def test_load_returns_only_trainval():
    tv = _tv()
    assert len(tv) == 30516 and (tv["role"] == "trainval").all() and tv["fold"].between(0, 4).all()
    assert set(tv["skill_id"]) == {"47", "311"}


def test_rejects_test_rows():
    bad = _tv().head(10).copy()
    bad.loc[bad.index[0], ["role", "fold"]] = ["test", -1]
    for fn in (assert_trainval_only, estimate):
        try:
            fn(bad)
        except AssertionError:
            continue
        raise RuntimeError(f"{fn.__name__} did not block the test rows")


def test_estimate_matches_adopted_m_and_file():
    overall, per_fold = estimate(_tv())
    assert overall["m_adopted"].tolist() == [ITEM_M["47"], ITEM_M["311"]]
    assert overall["mle_converged"].all() and len(per_fold) == 5
    # the overall method-of-moments estimate, rounded, must equal the currently adopted m (report only, m is not changed)
    assert [int(round(x)) for x in overall["m_moments"]] == [5, 20]
    # the sum of the per-item counts = the number of rows of that skill
    for s in ("47", "311"):
        n, _ = problem_counts(_tv()[_tv()["skill_id"] == s])
        assert n.sum() == (_tv()["skill_id"] == s).sum()


def test_output_text_has_only_aggregates():
    assert os.path.exists(OUT_TXT)
    text = open(OUT_TXT, encoding="utf-8").read()
    for bad in ("user_id", "order_id", "problem_id", "school_id"):
        assert bad not in text, bad
    assert "30,516" in text and "does not change m" in text


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"All {len(tests)} tests passed")
