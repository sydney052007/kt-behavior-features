"""Tests of the R1r criterion function r1r_verdict. Run directly with python3 tests/experiments/variant_r1r/test_r1r_verdict.py.

Criterion (fixed before running): A of RF, mean delta-AUC of R1r - R1 >= +0.002 and at least 4/5 folds better.
Tests the boundaries; finally checks once against the stored results/02_analysis/r1r_verdict.csv (summary file).
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from run_r1r import MIN_DELTA, MIN_FOLDS, r1r_verdict  # noqa: E402  # the import only loads functions and constants; it reads no data and writes no files

GOOD, BAD = "an improved version of R1", "a variant without clear improvement"


def test_thresholds_are_the_registered_ones():
    assert MIN_DELTA == 0.002 and MIN_FOLDS == 4


def test_boundaries():
    assert r1r_verdict(0.002, 4) == GOOD          # exactly equal to the threshold (both conditions are >=)
    assert r1r_verdict(0.00199, 5) == BAD         # delta-AUC just slightly short
    assert r1r_verdict(0.01, 3) == BAD            # the number of better folds is not enough
    assert r1r_verdict(0.01, 4) == GOOD
    assert r1r_verdict(-0.01, 5) == BAD           # delta-AUC is negative: it does not count even if the number of folds is enough
    assert r1r_verdict(0.01, 5) == GOOD


def test_matches_saved_verdict_file():
    v = pd.read_csv("results/02_analysis/r1r_verdict.csv", float_precision="round_trip")
    assert len(v) == 1
    r = v.iloc[0]
    assert r1r_verdict(r["delta_auc"], r["n_folds_better"]) == r["verdict"]


if __name__ == "__main__":
    tests = [test_thresholds_are_the_registered_ones, test_boundaries, test_matches_saved_verdict_file]
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            print(f"FAIL {t.__name__}: {e}")
            raise
    print(f"\nAll {len(tests)} tests passed")
