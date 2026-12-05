"""Tests of the m-sensitivity experiment. Run directly with python3 tests/experiments/m_sensitivity/test_m_sensitivity.py.

(1) the boundaries of the criterion function; (2) the formula of item_diff when m_map is passed (computed by hand on fake data);
(3) the features without m_map (default) and with ITEM_M passed explicitly are exactly identical (bit by bit), and changing m only changes the item_diff column;
(4) the differences and verdict of the summary table (fake AUCs). Only trainval rows are used throughout.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from features_r1 import ITEM_M, item_diff_encode, load_r1_frame, make_fold_features  # noqa: E402
from run_m_sensitivity import (ADOPTED, CELLS, SETTINGS, build_tables, cell_verdict,  # noqa: E402  # the import reads no data and writes no files
                               overall_verdict)


def test_verdict_boundaries():
    assert cell_verdict(0.00199, 5) == "insensitive"
    assert cell_verdict(0.002, 5) == "sensitive"            # exactly 0.002: the criterion is "< 0.002", so it counts as sensitive
    assert cell_verdict(0.001, 4) == "sensitive"            # exactly 4/5 folds: 5/5 is required
    assert cell_verdict(0.001, 5) == "insensitive"
    assert cell_verdict(0.0, 0) == "sensitive"
    assert overall_verdict(["insensitive"] * 4) == "insensitive"
    assert overall_verdict(["insensitive"] * 3 + ["sensitive"]) == "sensitive"


def test_item_diff_formula_with_m_map():
    toy = pd.DataFrame({"skill_id": ["47"] * 4 + ["311"] * 4,
                        "problem_id": [1, 1, 1, 2, 10, 10, 10, 10],
                        "correct": [1, 1, 0, 0, 1, 0, 0, 0]})
    rows = pd.DataFrame({"skill_id": ["47", "47", "311", "311"], "problem_id": [1, 99, 10, 98]})
    m_map = {"47": 8, "311": 3}                         # differs from the adopted value
    got = item_diff_encode(toy, rows, m_map).to_numpy()
    p47, p311 = 2 / 4, 1 / 4
    expect = [(2 + 8 * p47) / (3 + 8), p47, (1 + 3 * p311) / (4 + 3), p311]   # by hand: (k + m*p_bar)/(n + m)
    assert np.allclose(got, expect, atol=1e-12)
    # without m_map -> uses ITEM_M; passing a copy of ITEM_M gives the same result; passing another m gives a different result
    assert item_diff_encode(toy, rows).equals(item_diff_encode(toy, rows, dict(ITEM_M)))
    assert not np.allclose(got, item_diff_encode(toy, rows).to_numpy())


def test_default_m_map_unchanged_and_only_item_diff_moves():
    tv = load_r1_frame()
    tv = tv[tv["role"] == "trainval"].reset_index(drop=True)
    train, val = tv[tv["fold"] != 0], tv[tv["fold"] == 0]
    a_tr, a_va, a_st = make_fold_features(train, val)
    b_tr, b_va, b_st = make_fold_features(train, val, dict(ITEM_M))
    assert a_tr.equals(b_tr) and a_va.equals(b_va) and a_st["fills"] == b_st["fills"]     # default = passing ITEM_M explicitly (identical bit by bit)
    c_tr, c_va, _ = make_fold_features(train, val, {"47": 4, "311": 20})
    for x, y in [(a_tr, c_tr), (a_va, c_va)]:
        assert x.drop(columns="item_diff").equals(y.drop(columns="item_diff"))            # only item_diff changes
        s47 = (x["skill_311"] == 0).to_numpy()
        assert not np.allclose(x.loc[s47, "item_diff"], y.loc[s47, "item_diff"])         # skill 47 changed
        assert x.loc[~s47, "item_diff"].equals(y.loc[~s47, "item_diff"])                 # skill 311 did not change


def test_tables_deltas_and_verdict():
    base = {(mt, fs): pd.Series([0.60 + 0.01 * f + (0.03 if fs == "R1" else 0) for f in range(5)])
            for mt, fs in CELLS}
    all_auc = {name: {c: s.copy() for c, s in base.items()} for name, _, _ in SETTINGS}
    cv, vt = build_tables(all_auc)
    assert (cv["delta_vs_adopted"].abs() < 1e-15).all()                       # all the same -> the difference is 0
    assert (vt[vt["model_type"] != "all"]["verdict"] == "insensitive").all() and vt.iloc[-1]["verdict"] == "insensitive"
    assert set(cv["setting"]) == {s[0] for s in SETTINGS} and len(cv) == 5 * 2 * 3 * 6
    # add 0.01 to the R1 of RF under m47=4: the difference of RF-R1 = 0.01 -> sensitive, the other three cells are still insensitive, overall sensitive
    all_auc["m47=4"][("RF", "R1")] = base[("RF", "R1")] + 0.01
    cv, vt = build_tables(all_auc)
    m = cv[(cv["setting"] == "m47=4") & (cv["model_type"] == "RF") & (cv["features"] == "R1") & (cv["fold"] == "mean")]
    assert np.isclose(m["delta_vs_adopted"].iloc[0], 0.01)
    v = vt.set_index(["model_type", "features"])["verdict"]
    assert v[("RF", "R1")] == "sensitive" and v[("RF", "R0d")] == "insensitive" and v[("all", "all")] == "sensitive"
    # R1 - R0d is better in only 4/5 folds in some setting -> both cells of that model are sensitive
    all_auc = {name: {c: s.copy() for c, s in base.items()} for name, _, _ in SETTINGS}
    all_auc["m311=24"][("LR", "R1")] = pd.Series([0.60 + 0.01 * f - (0.05 if f == 0 else 0) for f in range(5)])
    _, vt = build_tables(all_auc)
    assert vt.iloc[-1]["verdict"] == "sensitive"


if __name__ == "__main__":
    tests = [test_verdict_boundaries, test_item_diff_formula_with_m_map,
             test_default_m_map_unchanged_and_only_item_diff_moves, test_tables_deltas_and_verdict]
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            print(f"FAIL {t.__name__}: {e}")
            raise
    print(f"\nAll {len(tests)} tests passed")
