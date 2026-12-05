"""Tests of the LR ablation. Run directly with python3 tests/experiments/lr/test_ablation.py."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from features import R0_FEATURES  # noqa: E402
from features_r1 import R0D_FEATURES, R1_FEATURES, load_r1_frame  # noqa: E402
from run_ablation_lr import COMPARISONS, FEATURE_SETS, run_sets  # noqa: E402

_cache = {}

# the expected columns written out verbatim from the specification (independent of how run_ablation_lr.py assembles them)
EXPECTED = {
    "R0+item_diff": ["log1p_c", "log1p_w", "skill_311", "has_history", "item_diff"],
    "R0+last_correct": ["log1p_c", "log1p_w", "skill_311", "has_history", "last_correct"],
    "R0d+hint": R0D_FEATURES + ["hint_rate", "last_hint"],
    "R0d+time": R0D_FEATURES + ["mean_log_time", "last_log_time"],
    "R0d+att": R0D_FEATURES + ["mean_log_att", "last_log_att"],
    "R0d+scaffold": R0D_FEATURES + ["scaffold_rate"],
    "R0d+mean_only": R0D_FEATURES + ["hint_rate", "mean_log_time", "mean_log_att", "scaffold_rate"],
    "R0d+last_only": R0D_FEATURES + ["last_hint", "last_log_time", "last_log_att"],
    "R1-hint": [c for c in R1_FEATURES if c not in ("hint_rate", "last_hint")],
    "R1-time": [c for c in R1_FEATURES if c not in ("mean_log_time", "last_log_time")],
    "R1-att": [c for c in R1_FEATURES if c not in ("mean_log_att", "last_log_att")],
    "R1-scaffold": [c for c in R1_FEATURES if c != "scaffold_rate"],
}


def test_feature_set_column_names():
    assert FEATURE_SETS["R0"] == R0_FEATURES and FEATURE_SETS["R0d"] == R0D_FEATURES
    assert FEATURE_SETS["R1"] == R1_FEATURES
    assert len(FEATURE_SETS) == 15
    for name, cols in EXPECTED.items():
        assert set(FEATURE_SETS[name]) == set(cols), f"{name} columns do not match the specification"
        assert len(FEATURE_SETS[name]) == len(set(FEATURE_SETS[name])), f"{name} has duplicated columns"
    for cols in FEATURE_SETS.values():
        assert set(cols) <= set(R1_FEATURES)         # no behavior columns of the target row itself or other unknown columns
    # concrete counts: additive 5 / 5 / 8 / 8 / 8 / 7 / 10 / 9; subtractive 11 / 11 / 11 / 12
    sizes = {n: len(c) for n, c in FEATURE_SETS.items()}
    assert sizes["R0+item_diff"] == 5 and sizes["R0d+mean_only"] == 10 and sizes["R1-scaffold"] == 12
    # both sets of every comparison exist, and one strictly contains the other
    # (for example R0+item_diff vs R0 adds one feature; vs R0d it lacks last_correct)
    for new, ref in COMPARISONS:
        assert new in FEATURE_SETS and ref in FEATURE_SETS
        a, b = set(FEATURE_SETS[new]), set(FEATURE_SETS[ref])
        assert a < b or b < a, f"{new} and {ref} have no containment relation"
        if "-" in new:
            assert a < b                                  # the subtractive ablations are subsets of R1
    assert len(COMPARISONS) == 14


def _runs():
    if "runs" not in _cache:
        df = load_r1_frame()
        assert (df["role"] == "test").sum() > 0
        tv = df[df["role"] == "trainval"].reset_index(drop=True)
        names = ["R0", "R0d", "R0+item_diff", "R0d+mean_only", "R1-time", "R1"]
        _cache["tv"], _cache["df"] = tv, df
        _cache["runs"] = run_sets(tv, names)
    return _cache["df"], _cache["tv"], _cache["runs"]


def test_no_test_rows():
    df, tv, runs = _runs()
    test_orders = set(df.loc[df["role"] == "test", "order_id"])
    for name, (res, _) in runs.items():
        assert test_orders.isdisjoint(res.oof["order_id"]), f"{name} contains test rows"
        test_users = set(df.loc[df["role"] == "test", "user_id"])
        for tr, va in res.fold_users.values():
            assert tr.isdisjoint(test_users) and va.isdisjoint(test_users)


def test_same_folds_and_validation_rows_across_sets():
    df, tv, runs = _runs()
    base = runs["R0"][0]
    for name, (res, _) in runs.items():
        assert res.oof[["order_id", "fold", "t", "user_id"]].equals(base.oof[["order_id", "fold", "t", "user_id"]]), name
        assert res.oof["correct"].equals(base.oof["correct"]), name
        for f in range(5):
            assert res.fold_users[f] == base.fold_users[f], f"the training / validation students of {name} fold {f} differ"
    assert len(base.oof) == len(tv) and base.oof["order_id"].is_unique


if __name__ == "__main__":
    tests = [test_feature_set_column_names, test_no_test_rows, test_same_folds_and_validation_rows_across_sets]
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            print(f"FAIL {t.__name__}: {e}")
            raise
    print(f"\nAll {len(tests)} tests passed")
