"""Causality tests of the R0 feature pipeline.

pytest is not installed in the environment, so these are written as ordinary functions + assert and can be run directly with
    python3 tests/featurize/test_features.py
(at the end of the file all test_* functions are called and PASS/FAIL is printed),
but the function names still follow the pytest convention, so pytest can pick them up if it is installed later.

All three tests recompute in memory with src.features and do not read features_r0.csv,
so what is tested is the feature function itself, not a file produced by some run.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from features import SEQ, add_position, add_r0_features, load_main  # noqa: E402

FEAT_COLS = ["c", "w", "log1p_c", "log1p_w", "skill_311", "has_history"]


def _base_df() -> pd.DataFrame:
    """load_main + add_position; afterwards each test does what it needs (for example flipping a row)."""
    return add_position(load_main())


def test_first_row_of_each_sequence_has_zero_counts():
    """First row of every sequence (t==1): c and w are both 0, has_history is 0."""
    df = add_r0_features(_base_df())
    first = df[df["t"] == 1]
    assert len(first) == df.groupby(SEQ).ngroups  # every sequence has exactly one row with t==1
    assert (first["c"] == 0).all()
    assert (first["w"] == 0).all()
    assert (first["has_history"] == 0).all()


def test_order_id_strictly_increasing_within_sequence():
    """Within every sequence, order_id strictly increases with t (covers all sequences, not only a few sampled ones).

    This is the precondition for the cumsum of add_position / add_r0_features to be correct:
    if order_id is not strictly increasing within some sequence, the rank t does not equal the actual order of events.
    """
    df = _base_df()
    diffs = df.groupby(SEQ)["order_id"].diff()  # the first row of every sequence is NaN, then the difference from the previous row
    assert (diffs.dropna() > 0).all(), "some sequence has an order_id that does not strictly increase with t"
    # the number of NaN should be exactly the number of sequences (the first row of every sequence)
    assert diffs.isna().sum() == df.groupby(SEQ).ngroups


def test_counts_sum_to_t_minus_1():
    """For every row: c + w == t - 1 (c and w are computed independently, so this is a real identity check)."""
    df = add_r0_features(_base_df())
    assert (df["c"] + df["w"] == df["t"] - 1).all()
    assert df[FEAT_COLS + ["t"]].notna().all().all()
    # the t of every sequence is exactly 1..L, with no gaps or repeats
    for _, g in df.groupby(SEQ):
        assert sorted(g["t"]) == list(range(1, len(g) + 1))


def test_flipping_correct_is_causal():
    """Flip the correct of one row:
    - the row's own features do not change (features look only at "earlier" rows, not at itself)
    - rows of the same sequence with smaller t do not change at all
    - rows of the same sequence with larger t: c/w/log1p_c/log1p_w change, but t, has_history, skill_311 do not
    - other sequences (different user_id or different skill_id) do not change at all
    """
    base = _base_df()
    rng = np.random.default_rng(0)

    # Pick some sequences to flip: always one with length >= 10 (to make sure enough rows remain after the flip point),
    # then pick 3 more at random as a supplement.
    seq_lens = base.groupby(SEQ).size()
    fixed_seq = seq_lens[seq_lens >= 10].index[0]  # always pick one long sequence
    rest = seq_lens.index.drop(fixed_seq)
    extra_seqs = rest[rng.choice(len(rest), size=3, replace=False)]
    picked_seqs = [fixed_seq] + list(extra_seqs)

    for user_id, skill_id in picked_seqs:
        seq_mask = (base["user_id"] == user_id) & (base["skill_id"] == skill_id)
        seq_rows = base[seq_mask].sort_values("t")
        flip_t = int(seq_rows["t"].iloc[len(seq_rows) // 2])  # flip the row in the middle of the sequence
        flip_order_id = int(seq_rows.loc[seq_rows["t"] == flip_t, "order_id"].iloc[0])

        before = add_r0_features(base)
        flipped_raw = base.copy()
        row_idx = flipped_raw.index[flipped_raw["order_id"] == flip_order_id][0]
        flipped_raw.loc[row_idx, "correct"] = 1 - flipped_raw.loc[row_idx, "correct"]
        after = add_r0_features(flipped_raw)

        b = before.set_index("order_id")
        a = after.set_index("order_id")

        # the row itself: features do not change (the correct column itself of course changed, but it is not a "feature")
        own_before, own_after = b.loc[flip_order_id], a.loc[flip_order_id]
        for col in FEAT_COLS:
            assert own_before[col] == own_after[col], f"{col} of the row itself should not change because its own correct was flipped"

        # rows of the same sequence with smaller t: no change at all
        earlier_order_ids = seq_rows.loc[seq_rows["t"] < flip_t, "order_id"]
        for oid in earlier_order_ids:
            for col in FEAT_COLS:
                assert b.loc[oid, col] == a.loc[oid, col], f"{col} of order_id={oid} should not be affected by a row flipped later"

        # rows of the same sequence with larger t: c/w/log1p_c/log1p_w must change, t/has_history/skill_311 stay the same
        later_order_ids = seq_rows.loc[seq_rows["t"] > flip_t, "order_id"]
        assert len(later_order_ids) > 0, "the chosen flip point must leave at least one row after it, to verify that 'later rows change'"
        for oid in later_order_ids:
            delta_c = a.loc[oid, "c"] - b.loc[oid, "c"]
            delta_w = a.loc[oid, "w"] - b.loc[oid, "w"]
            assert {delta_c, delta_w} == {1, -1} or {delta_c, delta_w} == {-1, 1}, (
                f"c/w of order_id={oid} should change by exactly one +1 and one -1 (because an earlier correct/wrong answer was flipped)"
            )
            assert b.loc[oid, "t"] == a.loc[oid, "t"]
            assert b.loc[oid, "has_history"] == a.loc[oid, "has_history"]
            assert b.loc[oid, "skill_311"] == a.loc[oid, "skill_311"]

        # other sequences: no change at all
        other_order_ids = base.loc[~seq_mask, "order_id"]
        sample_other = other_order_ids.sample(n=min(500, len(other_order_ids)), random_state=0)
        for oid in sample_other:
            for col in FEAT_COLS:
                assert b.loc[oid, col] == a.loc[oid, col], f"order_id={oid} of another sequence should not be affected by this flip"


if __name__ == "__main__":
    tests = [test_first_row_of_each_sequence_has_zero_counts,
             test_order_id_strictly_increasing_within_sequence,
             test_counts_sum_to_t_minus_1,
             test_flipping_correct_is_causal]
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            print(f"FAIL {t.__name__}: {e}")
            raise
    print(f"\nAll {len(tests)} tests passed")
