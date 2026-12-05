"""Causal feature pipeline (R0).

Sequence = (user_id, skill_id); position t = rank after sorting by order_id (starting at 1);
the dataset's own opportunity_original is not used (the repeated records of 8 students inflate it).

R0 model features:
    log1p_c     log1p(number of earlier correct answers)
    log1p_w     log1p(number of earlier wrong answers)
    skill_311   skill 311 = 1, skill 47 = 0 (one shared model, no skill interaction)
    has_history t > 1

t itself is kept as a column (for the position-bucket evaluation) but is **not** a model feature:
t duplicates the information of c + w (t = c + w + 1), so t is only a column and does not enter the model; the model uses log1p_c and log1p_w.
The raw count columns c and w (non-log versions) are also kept,
for debugging and later ablations.

Every feature may only use rows 1...t-1 of the same student and the same skill (all main questions; make_subset.py
has already dropped the multi-skill rows and scaffolding rows) - this pipeline itself drops no rows, and prints a check "dropped 0 rows".
"""
import numpy as np
import pandas as pd

SEQ = ["user_id", "skill_id"]  # grouping key of a sequence

# The columns that really go into the model for R0; position t and the raw counts c/w are only helper columns and are not included.
R0_FEATURES = ["log1p_c", "log1p_w", "skill_311", "has_history"]

MAIN_PATH = "data/interim/main_s47_311.csv"
SPLIT_PATH = "data/interim/split_users.csv"
OUT_PATH = "data/interim/features_r0.csv"


def load_main(path: str = MAIN_PATH) -> pd.DataFrame:
    """Read main_s47_311.csv, keep only the columns the feature pipeline needs, and turn skill_id into a string."""
    df = pd.read_csv(path, usecols=["order_id", "user_id", "skill_id", "original", "correct"],
                      low_memory=False)
    df["skill_id"] = df["skill_id"].astype(str)

    # Preconditions of the pipeline input: a single skill 47/311, all main questions (original==1).
    # make_subset.py has already dropped the multi-skill and scaffolding rows; this only checks and does not drop again.
    n_before = len(df)
    bad = (~df["skill_id"].isin({"47", "311"})) | (df["original"] != 1)
    assert not bad.any(), f"Input violates the preconditions of main_s47_311.csv: {bad.sum()} rows are not main questions of a single skill 47/311"
    print(f"[features] input {n_before:,} rows, all main questions of a single skill 47/311 -> this step drops 0 rows")

    assert df["order_id"].is_unique, "order_id should be unique (confirmed by EDA), otherwise the rank has ties"
    return df.drop(columns="original")


def add_position(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by order_id and compute the rank t within each sequence (starting at 1)."""
    df = df.sort_values(SEQ + ["order_id"]).reset_index(drop=True)
    df["t"] = df.groupby(SEQ).cumcount() + 1
    return df


def add_r0_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the R0 features. The input must already have gone through add_position (t with order_id sorted).

    c and w are computed from the within-sequence cumulative sums of "correct" and "wrong" separately,
    then each subtracts the current row itself - the two are computed independently, not derived from each other,
    so the later identity c + w == t - 1 is a real check that can catch errors, not a tautology.
    """
    # cumsum accumulates in "the current row order of df", not by the value of order_id;
    # if the input was not sorted first, the computed c/w would be a wrong history (even crossing into another sequence).
    # So first confirm here that the input is sorted by (user_id, skill_id, order_id).
    key_cols = SEQ + ["order_id"]
    sorted_keys = df[key_cols].sort_values(key_cols).reset_index(drop=True)
    actual_keys = df[key_cols].reset_index(drop=True)
    assert sorted_keys.equals(actual_keys), (
        "The input of add_r0_features must first be sorted by (user_id, skill_id, order_id)"
        " (for example call add_position first), otherwise cumsum will be wrong"
    )

    df = df.copy()
    df["wrong"] = 1 - df["correct"]

    # Accumulate "including the current row", then subtract the current row itself -> only the history of rows 1...t-1 remains.
    # This step is the key to causality: never forget to subtract df["correct"] / df["wrong"].
    cum_correct_incl = df.groupby(SEQ)["correct"].cumsum()
    cum_wrong_incl = df.groupby(SEQ)["wrong"].cumsum()
    df["c"] = cum_correct_incl - df["correct"]
    df["w"] = cum_wrong_incl - df["wrong"]

    df["log1p_c"] = np.log1p(df["c"])
    df["log1p_w"] = np.log1p(df["w"])
    df["skill_311"] = (df["skill_id"] == "311").astype(int)
    df["has_history"] = (df["t"] > 1).astype(int)

    return df.drop(columns="wrong")


def attach_split(df: pd.DataFrame, path: str = SPLIT_PATH) -> pd.DataFrame:
    """Merge in role/fold of split_users.csv. Never rerun make_split.py."""
    split = pd.read_csv(path)
    out = df.merge(split, on="user_id", how="left")
    assert out["role"].notna().all(), "A student is missing from split_users.csv; this should not happen"
    assert len(out) == len(df)
    return out


def summarize(df: pd.DataFrame) -> None:
    """Print aggregate statistics only (row counts, quantiles, number of rows with has_history==0); no student-level rows."""
    print(f"\n[summary] total rows {len(df):,} | sequences {df.groupby(SEQ).ngroups:,}")
    print("  rows per role:", df["role"].value_counts().to_dict())

    cols = ["t", "c", "w", "log1p_c", "log1p_w", "skill_311", "has_history"]
    q = df[cols].quantile([0, .25, .5, .75, .9, .99, 1.0])
    print("\n  quantiles of each feature:")
    print(q.to_string())

    n_no_hist = int((df["has_history"] == 0).sum())
    print(f"\n  rows with has_history == 0: {n_no_hist:,} (expected 2,186, the number of sequences)")


def main() -> None:
    df = load_main()
    df = add_position(df)
    df = add_r0_features(df)
    df = attach_split(df)

    out_cols = ["user_id", "skill_id", "order_id", "t", "correct", "role", "fold",
                "c", "w", "log1p_c", "log1p_w", "skill_311", "has_history"]
    df = df[out_cols].sort_values(SEQ + ["order_id"]).reset_index(drop=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"[features] wrote {OUT_PATH} ({len(df):,} rows)")

    summarize(df)


if __name__ == "__main__":
    main()
