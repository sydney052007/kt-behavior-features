"""Features of R0d and R1. This file only builds features; it does not run models.

    R0d = R0_FEATURES + item_diff (item difficulty) + last_correct
    R1  = R0d + 7 behavior features
          hint_rate, last_hint, mean_log_time, last_log_time,
          mean_log_att, last_log_att, scaffold_rate

All "history" features use only rows 1...t-1 of the same student and the same skill; the target row's own hint_count,
first_action, attempt_count, ms_first_response, overlap_time and bottom_hint never enter its own features.

Everything that needs training-set statistics (p1 and p99 of response time, per-item medians, the fill value for the first question, item difficulty)
is written as a function that takes the training rows, computes the statistics, and applies them to the rows to be encoded; it is run once in each CV fold
(make_fold_features); never compute it once on all of trainval and then split.
The existing R0 functions (features.py) are untouched.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from features import MAIN_PATH, OUT_PATH, R0_FEATURES, SEQ

# Smoothing parameter m of item difficulty (per skill, estimated from trainval by method of moments, fixed and not tuned)
ITEM_M = {"47": 5, "311": 20}
INNER_SPLITS = 5     # Item difficulty of the training rows: split the training students again into 5 groups
INNER_SEED = 42
TIME_CLIP_LOW_PCT = 1    # lower clipping percentile of response time (only training rows with raw ms > 0)
TIME_CLIP_PCT = 99       # upper clipping percentile of response time

R0D_FEATURES = R0_FEATURES + ["item_diff", "last_correct"]
BEHAVIOR_FEATURES = ["hint_rate", "last_hint", "mean_log_time", "last_log_time",
                     "mean_log_att", "last_log_att", "scaffold_rate"]
R1_FEATURES = R0D_FEATURES + BEHAVIOR_FEATURES

# Raw behavior columns used only in the "history" features (from main_s47_311.csv)
RAW_BEHAVIOR_COLS = ["problem_id", "hint_count", "first_action", "attempt_count", "ms_first_response"]
ID_COLS = ["user_id", "skill_id", "order_id", "t", "correct", "fold"]


# ---------------------------------------------------------------- loading

def load_r1_frame() -> pd.DataFrame:
    """Merge the raw behavior columns into features_r0.csv (one-to-one on user_id, skill_id, order_id)."""
    f = pd.read_csv(OUT_PATH, dtype={"skill_id": str})
    m = pd.read_csv(MAIN_PATH, usecols=["user_id", "skill_id", "order_id"] + RAW_BEHAVIOR_COLS,
                    dtype={"skill_id": str})
    out = f.merge(m, on=["user_id", "skill_id", "order_id"], how="left", validate="one_to_one")
    assert len(out) == len(f) and out[RAW_BEHAVIOR_COLS].notna().all().all()
    return out.sort_values(SEQ + ["order_id"]).reset_index(drop=True)


def _check_sorted(df: pd.DataFrame) -> None:
    """History features rely on the row order within a groupby, so the input must be sorted by (user_id, skill_id, order_id) and t must be complete."""
    keys = df[SEQ + ["order_id"]].reset_index(drop=True)
    assert keys.equals(keys.sort_values(SEQ + ["order_id"]).reset_index(drop=True)), "input is not sorted"
    assert (df.groupby(SEQ).cumcount() + 1 == df["t"]).all(), "sequence is incomplete (t does not match the row order)"


# ---------------------------------------------------------------- training-set statistics

def _row_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Each row's own behavior signals (no history). They are only shifted / accumulated into "later rows" afterwards."""
    return pd.DataFrame({
        "hint_flag": (df["hint_count"] > 0).astype(float),      # asked for a hint
        "scaffold_flag": (df["first_action"] == 2).astype(float),  # first_action=2 = asked for scaffolding (inferred)
        "log_att": np.log1p(df["attempt_count"]),
    }, index=df.index)


def _std_time(df: pd.DataFrame, p1: float, p99: float, item_log_median: pd.Series) -> pd.Series:
    """Standardized response time: <=0 marked missing -> clipped to the training [p1, p99] -> log -> minus the item's training-set log median.
    Missing (<=0, or the item never appeared in the training set so it has no median) returns NaN, which is filled with the training mean later."""
    ms = df["ms_first_response"].astype(float)
    valid = ms > 0
    logt = np.log(ms.where(valid).clip(lower=p1, upper=p99))
    return logt - df["problem_id"].map(item_log_median)


def fit_stats(train: pd.DataFrame) -> dict:
    """Statistics computed from "training rows" only: p1, p99, per-item log response-time median, the fill value for the first question."""
    ms = train["ms_first_response"].astype(float)
    p1 = float(np.percentile(ms[ms > 0], TIME_CLIP_LOW_PCT))
    p99 = float(np.percentile(ms[ms > 0], TIME_CLIP_PCT))
    logt = np.log(ms.where(ms > 0).clip(lower=p1, upper=p99))      # the item medians are computed from the clipped values
    item_log_median = logt.groupby(train["problem_id"]).median()   # NaN is skipped automatically

    sig = _row_signals(train)
    std_t = _std_time(train, p1, p99, item_log_median)
    fills = {                                  # fill value at t=1 for rate-type / previous-question-type features = training-set mean
        "last_correct": float(train["correct"].mean()),
        "hint": float(sig["hint_flag"].mean()),
        "scaffold": float(sig["scaffold_flag"].mean()),
        "log_att": float(sig["log_att"].mean()),
        "log_time": float(std_t.mean()),       # mean of the standardized training rows (missing skipped)
    }
    return {"p1": p1, "p99": p99, "item_log_median": item_log_median, "fills": fills}


# ---------------------------------------------------------------- item difficulty

def item_diff_encode(train: pd.DataFrame, rows: pd.DataFrame, m_map: dict = None) -> pd.Series:
    """Compute the item difficulty of rows from the answers in train: (number correct + m*p_bar) / (number of answers + m).
    p_bar = overall correct rate of that skill in train (row-weighted); m is fixed per skill; an item never seen = p_bar.
    m_map: optional, {skill: m}; the default (None) uses ITEM_M. Only the m-sensitivity experiment passes other values."""
    m_map = ITEM_M if m_map is None else m_map
    p_bar = train.groupby("skill_id")["correct"].mean()
    stat = train.groupby(["skill_id", "problem_id"])["correct"].agg(k="sum", n="size")
    idx = pd.MultiIndex.from_frame(rows[["skill_id", "problem_id"]])
    k = stat["k"].reindex(idx).fillna(0).to_numpy()
    n = stat["n"].reindex(idx).fillna(0).to_numpy()
    m = rows["skill_id"].map(m_map).to_numpy(float)
    p = rows["skill_id"].map(p_bar).to_numpy(float)
    return pd.Series((k + m * p) / (n + m), index=rows.index)


def inner_groups(train: pd.DataFrame) -> np.ndarray:
    """Split the training students into 5 more groups (grouped by user_id, shuffle + fixed seed) and return the group 0-4 of each row."""
    gkf = GroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=INNER_SEED)
    grp = np.full(len(train), -1)
    for g, (_, va_idx) in enumerate(gkf.split(train, groups=train["user_id"])):
        grp[va_idx] = g
    assert (grp >= 0).all()
    return grp


def item_diff_train_oof(train: pd.DataFrame, m_map: dict = None) -> pd.Series:
    """Item difficulty of the training rows: each row uses only the answers of students in "the other 4 groups", not its own group (and no leave-one-out).
    m_map: same as item_diff_encode (default ITEM_M)."""
    grp = inner_groups(train)
    out = pd.Series(np.nan, index=train.index)
    for g in range(INNER_SPLITS):
        mask = grp == g
        out[mask] = item_diff_encode(train[~mask], train[mask], m_map)
    assert out.notna().all()
    return out


# ---------------------------------------------------------------- features

def _hist_mean(df: pd.DataFrame, x: pd.Series) -> pd.Series:
    """Mean of rows 1...t-1 (cumulative sum minus the row itself, divided by t-1); t=1 has no history -> NaN."""
    cum = x.groupby([df["user_id"], df["skill_id"]]).cumsum()
    n_prev = (df["t"] - 1).astype(float)
    return ((cum - x) / n_prev.where(n_prev > 0))


def _last(df: pd.DataFrame, x: pd.Series) -> pd.Series:
    """Value of the previous row (same student, same skill); t=1 -> NaN."""
    return x.groupby([df["user_id"], df["skill_id"]]).shift(1)


def transform(df: pd.DataFrame, stats: dict, item_diff: pd.Series) -> pd.DataFrame:
    """Compute the R1 features of every row of df from the already computed training-set statistics (R0d is a subset of it).

    item_diff is provided by the caller (training rows use item_diff_train_oof, validation rows use item_diff_encode).
    Missing values without history (t=1) are always filled with the training-set mean.
    """
    _check_sorted(df)
    fills = stats["fills"]
    sig = _row_signals(df)
    # Fill missing standardized times with the training mean first, then compute the history mean / previous row
    std_t = _std_time(df, stats["p1"], stats["p99"], stats["item_log_median"]).fillna(fills["log_time"])

    out = df[ID_COLS].copy()
    out["log1p_c"], out["log1p_w"] = df["log1p_c"], df["log1p_w"]       # existing R0 features (count type; 0 at t=1)
    out["skill_311"], out["has_history"] = df["skill_311"], df["has_history"]
    out["item_diff"] = item_diff
    out["last_correct"] = _last(df, df["correct"].astype(float)).fillna(fills["last_correct"])

    out["hint_rate"] = _hist_mean(df, sig["hint_flag"]).fillna(fills["hint"])
    out["last_hint"] = _last(df, sig["hint_flag"]).fillna(fills["hint"])
    out["mean_log_time"] = _hist_mean(df, std_t).fillna(fills["log_time"])
    out["last_log_time"] = _last(df, std_t).fillna(fills["log_time"])
    out["mean_log_att"] = _hist_mean(df, sig["log_att"]).fillna(fills["log_att"])
    out["last_log_att"] = _last(df, sig["log_att"]).fillna(fills["log_att"])
    out["scaffold_rate"] = _hist_mean(df, sig["scaffold_flag"]).fillna(fills["scaffold"])
    return out


def make_fold_features(train: pd.DataFrame, val: pd.DataFrame, m_map: dict = None):
    """One CV fold: the features of the training rows and of the validation rows. All statistics are computed from train.

    Returns (train_feat, val_feat, stats). Test students are never touched here: any row with role != trainval raises an error.
    m_map: optional, smoothing parameter of item difficulty {skill: m}; default None = ITEM_M (existing behavior unchanged).
    """
    for name, d in [("train", train), ("val", val)]:
        assert (d["role"] == "trainval").all(), f"{name} contains rows with role != trainval (test must not be touched)"
    assert set(train["user_id"]).isdisjoint(set(val["user_id"])), "training and validation students overlap"

    stats = fit_stats(train)
    train_feat = transform(train, stats, item_diff_train_oof(train, m_map))
    val_feat = transform(val, stats, item_diff_encode(train, val, m_map))
    return train_feat, val_feat, stats
