"""R1r: R1 + 4 behavior features "relative to the item average".
Note: R1r is a post-hoc variant designed after seeing the R1 results (only the criterion was fixed in advance; see run_r1r.py).

Motivation: the hint rate and the number of attempts of an item depend on the item itself. Subtract "the average behavior of the other students on this item"
from the student's behavior in this row to get a signal of "more or less than usual for this item", then take the history mean and the previous row.

Item statistics (computed only from the answers of "other students"; smoothed in the same way as item_diff):
    item_hint(item) = (sum hint_flag + m * h_bar_skill) / (n + m)         hint_flag = (hint_count > 0)
    item_att(item)  = (sum log1p(attempt_count) + m * a_bar_skill) / (n + m)
    m reuses ITEM_M (skill 47 -> 5, 311 -> 20), fixed and not tuned; h_bar_skill, a_bar_skill = mean of that skill in the reference set;
    an item never seen = the skill mean.
    Reference set: training rows = "the other 4 groups" of the same inner grouping (the same inner_groups as item_diff);
                   validation rows = the whole training set.
Per-row signals: rel_hint_row = hint_flag - item_hint(the row's item); rel_att_row = log1p(attempt_count) - item_att(the row's item).
4 new features (only rows 1...t-1; reusing _hist_mean and _last):
    rel_hint_mean, rel_hint_last, rel_att_mean, rel_att_last
For the first question (no history), fill with "the mean of rel_*_row over the training rows".

The target row's own hint_count and attempt_count appear only in the features of the rows "after" it;
its own item_hint / item_att also exclude the group of students it belongs to (inner grouping).
features.py and features_r1.py are untouched; the existing 13 features of R1 are produced directly by make_fold_features.
"""
import pandas as pd

import numpy as np

from features_r1 import (ITEM_M, INNER_SPLITS, R0D_FEATURES, R1_FEATURES, _hist_mean, _last,
                         inner_groups, make_fold_features)

REL_FEATURES = ["rel_hint_mean", "rel_hint_last", "rel_att_mean", "rel_att_last"]
R1R_FEATURES = R1_FEATURES + REL_FEATURES          # 17 features
R0D_REL_FEATURES = R0D_FEATURES + REL_FEATURES     # 10 features (for diagnosis)


def _hint_att(df: pd.DataFrame) -> pd.DataFrame:
    """Per-row signals: hint_flag = (hint_count > 0); log_att = log1p(attempt_count)."""
    return pd.DataFrame({"hint_flag": (df["hint_count"] > 0).astype(float),
                         "log_att": np.log1p(df["attempt_count"].astype(float))}, index=df.index)


def item_stats_encode(ref: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """From the answers in ref, compute item_hint and item_att (smoothed means) of the item of every row in rows."""
    sig = _hint_att(ref)
    out = {}
    for col, name in [("hint_flag", "item_hint"), ("log_att", "item_att")]:
        d = pd.DataFrame({"skill_id": ref["skill_id"].to_numpy(), "problem_id": ref["problem_id"].to_numpy(),
                          "v": sig[col].to_numpy()})
        skill_mean = d.groupby("skill_id")["v"].mean()                      # h_bar_skill / a_bar_skill (row-weighted)
        stat = d.groupby(["skill_id", "problem_id"])["v"].agg(s="sum", n="size")
        idx = pd.MultiIndex.from_frame(rows[["skill_id", "problem_id"]])
        s = stat["s"].reindex(idx).fillna(0).to_numpy()                     # an item never seen: s = n = 0
        n = stat["n"].reindex(idx).fillna(0).to_numpy()
        m = rows["skill_id"].map(ITEM_M).to_numpy(float)
        mean = rows["skill_id"].map(skill_mean).to_numpy(float)
        out[name] = (s + m * mean) / (n + m)                                # when n = 0 this equals the skill mean exactly
    return pd.DataFrame(out, index=rows.index)


def item_stats_train_oof(train: pd.DataFrame) -> pd.DataFrame:
    """item_hint and item_att of the training rows: each row only uses students of "the other 4 groups" (the same inner grouping as item_diff)."""
    grp = inner_groups(train)
    parts = []
    for g in range(INNER_SPLITS):
        mask = grp == g
        parts.append(item_stats_encode(train[~mask], train[mask]))
    return pd.concat(parts).loc[train.index]


def _rel_features(df: pd.DataFrame, items: pd.DataFrame, fills: dict) -> pd.DataFrame:
    """Compute the 4 new features of df from the item statistics (df must already be sorted by user_id, skill_id, order_id)."""
    sig = _hint_att(df)
    rel_hint_row = sig["hint_flag"] - items["item_hint"]
    rel_att_row = sig["log_att"] - items["item_att"]
    out = pd.DataFrame(index=df.index)
    out["rel_hint_mean"] = _hist_mean(df, rel_hint_row).fillna(fills["rel_hint"])
    out["rel_hint_last"] = _last(df, rel_hint_row).fillna(fills["rel_hint"])
    out["rel_att_mean"] = _hist_mean(df, rel_att_row).fillna(fills["rel_att"])
    out["rel_att_last"] = _last(df, rel_att_row).fillna(fills["rel_att"])
    return out


def make_fold_features_r1r(train: pd.DataFrame, val: pd.DataFrame):
    """One CV fold: the 13 features of R1 + 4 new features. All statistics are computed from train; test rows raise an error directly.

    Returns (train_feat, val_feat, stats); stats has an extra rel_fills (the fill values of the first question).
    """
    train_feat, val_feat, stats = make_fold_features(train, val)    # already asserted: no test rows, students do not overlap
    tr_items = item_stats_train_oof(train)
    va_items = item_stats_encode(train, val)

    # fill value of the first question = mean of rel_*_row over the training rows
    sig = _hint_att(train)
    fills = {"rel_hint": float((sig["hint_flag"] - tr_items["item_hint"]).mean()),
             "rel_att": float((sig["log_att"] - tr_items["item_att"]).mean())}

    train_feat = train_feat.join(_rel_features(train, tr_items, fills))
    val_feat = val_feat.join(_rel_features(val, va_items, fills))
    return train_feat, val_feat, {**stats, "rel_fills": fills}
