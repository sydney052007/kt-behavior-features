"""Descriptive-statistics table of the 13 features of R0d / R1 (the "feature list / preprocessing table" of the report).

One row per feature: definition, type, range (min, max), mean, standard deviation, correlation with correct, missing or fill rule,
and how many rows are actually "fill values / default values".

How the statistics are computed: as for the models, the 5-fold validation rows are used. The training statistics of each fold (p1, p99, item response-time medians,
fill values, item_diff) are computed only from that fold's training rows and applied to that fold's validation rows; the validation rows of the 5 folds together are
the 30,516 rows of trainval, and the descriptive statistics are computed on these 30,516 rows.

Data range: only role == "trainval". load_r1_frame() reads all rows of features_r0.csv (including test),
so the first thing after loading is keeping only trainval, with an assert; make_fold_features checks again later.
The output is aggregates only (13 rows), with no student-level or item-level data.

Usage (from the repository root):
    python3 src/report/report_features_r1.py
Output: results/01_preprocessing/r1_feature_stats.csv (and a short summary is printed)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # src/
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
import features_r1 as fr  # noqa: E402
from features_r1 import R1_FEATURES, load_r1_frame, make_fold_features  # noqa: E402

OUT_CSV = "results/01_preprocessing/r1_feature_stats.csv"
N_TRAINVAL = 30516

# Feature descriptions: (group, type, definition, missing / fill rule). The content corresponds to src/featurize/features.py and src/featurize/features_r1.py.
SPEC = {
    "log1p_c": ("R0", "count (log)", "log1p(number of earlier correct answers of the same student on the same skill)", "t=1 has no history -> count 0; value 0 (not a fill)"),
    "log1p_w": ("R0", "count (log)", "log1p(number of earlier wrong answers of the same student on the same skill)", "t=1 has no history -> count 0; value 0 (not a fill)"),
    "skill_311": ("R0", "0/1", "skill 311 = 1; skill 47 = 0", "no missing values"),
    "has_history": ("R0", "0/1", "t > 1 (at least 1 earlier question)", "no missing values; 0 at t=1"),
    "item_diff": ("R0d", "ratio", "item difficulty = (number correct + m·p̄)/(number of answers + m); m: skill 47 = 5; 311 = 20; p̄ = training-set correct rate of that skill",
                  "training rows use the inner 5-fold (student grouping); validation rows use the whole training set; an item of a validation row not seen in the training set -> p̄"),
    "last_correct": ("R0d", "0/1 (a ratio after filling)", "whether the previous question was answered correctly", "t=1 -> training-set mean correct rate"),
    "hint_rate": ("R1", "ratio", "share of earlier questions with a hint request (hint_count>0)", "t=1 -> training-set share of hint requests"),
    "last_hint": ("R1", "0/1 (a ratio after filling)", "whether the previous question had a hint request", "t=1 -> training-set share of hint requests"),
    "mean_log_time": ("R1", "standardized time", "mean standardized response time of earlier questions", "t=1 -> training-set mean standardized time; a missing single-question time is first filled with the same mean"),
    "last_log_time": ("R1", "standardized time", "standardized response time of the previous question", "t=1 -> training-set mean standardized time; a missing single-question time is first filled with the same mean"),
    "mean_log_att": ("R1", "log count", "mean of log1p(attempt count) of earlier questions", "t=1 -> training-set mean of log1p(attempt count)"),
    "last_log_att": ("R1", "log count", "log1p(attempt count) of the previous question", "t=1 -> training-set mean of log1p(attempt count)"),
    "scaffold_rate": ("R1", "ratio", "share of earlier questions with first_action = 2 (asked for scaffolding)", "t=1 -> training-set share"),
}
TIME_NOTE = ("standardized time = raw ms <= 0 marked missing -> clipped to the training-set [p1, p99] -> log -> minus the item's training-set log median")
# features that use a fill value at t=1 (all rows with has_history == 0 are fill values)
T1_FILLED = {"last_correct", "hint_rate", "last_hint", "mean_log_time", "last_log_time",
             "mean_log_att", "last_log_att", "scaffold_rate"}


def load_trainval() -> pd.DataFrame:
    """Right after loading keep only trainval (test takes part in no statistic), confirmed with an assert."""
    df = load_r1_frame()
    tv = df[df["role"] == "trainval"].reset_index(drop=True)
    del df
    assert_trainval_only(tv)
    return tv


def assert_trainval_only(tv: pd.DataFrame) -> None:
    assert (tv["role"] == "trainval").all(), "contains rows with role != trainval (test must not be touched)"
    assert tv["fold"].between(0, 4).all(), "fold is not in 0-4"


def build_table(tv: pd.DataFrame) -> pd.DataFrame:
    """For each of the 5 folds compute the statistics from the training rows and the features of the validation rows; after merging, compute the descriptive statistics of the 13 features."""
    assert_trainval_only(tv)
    vals, n_unseen, n_time_missing, n_clip_hi, n_clip_lo, p1s, p99s = [], 0, 0, 0, 0, [], []
    for k in range(5):
        tr, va = tv[tv["fold"] != k], tv[tv["fold"] == k]
        _, vf, st = make_fold_features(tr, va)          # role and non-overlapping students are checked again internally
        vals.append(vf)
        # fill of item_diff: the (skill, item) of the validation row did not appear in the training set
        seen = set(zip(tr["skill_id"], tr["problem_id"]))
        n_unseen += sum((s, p) not in seen for s, p in zip(va["skill_id"], va["problem_id"]))
        # missing standardized time (ms <= 0 or the item has no training-set median) and clipping shares
        s_t = fr._std_time(va, st["p1"], st["p99"], st["item_log_median"])
        ms = va["ms_first_response"]
        n_time_missing += int(s_t.isna().sum())
        n_clip_hi += int((ms > st["p99"]).sum())
        n_clip_lo += int(((ms > 0) & (ms < st["p1"])).sum())
        p1s.append(st["p1"]); p99s.append(st["p99"])
    o = pd.concat(vals, ignore_index=True)
    assert len(o) == len(tv) == N_TRAINVAL
    n = len(o)
    n_t1 = int((o["has_history"] == 0).sum())

    rows = []
    for f in R1_FEATURES:
        grp, typ, definition, rule = SPEC[f]
        x = o[f]
        if f in T1_FILLED:
            n_filled = n_t1
        elif f == "item_diff":
            n_filled = n_unseen
        else:
            n_filled = 0
        note = ""
        if f.endswith("log_time"):
            note = (f"{TIME_NOTE}; single-question time missing in validation rows {n_time_missing / n:.2%}; clipped at p99 {n_clip_hi / n:.2%}; "
                    f"clipped at p1 {n_clip_lo / n:.2%}; p1 over the folds = {min(p1s):.0f}–{max(p1s):.0f} ms; "
                    f"p99 = {min(p99s):.0f}–{max(p99s):.0f} ms")
        rows.append(dict(feature=f, group=grp, type=typ, definition=definition, min=x.min(), max=x.max(),
                         mean=x.mean(), std=x.std(), corr_correct=x.corr(o["correct"]), n_rows=n,
                         n_missing_after_fill=int(x.isna().sum()), n_filled_or_default=n_filled,
                         share_filled=n_filled / n, fill_rule=rule, note=note))
    return pd.DataFrame(rows)


def main() -> None:
    tv = load_trainval()
    table = build_table(tv)
    table.to_csv(OUT_CSV, index=False)
    print(f"input rows: role == trainval, {len(tv):,} rows in total (test rows dropped, asserted in the code); "
          f"{len(table)} features -> {OUT_CSV}")
    show = table[["feature", "group", "min", "max", "mean", "std", "corr_correct", "n_filled_or_default"]]
    print(show.round(4).to_string(index=False))
    print(f"\nrows with t=1 (has_history == 0): {int((tv['t'] == 1).sum()):,}")


if __name__ == "__main__":
    main()
