"""Grouping and features of the cross-school 5-fold (rules: "Protocol" section of README.md).

    Grouping: on trainval, schools that share the same student_class_id or teacher_id are merged into one group (union-find),
              then GroupKFold(n_splits=5) (no shuffle, deterministic) splits the folds by group.
              "school -> group -> fold" is stored in data/split_groups.csv (untracked; not regenerated once saved).
    Features: R0d / R1 reuse features_r1.py (unchanged); the only difference is that the inner 5-fold used for the item_diff of the training rows
              is grouped by "group" (originally by user_id), so rows of the same group do not provide item difficulty to each other.
Test students are never touched here: only rows with role == trainval are read.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # src/
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
import features_r1 as fr  # noqa: E402
from features_r1 import INNER_SEED, INNER_SPLITS, item_diff_encode, load_r1_frame

GROUPS_PATH = "data/split_groups.csv"          # the columns are only school_id, group_id, fold
ORG_COLS = ["school_id", "teacher_id", "student_class_id"]
KEY = ["user_id", "skill_id", "order_id"]
N_FOLDS = 5
MAX_GROUP_SHARE = 0.40                         # the largest group exceeds 40% of the trainval rows -> stop and report
MIN_GROUPS = 5


def load_trainval_with_org() -> pd.DataFrame:
    """trainval rows (test is never read in) + school_id, teacher_id, student_class_id."""
    df = load_r1_frame()
    tv = df[df["role"] == "trainval"].reset_index(drop=True)
    assert (tv["role"] == "trainval").all() and len(tv) == 30516
    org = pd.read_csv(fr.MAIN_PATH, usecols=KEY + ORG_COLS, dtype={"skill_id": str})
    out = tv.merge(org, on=KEY, how="left", validate="one_to_one")
    assert len(out) == len(tv) and out[ORG_COLS].notna().all().all()
    return out


def build_groups(tv: pd.DataFrame) -> pd.Series:
    """union-find: schools that share the same class or teacher are merged into one group. Returns school_id -> group_id.

    group_id is numbered 0... in increasing order of the "smallest school_id in the group", so the numbering is deterministic.
    """
    schools = sorted(tv["school_id"].unique())
    parent = {s: s for s in schools}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for col in ["student_class_id", "teacher_id"]:
        for _, g in tv.groupby(col)["school_id"]:
            s = g.unique()
            for other in s[1:]:
                ra, rb = find(s[0]), find(other)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    roots = sorted({find(s) for s in schools})
    gid = {r: i for i, r in enumerate(roots)}
    return pd.Series({s: gid[find(s)] for s in schools}, name="group_id")


def assign_group_folds(tv: pd.DataFrame, school_to_group: pd.Series) -> pd.Series:
    """GroupKFold(n_splits=5) (no shuffle) splits by group; returns group_id -> fold."""
    grp = tv["school_id"].map(school_to_group)
    fold = {}
    for k, (_, va) in enumerate(GroupKFold(n_splits=N_FOLDS).split(tv, groups=grp)):
        for g in grp.iloc[va].unique():
            fold[g] = k
    return pd.Series(fold, name="fold")


def load_xschool_frame() -> pd.DataFrame:
    """trainval rows + group grp + cross-school fold.

    The column fold is replaced by the cross-school fold (so run_cv can use it directly); the original student-based fold is kept as student_fold.
    """
    tv = load_trainval_with_org()
    groups = pd.read_csv(GROUPS_PATH)
    assert list(groups.columns) == ["school_id", "group_id", "fold"]
    out = tv.merge(groups, on="school_id", how="left", validate="many_to_one", suffixes=("", "_x"))
    assert out["group_id"].notna().all()
    out = out.rename(columns={"fold": "student_fold"})
    out["fold"] = out["fold_x"].astype(int)
    out["grp"] = out["group_id"].astype(int)
    return out.drop(columns=["fold_x", "group_id"])


# ---------------------------------------------------------------- features: inner fold by group

def inner_groups_by_group(train: pd.DataFrame) -> np.ndarray:
    """Split the training rows into 5 inner groups ("group" as the grouping, shuffle + fixed seed); one group never spans inner folds."""
    gkf = GroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=INNER_SEED)
    inner = np.full(len(train), -1)
    for g, (_, va_idx) in enumerate(gkf.split(train, groups=train["grp"])):
        inner[va_idx] = g
    assert (inner >= 0).all()
    return inner


def item_diff_train_oof_groups(train: pd.DataFrame, inner: np.ndarray) -> pd.Series:
    """Item difficulty of the training rows: each row uses only the answers of "the other 4 groups" of the inner grouping (same algorithm as features_r1, only the grouping differs)."""
    out = pd.Series(np.nan, index=train.index)
    for g in range(INNER_SPLITS):
        mask = inner == g
        out[mask] = item_diff_encode(train[~mask], train[mask])
    assert out.notna().all()
    return out


def make_fold_features_xschool(train: pd.DataFrame, val: pd.DataFrame):
    """One cross-school fold: the 13 features of R1 (R0d is a subset). All statistics are computed from train; test rows raise an error directly.

    The only difference from features_r1.make_fold_features is that the inner grouping is by group. Returns (train_feat, val_feat, stats).
    """
    for name, d in [("train", train), ("val", val)]:
        assert (d["role"] == "trainval").all(), f"{name} contains rows with role != trainval (test must not be touched)"
    assert set(train["grp"]).isdisjoint(set(val["grp"])), "the groups of training and validation overlap"
    assert set(train["user_id"]).isdisjoint(set(val["user_id"])), "training and validation students overlap"

    stats = fr.fit_stats(train)
    train_feat = fr.transform(train, stats, item_diff_train_oof_groups(train, inner_groups_by_group(train)))
    val_feat = fr.transform(val, stats, item_diff_encode(train, val))     # validation rows: the whole training set; never seen = p_bar
    return train_feat, val_feat, stats
