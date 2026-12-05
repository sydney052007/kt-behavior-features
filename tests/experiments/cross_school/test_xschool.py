"""Tests of the cross-school 5-fold. Run directly with python3 tests/experiments/cross_school/test_xschool.py.

Needs data/split_groups.csv (run src/experiments/cross_school/make_xschool_groups.py first). Only trainval rows are used throughout.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
import features_r1 as fr  # noqa: E402
from cv import run_cv  # noqa: E402
from features_r1 import R0D_FEATURES, R1_FEATURES, load_r1_frame, make_fold_features  # noqa: E402
from run_r1_lr import make_model as make_lr  # noqa: E402
from evaluate import eval_c  # noqa: E402
from run_xschool import by_cluster  # noqa: E402  # the import only loads functions and constants; it reads no data and writes no files (main() is under __main__)
from xschool import (GROUPS_PATH, assign_group_folds, build_groups, inner_groups_by_group,  # noqa: E402
                     item_diff_train_oof_groups, load_trainval_with_org, load_xschool_frame,
                     make_fold_features_xschool)

_cache = {}


def _x():
    if "x" not in _cache:
        _cache["x"] = load_xschool_frame()
    return _cache["x"]


def _fold(k):
    if k not in _cache:
        x = _x()
        train, val = x[x["fold"] != k], x[x["fold"] == k]
        _cache[k] = (train, val) + make_fold_features_xschool(train, val)
    return _cache[k]


# ------------------------------------------------------------------ 1. structure of groups and folds

def test_groups_are_clean_and_folds_disjoint():
    x = _x()
    # each school belongs to one group, each group to one fold
    assert x.groupby("school_id")["grp"].nunique().max() == 1
    assert x.groupby("grp")["fold"].nunique().max() == 1
    # connected components: all rows of the same class or teacher are in the same group (so no class / teacher spans folds)
    assert x.groupby("student_class_id")["grp"].nunique().max() == 1
    assert x.groupby("teacher_id")["grp"].nunique().max() == 1
    assert x.groupby("user_id")["fold"].nunique().max() == 1            # students do not span folds
    for k in range(5):
        train, val, *_ = _fold(k)
        assert set(train["grp"]).isdisjoint(set(val["grp"])), f"fold {k}: the groups of training and validation overlap"
        assert set(train["school_id"]).isdisjoint(set(val["school_id"]))
        assert set(train["user_id"]).isdisjoint(set(val["user_id"]))
    assert set(x["fold"]) == set(range(5)) and x["grp"].nunique() == 35


def test_groups_file_matches_recomputation_and_has_no_student_data():
    g = pd.read_csv(GROUPS_PATH)
    assert list(g.columns) == ["school_id", "group_id", "fold"]          # school-level data only
    tv = load_trainval_with_org()
    s2g = build_groups(tv)
    gf = assign_group_folds(tv, s2g)
    redo = pd.DataFrame({"school_id": s2g.index, "group_id": s2g.to_numpy()})
    redo["fold"] = redo["group_id"].map(gf).astype(int)
    assert g.equals(redo), "split_groups.csv differs from the recomputed result (deterministic)"
    assert g["school_id"].nunique() == 40 and g["group_id"].nunique() == 35


# ------------------------------------------------------------------ 2. no test

def test_no_test_students_anywhere():
    full = load_r1_frame()
    test_users = set(full.loc[full["role"] == "test", "user_id"])
    test_orders = set(full.loc[full["role"] == "test", "order_id"])
    assert len(test_users) == 262
    x = _x()
    assert (x["role"] == "trainval").all() and len(x) == 30516
    assert test_users.isdisjoint(set(x["user_id"])) and test_orders.isdisjoint(set(x["order_id"]))
    for k in range(5):
        _, _, tf, vf, _ = _fold(k)
        assert test_orders.isdisjoint(tf["order_id"]) and test_orders.isdisjoint(vf["order_id"])
    # mixing test rows in must raise an error
    bad = full[full["role"] == "test"].head(30).assign(grp=-1)
    try:
        make_fold_features_xschool(x[x["fold"] != 0], bad)
    except AssertionError:
        pass
    else:
        raise AssertionError("test rows should be refused")


# ------------------------------------------------------------------ 3. inner fold by group

def test_inner_folds_never_split_a_group():
    for k in range(5):
        train = _fold(k)[0]
        inner = inner_groups_by_group(train)
        assert set(inner) == set(range(5))
        per_group = pd.Series(inner, index=train.index).groupby(train["grp"]).nunique()
        assert per_group.max() == 1, f"fold {k}: the same group spans several inner folds"
        assert np.array_equal(inner, inner_groups_by_group(train))      # deterministic


def test_item_diff_excludes_own_group():
    train, val, tf, vf, st = _fold(0)
    inner = inner_groups_by_group(train)
    base = item_diff_train_oof_groups(train, inner)
    assert base.equals(tf["item_diff"])
    rng = np.random.default_rng(1)
    other_changed = 0
    for pos in rng.choice(len(train), size=15, replace=False):
        idx = train.index[pos]
        mod = train.copy()
        mod.at[idx, "correct"] = 1 - mod.at[idx, "correct"]
        new = item_diff_train_oof_groups(mod, inner)
        same = inner == inner[pos]
        assert new.at[idx] == base.at[idx]
        assert np.array_equal(new[same].to_numpy(), base[same].to_numpy()), "the rows of the same inner group changed"
        other_changed += int((new[~same] != base[~same]).sum())
    assert other_changed > 0


def test_xschool_features_equal_student_version_when_inner_is_the_same():
    """item_diff_train_oof_groups is exactly equal to features_r1.item_diff_train_oof under the same inner grouping;
    and transform and the encoding of the validation rows reuse features_r1, so only the inner grouping differs."""
    train, val, tf, vf, st = _fold(0)
    same_inner = fr.inner_groups(train)                      # features_r1 inner grouping by student
    assert item_diff_train_oof_groups(train, same_inner).equals(fr.item_diff_train_oof(train))
    tf0, vf0, st0 = make_fold_features(train, val)
    assert vf[R1_FEATURES].equals(vf0[R1_FEATURES])          # the features of the validation rows are independent of the inner grouping: exactly the same
    assert st["p99"] == st0["p99"] and st["fills"] == st0["fills"]
    cols = [c for c in R1_FEATURES if c != "item_diff"]
    assert tf[cols].equals(tf0[cols])                        # for the training rows only item_diff differs
    assert not tf["item_diff"].equals(tf0["item_diff"])


# ------------------------------------------------------------------ 4. LR under the student split equals the existing csv

def test_lr_under_student_folds_reproduces_existing_csv():
    full = load_r1_frame()
    tv = full[full["role"] == "trainval"].reset_index(drop=True)      # the original student fold
    prev = pd.read_csv("results/02_analysis/r1_lr_cv.csv")
    prev = prev[(prev["eval"] == "A")].set_index(["model", "metric"])
    from evaluate import per_fold_metric
    for name, feats in [("R0d", R0D_FEATURES), ("R1", R1_FEATURES)]:
        res = run_cv(tv, feats, make_lr, feature_builder=make_fold_features)
        roc, pr = per_fold_metric(res.oof), per_fold_metric(res.oof, "pr_auc")
        assert abs(roc.mean() - prev.at[(name, "roc_auc"), "value"]) < 1e-9, name
        assert abs(roc.std(ddof=1) - prev.at[(name, "roc_auc"), "std"]) < 1e-9, name
        assert abs(pr.mean() - prev.at[(name, "pr_auc"), "value"]) < 1e-9, name


# ------------------------------------------------------------------ 5. an item never seen = skill mean

def test_unseen_problem_uses_skill_mean_in_xschool_val():
    train, val, tf, vf, st = _fold(0)
    seen = set(train["problem_id"])
    unseen = val[~val["problem_id"].isin(seen)]
    if len(unseen):
        p_bar = train.groupby("skill_id")["correct"].mean()
        got = vf.loc[unseen.index, "item_diff"].to_numpy()
        assert np.allclose(got, unseen["skill_id"].map(p_bar).to_numpy(), atol=1e-12)


def _fake_c_oof(seed, n_groups, effect, lo, hi):
    """A fake OOF (generated in the code, reads no real data), with the same columns as the oof that run_xschool passes to by_cluster:
    user_id, fold, t, correct, p_correct, grp. Every student has rows t = 1...12 (including the cut points t=6, t=11 of C).
    Every group has a common group effect (logit shift +/-effect), and every student adds a little noise of their own; correct and p_correct both carry this group effect,
    so rows of students in the same group are correlated. user_id starts at 1001 and grp is 0...n_groups-1; the two have different values (so a swap can be detected)."""
    rng = np.random.default_rng(seed)
    offsets = np.linspace(-effect, effect, n_groups)
    rng.shuffle(offsets)
    rows, uid = [], 1000
    for g in range(n_groups):
        for _ in range(int(rng.integers(lo, hi + 1))):
            uid += 1
            student = rng.normal(0, 0.3)
            for t in range(1, 13):
                correct = int(rng.random() < 1 / (1 + np.exp(-(offsets[g] + student))))
                p_correct = 1 / (1 + np.exp(-(offsets[g] + rng.normal(0, 0.3))))
                rows.append((uid, int(rng.integers(0, 5)), t, correct, p_correct, g))
    return pd.DataFrame(rows, columns=["user_id", "fold", "t", "correct", "p_correct", "grp"])


def test_by_cluster_replaces_user_id_with_group():
    """by_cluster must replace the user_id column with the group (the resampling unit of evaluate is this column) and must not modify the original oof."""
    oof = _fake_c_oof(seed=0, n_groups=6, effect=1.0, lo=4, hi=8)
    assert oof["grp"].nunique() == 6 and {6, 11} <= set(oof["t"])
    assert not oof["user_id"].equals(oof["grp"]), "the user_id and grp of the fake data should not be equal, otherwise no difference can be detected"
    before = oof.copy(deep=True)
    out = by_cluster(oof)
    assert out["user_id"].equals(oof["grp"]), "the user_id column of by_cluster must equal grp"
    assert oof.equals(before), "by_cluster must not modify the oof passed in"
    assert out is not oof
    for c in oof.columns.drop("user_id"):
        assert out[c].equals(oof[c]), f"column {c} should not have been modified"
    assert list(out.columns) == list(oof.columns) and len(out) == len(oof)


def test_cluster_ci_is_wider_than_student_ci():
    """Changing the resampling unit must really have an effect: when students within a group are correlated, the C confidence interval resampled by group is wider than the one resampled by student.

    Fake data: 6 groups, 8-12 students per group, group effect +/-3.0 (logit). These parameters were chosen: with 4-8 students per group and a smaller group effect
    the group CI is not always wider (only 14-18 of 20 data seeds), because resampling students is already very close to resampling groups when the groups are small;
    with these parameters the group CI is wider for all 20 seeds and for both cut points t=6 and t=11 (smallest width ratios 1.47 and 1.11)."""
    import contextlib
    import io
    n_groups = 6
    oof = _fake_c_oof(seed=0, n_groups=n_groups, effect=3.0, lo=8, hi=12)
    n_students = oof["user_id"].nunique()
    with contextlib.redirect_stdout(io.StringIO()):          # eval_c prints a message for a resample with a single class
        by_student = pd.DataFrame(eval_c(oof, n_boot=300, seed=42))
        by_group = pd.DataFrame(eval_c(by_cluster(oof), n_boot=300, seed=42))

    def roc_row(d, grp):
        r = d[(d["metric"] == "roc_auc") & (d["group"] == grp)]
        assert len(r) == 1
        return r.iloc[0]

    for grp in ("t=6", "t=11"):
        a, b = roc_row(by_student, grp), roc_row(by_group, grp)
        assert a["n_students"] == n_students and b["n_students"] == n_groups, (grp, a["n_students"], b["n_students"])
        assert np.isclose(a["value"], b["value"], rtol=0, atol=1e-12), "the point estimate should not change with the resampling unit"
        w_student, w_group = a["ci_high"] - a["ci_low"], b["ci_high"] - b["ci_low"]
        assert w_group > w_student, f"{grp}: the group CI width {w_group:.4f} should be larger than the student CI width {w_student:.4f}"


def _fake_org(shuffle_seed=None):
    """build_groups only looks at school_id, teacher_id, student_class_id (same type as the real data: int64).
    Schools 1-2 share class 201; 2-3 share teacher 102; school 4 shares with nobody; 5-6 share only teacher 105."""
    rows = [  # (school_id, teacher_id, student_class_id)
        (1, 101, 201), (1, 101, 201),
        (2, 102, 201), (2, 102, 202),
        (3, 102, 203), (3, 103, 203),
        (4, 104, 204), (4, 104, 204),
        (5, 105, 205), (6, 105, 206),
    ]
    df = pd.DataFrame(rows, columns=["school_id", "teacher_id", "student_class_id"]).astype("int64")
    if shuffle_seed is not None:
        df = df.sample(frac=1, random_state=shuffle_seed).reset_index(drop=True)
    return df


def test_build_groups_transitive_minimal_and_deterministic():
    tv = _fake_org()
    g = build_groups(tv)
    assert g.index.is_monotonic_increasing and list(g.index) == [1, 2, 3, 4, 5, 6]
    assert g[1] == g[2] == g[3], "transitivity: 1-2 (class), 2-3 (teacher) -> the same group"
    assert g[4] != g[1] and g[4] != g[5], "minimality: school 4 shares nothing -> a group of its own"
    assert (g == g[4]).sum() == 1
    assert g[5] == g[6] and g[5] != g[1], "another chain: 5-6 only through teacher -> the same group, and not in the group of 1, 2, 3"
    # group_id is numbered 0... in increasing order of the smallest school_id in the group
    assert g.to_dict() == {1: 0, 2: 0, 3: 0, 4: 1, 5: 2, 6: 2}
    # deterministic: calling twice gives the same; shuffling the row order gives the same too
    assert build_groups(tv).equals(g)
    for seed in (0, 1, 2):
        assert build_groups(_fake_org(shuffle_seed=seed)).equals(g)


def test_build_groups_numbering_follows_min_school_id_not_appearance_order():
    # School 9 appears first and shares a class with school 3; school 5 is alone. By the smallest school_id: {3, 9} -> 0, {5} -> 1
    tv = pd.DataFrame({"school_id": [9, 3, 5], "teacher_id": [1, 2, 3],
                       "student_class_id": [7, 7, 8]}).astype("int64")
    assert build_groups(tv).to_dict() == {3: 0, 5: 1, 9: 0}


if __name__ == "__main__":
    tests = [test_groups_are_clean_and_folds_disjoint, test_groups_file_matches_recomputation_and_has_no_student_data,
             test_no_test_students_anywhere, test_inner_folds_never_split_a_group, test_item_diff_excludes_own_group,
             test_xschool_features_equal_student_version_when_inner_is_the_same,
             test_lr_under_student_folds_reproduces_existing_csv, test_unseen_problem_uses_skill_mean_in_xschool_val,
             test_by_cluster_replaces_user_id_with_group, test_cluster_ci_is_wider_than_student_ci,
             test_build_groups_transitive_minimal_and_deterministic,
             test_build_groups_numbering_follows_min_school_id_not_appearance_order]
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            print(f"FAIL {t.__name__}: {e}")
            raise
    print(f"\nAll {len(tests)} tests passed")
