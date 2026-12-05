"""Tests of the R0d / R1 features. Run directly with python3 tests/featurize/test_features_r1.py (pytest is not needed).

Most tests use fold 0 of the real data (training = trainval with fold != 0, validation = fold == 0),
and only rows with role == trainval are used throughout.
"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
import features_r1 as fr  # noqa: E402
from features_r1 import (BEHAVIOR_FEATURES, ITEM_M, R0D_FEATURES, R1_FEATURES,  # noqa: E402
                         fit_stats, inner_groups, item_diff_encode, item_diff_train_oof,
                         load_r1_frame, make_fold_features, transform)

_cache = {}


def _tv() -> pd.DataFrame:
    if "tv" not in _cache:
        df = load_r1_frame()
        assert (df["role"] == "test").sum() > 0       # the data really contains test rows
        _cache["tv"] = df[df["role"] == "trainval"].reset_index(drop=True)
    return _cache["tv"]


def _fold(k: int):
    """(train, val, train_feat, val_feat, stats) of the k-th fold, result cached."""
    if k not in _cache:
        tv = _tv()
        train, val = tv[tv["fold"] != k], tv[tv["fold"] == k]
        tf, vf, st = make_fold_features(train, val)
        _cache[k] = (train, val, tf, vf, st)
    return _cache[k]


def _scalar_std_time(ms, problem, stats):
    """Row-by-row slow computation: standardized response time; returns None when missing."""
    if ms <= 0:
        return None
    med = stats["item_log_median"].get(problem, np.nan)
    if math.isnan(med):
        return None
    return math.log(min(max(ms, stats["p1"]), stats["p99"])) - med


# ------------------------------------------------------------------ 1. recomputation with the slow method

def _slow_item_diff_tools(train):
    """Accumulate item answer counts with a row-by-row loop; returns the slow function item_diff(skill, problem, group or None).

    Training rows (group = its inner group): use only the answers of students of "the other groups" = everyone - its own group.
    Validation rows (group = None): use the whole training set. The grouping itself uses features_r1.inner_groups (that is sklearn's grouping, not a feature).
    """
    grp_of = dict(zip(train["order_id"], inner_groups(train)))
    tot_k, tot_n, g_k, g_n = {}, {}, {}, {}      # keyed by (skill, item); the g_ version has an extra group
    sk_k, sk_n, skg_k, skg_n = {}, {}, {}, {}    # keyed by skill (to compute p_bar)
    for r in train.itertuples():
        g, c = grp_of[r.order_id], float(r.correct)
        for d, key in [(tot_k, (r.skill_id, r.problem_id)), (g_k, (g, r.skill_id, r.problem_id)),
                       (sk_k, r.skill_id), (skg_k, (g, r.skill_id))]:
            d[key] = d.get(key, 0.0) + c
        for d, key in [(tot_n, (r.skill_id, r.problem_id)), (g_n, (g, r.skill_id, r.problem_id)),
                       (sk_n, r.skill_id), (skg_n, (g, r.skill_id))]:
            d[key] = d.get(key, 0) + 1

    def item_diff(skill, problem, g):
        k, n = tot_k.get((skill, problem), 0.0), tot_n.get((skill, problem), 0)
        sk, sn = sk_k[skill], sk_n[skill]
        if g is not None:                       # subtract its own group
            k -= g_k.get((g, skill, problem), 0.0)
            n -= g_n.get((g, skill, problem), 0)
            sk -= skg_k.get((g, skill), 0.0)
            sn -= skg_n.get((g, skill), 0)
        m = ITEM_M[skill]
        return (k + m * (sk / sn)) / (n + m)
    return item_diff, grp_of


def test_slow_loop_matches_vectorized():
    """For "every" column of R1_FEATURES, compare with an independent row-by-row slow method (using only rows 1...t-1)."""
    train, val, tf, vf, st = _fold(0)
    allraw = pd.concat([train, val]).set_index("order_id")
    feat = pd.concat([tf, vf]).set_index("order_id")
    fills = st["fills"]
    item_diff, grp_of = _slow_item_diff_tools(train)
    train_ids = set(train["order_id"])

    seqs = allraw.groupby(["user_id", "skill_id"]).size().index.to_list()
    rng = np.random.default_rng(0)
    picked = [seqs[i] for i in rng.choice(len(seqs), size=300, replace=False)]

    n_rows = n_train = n_val = 0
    bad = {c: 0 for c in R1_FEATURES}                     # each column records its own number of inconsistent rows
    for uid, sk in picked:
        rows = allraw[(allraw["user_id"] == uid) & (allraw["skill_id"] == sk)].sort_index()
        recs = rows.reset_index().to_dict("records")       # list of dicts sorted by order_id
        for i, r in enumerate(recs):
            hist = recs[:i]                                # rows 1...t-1 (double loop: scanned one by one here)
            n_c = sum(h["correct"] == 1 for h in hist)     # number of earlier correct and wrong answers
            n_w = len(hist) - n_c
            if hist:
                hint_rate = sum(h["hint_count"] > 0 for h in hist) / len(hist)
                last_hint = float(hist[-1]["hint_count"] > 0)
                times = []
                for h in hist:
                    v = _scalar_std_time(h["ms_first_response"], h["problem_id"], st)
                    times.append(fills["log_time"] if v is None else v)   # missing values are filled with the training mean
                mean_log_time, last_log_time = sum(times) / len(times), times[-1]
                atts = [math.log1p(h["attempt_count"]) for h in hist]
                mean_log_att, last_log_att = sum(atts) / len(atts), atts[-1]
                scaffold_rate = sum(h["first_action"] == 2 for h in hist) / len(hist)
                last_correct = float(hist[-1]["correct"])
            else:
                hint_rate = last_hint = fills["hint"]
                mean_log_time = last_log_time = fills["log_time"]
                mean_log_att = last_log_att = fills["log_att"]
                scaffold_rate = fills["scaffold"]
                last_correct = fills["last_correct"]
            is_train = r["order_id"] in train_ids
            expect = dict(
                log1p_c=math.log1p(n_c), log1p_w=math.log1p(n_w),
                skill_311=int(r["skill_id"] == "311"), has_history=int(i > 0),
                item_diff=item_diff(r["skill_id"], r["problem_id"], grp_of[r["order_id"]] if is_train else None),
                last_correct=last_correct, hint_rate=hint_rate, last_hint=last_hint,
                mean_log_time=mean_log_time, last_log_time=last_log_time,
                mean_log_att=mean_log_att, last_log_att=last_log_att, scaffold_rate=scaffold_rate)
            assert set(expect) == set(R1_FEATURES), "the slow method does not cover every column of R1_FEATURES"
            n_rows += 1
            n_train += is_train
            n_val += not is_train
            for k, v in expect.items():
                if not np.isclose(feat.loc[r["order_id"], k], v, atol=1e-9):
                    bad[k] += 1
    assert n_rows > 1000 and n_train > 0 and n_val > 0, (n_rows, n_train, n_val)   # both the training rows and the validation rows were compared
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, f"number of rows inconsistent with the slow method (column: rows): {bad}, {n_rows} rows compared in total"


# ------------------------------------------------------------------ 2. causality

def _perturb(df, order_ids, rng):
    """Change the behavior columns and correct of the given row itself to random numbers."""
    d = df.copy()
    m = d["order_id"].isin(order_ids)
    n = int(m.sum())
    d.loc[m, "hint_count"] = rng.integers(0, 5, n)
    d.loc[m, "first_action"] = rng.integers(0, 3, n)
    d.loc[m, "attempt_count"] = rng.integers(1, 10, n)
    d.loc[m, "ms_first_response"] = rng.integers(500, 60000, n)
    d.loc[m, "correct"] = rng.integers(0, 2, n)
    return d


def test_own_behavior_never_enters_own_features_and_flows_to_next_row():
    train, val, tf, vf, st = _fold(0)
    rng = np.random.default_rng(1)
    n_next_checked = {"val": 0, "train": 0}      # the two branches accumulate separately
    for name, part, base_feat in [("val", val, vf), ("train", train, tf)]:
        nxt = part.groupby(["user_id", "skill_id"])["order_id"].shift(-1)
        cand = part.index[nxt.notna() & (part["t"] >= 2)]
        for idx in rng.choice(cand, size=30, replace=False):
            oid = part.at[idx, "order_id"]
            nxt_oid = int(nxt.at[idx])
            mod = _perturb(part, [oid], rng)
            if name == "val":
                mod_feat = transform(mod, st, item_diff_encode(train, mod))
            else:
                mod_feat = transform(mod, st, item_diff_train_oof(mod))
            a = base_feat.set_index("order_id")
            b = mod_feat.set_index("order_id")
            # all features of the row itself do not change (including item_diff)
            assert np.allclose(a.loc[oid, R1_FEATURES].astype(float),
                               b.loc[oid, R1_FEATURES].astype(float), atol=1e-12), f"{name}: its own features changed"
            # the earlier row (t-1) does not change
            prev = part[(part["user_id"] == part.at[idx, "user_id"]) & (part["skill_id"] == part.at[idx, "skill_id"])
                        & (part["t"] == part.at[idx, "t"] - 1)]["order_id"].iloc[0]
            assert np.allclose(a.loc[prev, R1_FEATURES].astype(float),
                               b.loc[prev, R1_FEATURES].astype(float), atol=1e-12)
            # next row: the features that "do depend on" that column must change accordingly (both the validation branch and the training branch are checked)
            old = fr._row_signals(part.loc[[idx]]).iloc[0]
            new = fr._row_signals(mod[mod["order_id"] == oid]).iloc[0]
            old_t = fr._std_time(part.loc[[idx]], st["p1"], st["p99"], st["item_log_median"]).fillna(st["fills"]["log_time"]).iloc[0]
            new_t = fr._std_time(mod[mod["order_id"] == oid], st["p1"], st["p99"], st["item_log_median"]).fillna(st["fills"]["log_time"]).iloc[0]
            changed = {
                "last_correct": part.at[idx, "correct"] != mod.loc[mod["order_id"] == oid, "correct"].iloc[0],
                "last_hint": old["hint_flag"] != new["hint_flag"],
                "hint_rate": old["hint_flag"] != new["hint_flag"],
                "scaffold_rate": old["scaffold_flag"] != new["scaffold_flag"],
                "last_log_att": old["log_att"] != new["log_att"],
                "mean_log_att": old["log_att"] != new["log_att"],
                "last_log_time": old_t != new_t,
                "mean_log_time": old_t != new_t,
            }
            for feat_name, should_change in changed.items():
                if should_change:
                    n_next_checked[name] += 1
                    assert a.loc[nxt_oid, feat_name] != b.loc[nxt_oid, feat_name], \
                        f"{name}: {feat_name}: row t was changed but row t+1 did not change accordingly"
    # confirm that the case "affects the next row" was really checked in both branches
    assert n_next_checked["val"] > 0 and n_next_checked["train"] > 0, n_next_checked
    assert min(n_next_checked.values()) > 50, n_next_checked


# ------------------------------------------------------------------ 3. item_diff does not include itself

def test_item_diff_excludes_own_group():
    train, val, tf, vf, st = _fold(0)
    grp = inner_groups(train)
    base = item_diff_train_oof(train)
    rng = np.random.default_rng(2)
    other_group_changed = 0
    for pos in rng.choice(len(train), size=15, replace=False):
        idx = train.index[pos]
        mod = train.copy()
        mod.at[idx, "correct"] = 1 - mod.at[idx, "correct"]
        new = item_diff_train_oof(mod)
        assert new.at[idx] == base.at[idx], "its own item_diff changed"
        same_group = grp == grp[pos]
        assert np.array_equal(new[same_group].to_numpy(), base[same_group].to_numpy()), "the rows of the same inner group changed"
        other_group_changed += int((new[~same_group] != base[~same_group]).sum())
    assert other_group_changed > 0          # the rows of the same item in other groups do change (confirms the test is not idle)

    # validation rows: flipping the correct of a validation row itself leaves the item_diff of all validation rows unchanged (the training set only)
    v_base = item_diff_encode(train, val)
    v_mod = val.copy()
    flip = rng.choice(v_mod.index, size=200, replace=False)
    v_mod.loc[flip, "correct"] = 1 - v_mod.loc[flip, "correct"]
    assert np.array_equal(item_diff_encode(train, v_mod).to_numpy(), v_base.to_numpy())


# ------------------------------------------------------------------ 4. no test leakage

def test_no_test_rows_and_stats_from_train_only():
    train, val, tf, vf, st = _fold(0)
    # an error must be raised if test rows are mixed into the pipeline input
    full = load_r1_frame()
    try:
        make_fold_features(full[full["role"] == "trainval"].query("fold != 0"), full[full["role"] == "test"].head(50))
    except AssertionError:
        pass
    else:
        raise AssertionError("make_fold_features should refuse test rows")
    test_ids = set(full.loc[full["role"] == "test", "order_id"])
    for k in range(5):
        _, _, tfk, vfk, _ = _fold(k)
        assert test_ids.isdisjoint(tfk["order_id"]) and test_ids.isdisjoint(vfk["order_id"])

    # recompute the statistics independently in another way, using only the training rows
    ms = train["ms_first_response"].to_numpy(float)
    p1 = np.percentile(ms[ms > 0], 1)
    p99 = np.percentile(ms[ms > 0], 99)
    assert st["p1"] == p1 and st["p99"] == p99
    logs = {}
    for p, m_ in zip(train["problem_id"], ms):
        if m_ > 0:
            logs.setdefault(p, []).append(math.log(min(max(m_, p1), p99)))
    for p, v in logs.items():
        assert abs(st["item_log_median"][p] - np.median(v)) < 1e-12
    assert abs(st["fills"]["last_correct"] - train["correct"].mean()) < 1e-12
    assert abs(st["fills"]["hint"] - (train["hint_count"] > 0).mean()) < 1e-12
    assert abs(st["fills"]["log_att"] - np.log1p(train["attempt_count"]).mean()) < 1e-12
    # adding the validation rows would change the statistics -> proves the validation rows were not counted
    both = fit_stats(pd.concat([train, val]))
    assert both["p1"] != st["p1"] or both["p99"] != st["p99"] or both["fills"] != st["fills"]


# ------------------------------------------------------------------ 5. the m constants and unseen items

def test_item_m_constants_and_unseen_item():
    assert ITEM_M == {"47": 5, "311": 20}
    toy = pd.DataFrame({
        "skill_id": ["47"] * 4 + ["311"] * 4,
        "problem_id": [1, 1, 1, 2, 10, 10, 10, 10],
        "correct": [1, 1, 0, 0, 1, 0, 0, 0],
    })
    rows = pd.DataFrame({"skill_id": ["47", "47", "47", "311", "311"],
                         "problem_id": [1, 2, 99, 10, 98]})
    got = item_diff_encode(toy, rows).to_numpy()
    p47, p311 = 2 / 4, 1 / 4
    expect = [(2 + 5 * p47) / (3 + 5), (0 + 5 * p47) / (1 + 5), p47,
              (1 + 20 * p311) / (4 + 20), p311]
    assert np.allclose(got, expect, atol=1e-12)
    assert got[2] == p47 and got[4] == p311      # an item never seen = p_bar of that skill


# ------------------------------------------------------------------ 6. the first question

def test_first_row_features_are_zero_or_train_mean():
    for k in range(5):
        _, _, tf, vf, st = _fold(k)
        f = st["fills"]
        for feat in (tf, vf):
            first = feat[feat["t"] == 1]
            assert len(first) > 0 and (first["has_history"] == 0).all()
            assert (first["log1p_c"] == 0).all() and (first["log1p_w"] == 0).all()
            for col, key in [("last_correct", "last_correct"), ("hint_rate", "hint"), ("last_hint", "hint"),
                             ("mean_log_time", "log_time"), ("last_log_time", "log_time"),
                             ("mean_log_att", "log_att"), ("last_log_att", "log_att"),
                             ("scaffold_rate", "scaffold")]:
                assert np.allclose(first[col], f[key], atol=1e-12), f"fold {k} {col}"
            assert first[R1_FEATURES].notna().all().all()


# ------------------------------------------------------------------ 7. no NaN / inf

def test_no_nan_or_inf():
    for k in range(5):
        _, _, tf, vf, _ = _fold(k)
        for feat in (tf, vf):
            x = feat[R1_FEATURES].to_numpy(float)
            assert np.isfinite(x).all(), f"fold {k} has NaN or inf"
            assert feat["item_diff"].between(0, 1).all()
    assert R0D_FEATURES == fr.R0_FEATURES + ["item_diff", "last_correct"]
    assert R1_FEATURES == R0D_FEATURES + BEHAVIOR_FEATURES and len(BEHAVIOR_FEATURES) == 7


if __name__ == "__main__":
    tests = [test_slow_loop_matches_vectorized,
             test_own_behavior_never_enters_own_features_and_flows_to_next_row,
             test_item_diff_excludes_own_group,
             test_no_test_rows_and_stats_from_train_only,
             test_item_m_constants_and_unseen_item,
             test_first_row_features_are_zero_or_train_mean,
             test_no_nan_or_inf]
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            print(f"FAIL {t.__name__}: {e}")
            raise
    print(f"\nAll {len(tests)} tests passed")
