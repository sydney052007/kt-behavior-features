"""Tests of the error analysis. Run directly with python3 tests/analysis/test_error_analysis.py.

(a) Reproduction check of A (regenerate the OOF; difference from the existing result < 1e-9); (b) the row counts of the segments add up to the total, and every segment type is mutually exclusive and covers all rows;
(c) the row counts of the calibration bins add up to the total; (d) none of the error_*.csv files (nor the error-analysis wide tables of 05) has user_id or school_id columns, and none is row-level data.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
import run_error_analysis as ea  # noqa: E402
from evaluate import paired_delta_c  # noqa: E402

OUT = ea.OUT
N = 30516
_cache = {}


def _runs():
    if "runs" not in _cache:
        _cache["runs"] = ea.build_runs()
    return _cache["runs"]


def _csv(name):
    return pd.read_csv(OUT + name, float_precision="round_trip")


def test_a_reproduces_existing_A_results():
    runs = _runs()
    assert set(runs) == {("LR", "R0d"), ("LR", "R1"), ("RF", "R0d"), ("RF", "R1")}
    rep = ea.reproduction_check(runs)
    assert len(rep) == 8 and rep["abs_diff"].max() < 1e-9, rep
    # the stored reproduction-check file must pass too
    saved = _csv("error_reproduction.csv")
    assert len(saved) == 8 and saved["abs_diff"].max() < 1e-9
    # trainval only: number of OOF rows and fold structure
    for r in runs.values():
        o = r["oof"]
        assert len(o) == N and o["order_id"].is_unique and set(o["fold"]) == set(range(5))


def test_b_segments_partition_all_rows_and_counts_sum_to_total():
    runs = _runs()
    oof = runs[("LR", "R1")]["oof"]
    cuts = ea.item_diff_cuts(oof)
    assert abs(cuts[0] - np.quantile(oof["item_diff"], 0.33)) < 1e-15 and abs(cuts[1] - np.quantile(oof["item_diff"], 0.67)) < 1e-15
    segs = ea.segments(oof, cuts)
    by_type = {}
    for stype, name, m in segs:
        by_type.setdefault(stype, []).append(m)
    assert set(by_type) == {"position", "skill", "item_diff", "hint_history"}
    for stype, masks in by_type.items():
        assert (np.sum(masks, axis=0) == 1).all(), f"{stype}: the segments must be mutually exclusive and cover all rows"      # every row is in exactly one segment
        assert sum(int(m.sum()) for m in masks) == N
    # rows with t=1 always go to hint_rate = 0
    has = [m for st, nm, m in segs if st == "hint_history" and nm.startswith("hint_rate>0")][0]
    assert not has[(oof["t"] == 1).to_numpy()].any()
    # stored segment table: for every model type and segment type, the sum of n_rows = the total number of rows
    seg = _csv("error_segments.csv")
    base = seg[(seg["model"] == "R0d") & (seg["metric"] == "roc_auc")]
    for mt in ["LR", "RF"]:
        for stype in by_type:
            part = base[(base["model_type"] == mt) & (base["segment_type"] == stype)]
            assert part["n_rows"].sum() == N, (mt, stype)
    # R0d and R1 have the same number of rows and wrong rate in the same segment; the CI of delta-AUC contains the point estimate
    d = seg[seg["model"] == "R1 - R0d"]
    assert len(d) == 22 and (d["ci_low"] <= d["value"]).all() and (d["value"] <= d["ci_high"]).all()


def test_c_calibration_bins_sum_to_total_and_ece():
    runs = _runs()
    cal, ece = _csv("error_calibration.csv"), _csv("error_calibration_ece.csv")
    assert len(cal) == 40 and len(ece) == 4
    for (mt, fs), g in cal.groupby(["model_type", "model"]):
        assert g["n_rows"].sum() == N and len(g) == 10, (mt, fs)
        # compute the ECE from the calibration table itself; it must equal the ece file
        gg = g[g["n_rows"] > 0]
        e = float((gg["n_rows"] / N * (gg["obs_correct_rate"] - gg["mean_pred"]).abs()).sum())
        assert abs(e - ece[(ece["model_type"] == mt) & (ece["model"] == fs)]["ece"].iloc[0]) < 1e-12
    # equals the recomputation from the regenerated OOF
    fresh_cal, fresh_ece = ea.calibration_tables(runs)
    assert (fresh_cal["n_rows"].to_numpy() == cal["n_rows"].to_numpy()).all()
    assert np.allclose(fresh_ece["ece"].to_numpy(), ece["ece"].to_numpy(), atol=1e-12)


def test_confusion_and_high_confidence_counts():
    conf, hg = _csv("error_confusion.csv"), _csv("error_high_conf_groups.csv")
    for (mt, fs), g in conf.groupby(["model_type", "model"]):
        c = g.set_index("metric")["count"]
        assert c["TP"] + c["FP"] + c["FN"] + c["TN"] == N
        assert c["slip (pred correct, actual wrong)"] == c["FN"] and c["guess (pred wrong, actual correct)"] == c["FP"]
    assert (hg["n_rows"] <= hg["region_rows"]).all() and (hg["share_of_all_rows"] < 0.1).all()
    runs = _runs()
    fresh = ea.confusion_table(runs)
    assert (fresh["count"].to_numpy() == conf["count"].to_numpy()).all()
    # high-confidence table: recomputed from the regenerated OOF; n_rows and region_rows are exactly equal to the stored csv row by row
    fresh_hg = ea.high_confidence_tables(runs)[0]
    key = ["model_type", "model", "group"]
    assert len(fresh_hg) == len(hg) == 8 and not hg.duplicated(key).any()
    a, b = fresh_hg.set_index(key), hg.set_index(key)
    assert set(a.index) == set(b.index)
    for col in ["n_rows", "region_rows"]:
        assert (a[col] == b.loc[a.index, col]).all(), f"{col} differs from the stored error_high_conf_groups.csv"


def test_d_no_student_level_columns_and_no_row_level_data():
    files = sorted(glob.glob(OUT + "error_*.csv")) + sorted(glob.glob("results/05_report_tables/*error*.csv")) + \
        sorted(glob.glob("results/05_report_tables/*calibration*.csv")) + sorted(glob.glob("results/05_report_tables/k_high_confidence.csv"))
    assert len(files) >= 8 + 7, files
    for f in files:
        d = pd.read_csv(f)
        cols = [c.lower() for c in d.columns]
        assert not any(c in ("user_id", "school_id", "order_id", "teacher_id", "student_class_id", "problem_id") for c in cols), f
        assert len(d) < 500, f"{f} has {len(d)} rows, not like a summary table"                      # a summary table is small; row-level data would have tens of thousands of rows
    # OOF predictions are not stored in the repo: no csv under results/ or figures/ has a p_correct column
    for f in glob.glob("results/**/*.csv", recursive=True) + glob.glob("figures/**/*.csv", recursive=True):
        assert "p_correct" not in pd.read_csv(f, nrows=0).columns, f


def test_e_hint_excl_t1_supplement_is_consistent_with_original_segments():
    sup, seg = _csv("error_hint_excl_t1.csv"), _csv("error_segments.csv")
    assert (sup["note"].str.contains("descriptive supplement")).all()
    base = seg[(seg["model"] == "R0d") & (seg["metric"] == "roc_auc")]
    for mt in ["LR", "RF"]:
        b = base[base["model_type"] == mt].set_index(["segment_type", "segment"])
        n_t1 = int(b.loc[("position", "1"), "n_rows"])
        s = sup[(sup["model_type"] == mt) & (sup["model"] == "R0d") & (sup["metric"] == "roc_auc")].set_index("segment")
        # Excluding t=1: '= 0' loses the t=1 rows, '> 0' is completely unchanged; the two segments add up to the total - the number of t=1 rows
        assert s.loc["hint_rate=0 (excl. t=1)", "n_rows"] == b.loc[("hint_history", "hint_rate=0 (incl. t=1)"), "n_rows"] - n_t1
        assert s.loc["hint_rate>0", "n_rows"] == b.loc[("hint_history", "hint_rate>0"), "n_rows"]
        assert s["n_rows"].sum() == N - n_t1 and n_t1 == 1841
    # the rows of '> 0' and the bootstrap settings are unchanged (same rows, same seed) -> delta-AUC and CI must be exactly the same as the original
    d_sup = sup[(sup["segment"] == "hint_rate>0") & (sup["model"] == "R1 - R0d")].set_index("model_type")
    d_old = seg[(seg["segment"] == "hint_rate>0") & (seg["model"] == "R1 - R0d")].set_index("model_type")
    for mt in ["LR", "RF"]:
        for col in ["value", "ci_low", "ci_high"]:
            assert abs(d_sup.loc[mt, col] - d_old.loc[mt, col]) < 1e-12, (mt, col)
    dd = sup[sup["model"] == "R1 - R0d"]
    assert len(dd) == 4 and (dd["ci_low"] <= dd["value"]).all() and (dd["value"] <= dd["ci_high"]).all()


def _fake_scores(n_users=60, per_user=12, seed=0):
    """Synthetic data with several rows per student: returns (y with wrong = positive, old model score, new model score, user_id, t)."""
    rng = np.random.default_rng(seed)
    uid = np.repeat(np.arange(n_users), per_user)
    t = np.tile(np.arange(1, per_user + 1), n_users)
    y = rng.integers(0, 2, len(uid))
    s_old = np.clip(0.35 + 0.2 * y + rng.random(len(uid)) * 0.5, 0.01, 0.99)
    s_new = np.clip(0.25 + 0.4 * y + rng.random(len(uid)) * 0.4, 0.01, 0.99)
    return y, s_old, s_new, uid, t


def test_f_paired_delta_ci_zero_for_identical_models_and_reproducible():
    y, s_old, s_new, uid, _ = _fake_scores()
    # both models have the same score -> the point estimate and the whole CI are 0 (if the resampling were not paired, the CI would not be 0)
    pt, lo, hi = ea.paired_delta_ci(y, s_old, s_old.copy(), uid, n_boot=200, seed=42)
    assert pt == 0 and lo == 0 and hi == 0
    # two different models: rerunning with the fixed seed is exactly the same, a different seed gives a different CI (confirms the seed really has an effect)
    r1 = ea.paired_delta_ci(y, s_old, s_new, uid, n_boot=200, seed=42)
    r2 = ea.paired_delta_ci(y, s_old, s_new, uid, n_boot=200, seed=42)
    r3 = ea.paired_delta_ci(y, s_old, s_new, uid, n_boot=200, seed=43)
    assert r1 == r2 and r1[0] == r3[0] and r1[1:] != r3[1:]
    assert r1[1] < r1[2]                                      # the interval is not degenerate


def test_g_paired_delta_ci_equals_evaluate_paired_delta_c():
    """paired_delta_ci and evaluate.paired_delta_c use the same resampling procedure (seed, order of grouping by student, cluster_resample_indices,
    rule for skipping a single class), so on the same rows (t == cut point), with the same seed and n_boot, the point estimate and the CI must be equal."""
    y, s_old, s_new, uid, t = _fake_scores()
    base = pd.DataFrame({"user_id": uid, "order_id": np.arange(len(uid)), "t": t, "correct": 1 - y})
    old, new = base.assign(p_correct=1 - s_old), base.assign(p_correct=1 - s_new)
    for k in (6, 11):
        out = paired_delta_c(old, new, cut_points=(k,), n_boot=200, seed=42).iloc[0]
        m = t == k                                            # exactly 1 row per student; row order = order_id order
        pt, lo, hi = ea.paired_delta_ci(y[m], s_old[m], s_new[m], uid[m], n_boot=200, seed=42)
        assert abs(pt - out["delta_auc"]) < 1e-12 and abs(lo - out["ci_low"]) < 1e-12 \
            and abs(hi - out["ci_high"]) < 1e-12, (k, (pt, lo, hi), out.to_dict())
        assert lo < hi


if __name__ == "__main__":
    tests = [test_a_reproduces_existing_A_results, test_b_segments_partition_all_rows_and_counts_sum_to_total,
             test_c_calibration_bins_sum_to_total_and_ece, test_confusion_and_high_confidence_counts,
             test_d_no_student_level_columns_and_no_row_level_data,
             test_e_hint_excl_t1_supplement_is_consistent_with_original_segments,
             test_f_paired_delta_ci_zero_for_identical_models_and_reproducible,
             test_g_paired_delta_ci_equals_evaluate_paired_delta_c]
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            print(f"FAIL {t.__name__}: {e}")
            raise
    print(f"\nAll {len(tests)} tests passed")
