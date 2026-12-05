"""Descriptive supplement to the "hint history" segment of the error analysis: delta-AUC (R1 - R0d) of the two segments hint_rate = 0 and > 0 after excluding the rows with t=1.

    python3 src/analysis/run_error_hint_excl_t1.py > results/03_process/error_hint_excl_t1_run.log 2>&1
This is a descriptive supplement added after the fact, not a pre-registered analysis (the registered segment definition is in the "Protocol" section of README.md, with results in error_segments.csv,
which this file does not overwrite). The method is exactly the same as the original: the same OOF tables (LR, RF x R0d, R1), the same paired cluster bootstrap
(student as the unit, 2000 resamples, seed 42); only the rows with t = 1 are removed from the analysis.
Output: results/02_analysis/error_hint_excl_t1.csv (aggregates only; no per-row data).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # src/
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from run_error_analysis import OUT, build_runs, paired_delta_ci, pr, reproduction_check, roc  # noqa: E402


def main() -> None:
    runs = build_runs()
    rep = reproduction_check(runs)
    assert rep["abs_diff"].max() < 1e-9, "OOF does not match the existing result"
    print(f"[reproduction check] the 5-fold mean of A equals the existing result (max difference {rep['abs_diff'].max():.1e})")

    oof = runs[("LR", "R1")]["oof"]                                  # the validation-row features (hint_rate, t, has_history) are the same for both models
    t1, has_hist = oof["t"] == 1, oof["has_history"] == 1
    assert (t1 == ~has_hist).all()
    # (1) Check: hint_rate at t>1 is the "raw history proportion" (share of earlier rows with a hint request = integer / (t-1)), not a fill value; only t=1 is a fill value
    hist = oof.loc[~t1]
    k = hist["hint_rate"] * (hist["t"] - 1)
    assert np.allclose(k, np.round(k), atol=1e-9), "hint_rate at t>1 is not an integer/(t-1)"
    fill_values = oof.loc[t1, "hint_rate"].round(10).unique()
    print(f"[check] hint_rate at t>1 is always an integer/(t-1) (raw history proportion); hint_rate at t=1 takes only {len(fill_values)} values (the training-set mean fill value of each fold, "
          f"range {oof.loc[t1, 'hint_rate'].min():.4f}-{oof.loc[t1, 'hint_rate'].max():.4f})")

    # (2) Which segment the t=1 rows belonged to in the original segmentation (original rule: has history and hint_rate > 0 -> '>0'; the rest including t=1 -> '= 0')
    orig_pos = has_hist & (oof["hint_rate"] > 0)
    n_t1 = int(t1.sum())
    t1_in_pos, t1_in_zero = int((t1 & orig_pos).sum()), int((t1 & ~orig_pos).sum())
    print(f"[assignment] t=1 has {n_t1:,} rows: {t1_in_pos:,} assigned to 'hint_rate>0', {t1_in_zero:,} assigned to 'hint_rate=0 (incl. t=1)'")
    print(f"[assignment] 'hint_rate=0 (incl. t=1)' has {int((~orig_pos).sum()):,} rows = {t1_in_zero:,} with t=1 + {int((~orig_pos & ~t1).sum()):,} with t>1 and hint_rate=0")

    # (3) Recomputation excluding t=1
    rows = []
    segs = [("hint_rate=0 (excl. t=1)", (~t1) & (oof["hint_rate"] == 0)), ("hint_rate>0", (~t1) & (oof["hint_rate"] > 0))]
    assert sum(int(m.sum()) for _, m in segs) == len(oof) - n_t1
    for mt in ["LR", "RF"]:
        old, new = runs[(mt, "R0d")]["oof"], runs[(mt, "R1")]["oof"]
        assert old["order_id"].equals(new["order_id"])
        for name, m in segs:
            mm = m.to_numpy()
            y = (1 - new.loc[mm, "correct"]).to_numpy()
            s_old, s_new = (1 - old.loc[mm, "p_correct"]).to_numpy(), (1 - new.loc[mm, "p_correct"]).to_numpy()
            base = dict(model_type=mt, segment_type="hint_history_excl_t1", segment=name, n_rows=int(mm.sum()),
                        n_students=int(new.loc[mm, "user_id"].nunique()), wrong_rate=float(y.mean()))
            rows.append(dict(base, model="R0d", metric="roc_auc", value=roc(y, s_old)))
            rows.append(dict(base, model="R1", metric="roc_auc", value=roc(y, s_new)))
            rows.append(dict(base, model="R0d", metric="pr_auc", value=pr(y, s_old)))
            rows.append(dict(base, model="R1", metric="pr_auc", value=pr(y, s_new)))
            d, lo, hi = paired_delta_ci(y, s_old, s_new, new.loc[mm, "user_id"].to_numpy())
            rows.append(dict(base, model="R1 - R0d", metric="delta_roc_auc", value=d, ci_low=lo, ci_high=hi))
            print(f"[recompute] {mt} {name:24s} n={base['n_rows']:6d} wrong={base['wrong_rate']:.4f}  delta-AUC {d:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
    out = pd.DataFrame(rows)
    out["note"] = "descriptive supplement (post hoc, not pre-registered); t=1 rows excluded"
    out.to_csv(OUT + "error_hint_excl_t1.csv", index=False)

    # side by side with the original result (the original file is not changed)
    orig = pd.read_csv(OUT + "error_segments.csv")
    orig = orig[(orig["segment_type"] == "hint_history") & (orig["model"] == "R1 - R0d") & (orig["metric"] == "delta_roc_auc")]
    print("\n=== side by side: original (t=1 included in '= 0') vs delta-AUC (R1 - R0d) excluding t=1 ===")
    for mt in ["LR", "RF"]:
        for oname, nname in [("hint_rate=0 (incl. t=1)", "hint_rate=0 (excl. t=1)"), ("hint_rate>0", "hint_rate>0")]:
            o = orig[(orig["model_type"] == mt) & (orig["segment"] == oname)].iloc[0]
            n = out[(out["model_type"] == mt) & (out["segment"] == nname) & (out["model"] == "R1 - R0d")].iloc[0]
            print(f"  {mt} {oname:24s} n={int(o['n_rows']):6d} delta-AUC {o['value']:+.4f} [{o['ci_low']:+.4f}, {o['ci_high']:+.4f}]   ->   "
                  f"{nname:24s} n={int(n['n_rows']):6d} ΔAUC {n['value']:+.4f} [{n['ci_low']:+.4f}, {n['ci_high']:+.4f}]")


if __name__ == "__main__":
    main()
