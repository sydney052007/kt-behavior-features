"""Evaluation functions for the final test evaluation (protocol: "Protocol" section of README.md).

    eval_all_rows      ROC-AUC and PR-AUC on all rows, with a student-level cluster bootstrap 95% interval
    paired_delta_all   paired delta-AUC (new - old) on all rows, with a paired cluster bootstrap interval
    interpret_delta    reading rule: an interval containing 0 -> "cannot confirm", no conclusion

The resampling procedure is shared with evaluate.py (cluster_resample_indices, fixed seed); it is not written twice here.
For C (t = 6, 11) the single-model AUC and interval come from evaluate.eval_c; paired differences for C are not computed (see the protocol addendum).
"""
import numpy as np

from evaluate import (BOOT_SEED, N_BOOT, _auc_pair, _cluster_bootstrap_ci,  # noqa: F401
                      paired_delta_c, to_wrong)

CANNOT_CONFIRM = "cannot confirm"


def eval_all_rows(oof, n_boot=N_BOOT, seed=BOOT_SEED):
    """ROC-AUC and PR-AUC on all rows (any position; wrong answer = positive class) + 95% cluster bootstrap interval.
    oof needs the columns user_id, correct, p_correct. Returns a list of dicts (aggregate numbers only)."""
    y, score = to_wrong(oof["correct"], oof["p_correct"])
    roc, pr = _auc_pair(y, score)
    r_lo, r_hi, p_lo, p_hi, _ = _cluster_bootstrap_ci(y, score, oof["user_id"].to_numpy(), n_boot, seed)
    n, ns = len(oof), oof["user_id"].nunique()
    base = dict(eval="ALL", group="all_rows", n_rows=n, n_students=ns)
    return [dict(base, metric="roc_auc", value=roc, ci_low=r_lo, ci_high=r_hi),
            dict(base, metric="pr_auc", value=pr, ci_low=p_lo, ci_high=p_hi)]


def paired_delta_all(oof_old, oof_new, n_boot=N_BOOT, seed=BOOT_SEED):
    """Paired delta-AUC on all rows = AUC(new) - AUC(old), with a 95% paired cluster bootstrap interval.

    Method: set t to the same value in both OOF tables and use that value as the cut point, so the "t == cut point" rows
    of paired_delta_c are all rows; the resampling is then identical to the paired interval of C (same function).
    Returns one row with group = "all_rows".
    """
    out = paired_delta_c(oof_old.assign(t=1), oof_new.assign(t=1), cut_points=(1,), n_boot=n_boot, seed=seed)
    return out.assign(group="all_rows")


def interpret_delta(ci_low, ci_high) -> str:
    """Reading a delta (new - old): interval contains 0 (including exactly 0) -> "cannot confirm"; lower bound > 0 -> "improved"; upper bound < 0 -> "worse".
    A missing interval (NaN) also counts as cannot confirm."""
    if np.isnan(ci_low) or np.isnan(ci_high):
        return CANNOT_CONFIRM
    if ci_low > 0:
        return "improved"
    if ci_high < 0:
        return "worse"
    return CANNOT_CONFIRM
