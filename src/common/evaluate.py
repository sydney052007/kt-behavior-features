"""Reusable evaluation: A all rows (per fold), B position buckets, C fixed cut points (cluster bootstrap intervals).

The OOF table passed in needs these columns:
    user_id, fold, t, correct (true label, 1 = correct), p_correct (the model's predicted P(correct))

Evaluation always treats "wrong answer" as the positive class: y = 1 - correct, score = 1 - p_correct.
The threshold for F1 and Accuracy is chosen by the caller from the predictions on "that fold's training rows"
(select_threshold) and passed in as {fold: threshold}; this file does not, and cannot, choose a threshold from validation rows.

R0, R1 and the cross-school experiments all call the same evaluate().
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, roc_auc_score)

CUT_POINTS = (6, 11)   # first 5 questions -> question 6, first 10 questions -> question 11 (can be overridden by a parameter)
N_BOOT = 2000
BOOT_SEED = 42
# position buckets: (name, lower bound, upper bound); upper bound None = no upper limit
BUCKETS = [("t=1", 1, 1), ("t=2-4", 2, 4), ("t=5-10", 5, 10), ("t=11+", 11, None)]


def to_wrong(correct, p_correct):
    """Convert to labels and scores with "wrong answer" as the positive class."""
    return 1 - np.asarray(correct), 1 - np.asarray(p_correct)


def select_threshold(correct_train, p_correct_train) -> float:
    """Choose the threshold from the "training rows'" predictions so that F1 (wrong answer = positive) is maximal.

    The signature only takes training data, so it cannot peek at validation rows.
    A score >= threshold predicts "wrong". Ties take the smallest threshold, so the result is deterministic.
    """
    y, score = to_wrong(correct_train, p_correct_train)
    precision, recall, thr = precision_recall_curve(y, score)
    precision, recall = precision[:-1], recall[:-1]          # aligned with thr
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(thr[int(np.argmax(f1))])                   # argmax takes the first = the smallest threshold


def _auc_pair(y, score):
    """(ROC-AUC, PR-AUC); returns (nan, nan) when there is only one class."""
    if y.min() == y.max():
        return np.nan, np.nan
    return roc_auc_score(y, score), average_precision_score(y, score)


def cluster_resample_indices(groups, rng):
    """One resample of the cluster bootstrap.

    groups: a list; each element is "the row indices of one student at this cut point".
    The resampling unit is the student (can be drawn repeatedly); a drawn student brings all of their rows and is never split.
    """
    picks = rng.integers(0, len(groups), size=len(groups))
    return np.concatenate([groups[i] for i in picks])


def _cluster_bootstrap_ci(y, score, user_ids, n_boot, seed):
    """Return (roc_lo, roc_hi, pr_lo, pr_hi, number skipped), a 95% percentile interval."""
    rng = np.random.default_rng(seed)
    codes, _ = pd.factorize(user_ids)
    order = np.argsort(codes, kind="stable")
    splits = np.flatnonzero(np.diff(codes[order])) + 1
    groups = np.split(order, splits)                         # row indices of each student

    rocs, prs, skipped = [], [], 0
    for _ in range(n_boot):
        idx = cluster_resample_indices(groups, rng)
        r, p = _auc_pair(y[idx], score[idx])
        if np.isnan(r):                                      # this resample has only one class left
            skipped += 1
            continue
        rocs.append(r)
        prs.append(p)
    lo, hi = 2.5, 97.5
    return (*np.percentile(rocs, [lo, hi]), *np.percentile(prs, [lo, hi]), skipped)


def _row(ev, group, metric, value, n_rows, n_students, std=np.nan, lo=np.nan, hi=np.nan):
    return dict(eval=ev, group=group, metric=metric, value=value, std=std,
                ci_low=lo, ci_high=hi, n_rows=n_rows, n_students=n_students)


def eval_a(oof, thresholds):
    """A: compute once on the validation rows of each fold; report the mean +/- standard deviation over the 5 folds."""
    per_fold = []
    for f, g in oof.groupby("fold"):
        y, score = to_wrong(g["correct"], g["p_correct"])
        roc, pr = _auc_pair(y, score)
        pred = (score >= thresholds[f]).astype(int)          # the threshold comes from the training rows
        per_fold.append(dict(
            roc_auc=roc, pr_auc=pr,
            f1=f1_score(y, pred, zero_division=0),
            accuracy=accuracy_score(y, pred),
            acc_baseline_all_correct=accuracy_score(y, np.zeros_like(y)),
            threshold=thresholds[f]))
    pf = pd.DataFrame(per_fold)
    n_rows, n_stu = len(oof), oof["user_id"].nunique()
    return [_row("A", "all_rows", m, pf[m].mean(), n_rows, n_stu, std=pf[m].std(ddof=1))
            for m in pf.columns]


def eval_b(oof):
    """B: the merged OOF table, bucketed by position t."""
    out = []
    for name, lo, hi in BUCKETS:
        mask = oof["t"] >= lo
        if hi is not None:
            mask &= oof["t"] <= hi
        g = oof[mask]
        y, score = to_wrong(g["correct"], g["p_correct"])
        roc, pr = _auc_pair(y, score)
        n, ns = len(g), g["user_id"].nunique()
        out += [_row("B", name, "wrong_rate", y.mean(), n, ns),
                _row("B", name, "roc_auc", roc, n, ns),
                _row("B", name, "pr_auc", pr, n, ns)]
    return out


def eval_c(oof, cut_points=CUT_POINTS, n_boot=N_BOOT, seed=BOOT_SEED):
    """C: the rows with t == k at the fixed cut point, with a cluster bootstrap 95% confidence interval."""
    out = []
    for k in cut_points:
        g = oof[oof["t"] == k]
        y, score = to_wrong(g["correct"], g["p_correct"])
        roc, pr = _auc_pair(y, score)
        n, ns = len(g), g["user_id"].nunique()
        r_lo, r_hi, p_lo, p_hi, skipped = _cluster_bootstrap_ci(
            y, score, g["user_id"].to_numpy(), n_boot, seed)
        if skipped:
            print(f"[evaluate] cut point t={k}: {skipped}/{n_boot} resamples had only one class and were skipped")
        grp = f"t={k}"
        out += [_row("C", grp, "wrong_rate", y.mean(), n, ns),
                _row("C", grp, "roc_auc", roc, n, ns, lo=r_lo, hi=r_hi),
                _row("C", grp, "pr_auc", pr, n, ns, lo=p_lo, hi=p_hi)]
    return out


def evaluate(oof, thresholds, cut_points=CUT_POINTS, n_boot=N_BOOT, seed=BOOT_SEED):
    """Compute A + B + C and return a long-format table with aggregate numbers only (no student-level rows)."""
    rows = eval_a(oof, thresholds) + eval_b(oof) + eval_c(oof, cut_points, n_boot, seed)
    return pd.DataFrame(rows)


def per_fold_auc(oof) -> pd.Series:
    """ROC-AUC (wrong answer = positive) of the validation rows of each fold, for the paired differences."""
    return pd.Series({f: _auc_pair(*to_wrong(g["correct"], g["p_correct"]))[0]
                      for f, g in oof.groupby("fold")})


def per_fold_metric(oof, metric="roc_auc") -> pd.Series:
    """ROC-AUC or PR-AUC (wrong answer = positive) of the validation rows of each fold."""
    k = {"roc_auc": 0, "pr_auc": 1}[metric]
    return pd.Series({f: _auc_pair(*to_wrong(g["correct"], g["p_correct"]))[k] for f, g in oof.groupby("fold")})


def paired_delta_c(oof_old, oof_new, cut_points=CUT_POINTS, n_boot=N_BOOT, seed=BOOT_SEED, metric="roc_auc"):
    """Paired difference of C: delta = metric(new) - metric(old), with a 95% paired cluster bootstrap confidence interval.
    metric: default "roc_auc" (the column is still called delta_auc); "pr_auc" is also possible.

    In every resample of students, the AUCs of both models are computed on "the same resampled rows" and subtracted,
    so the correlation between the two models is preserved (more precise than subtracting the two separate intervals).
    """
    mi = {"roc_auc": 0, "pr_auc": 1}[metric]      # which value returned by _auc_pair to take
    a = oof_old.sort_values("order_id").reset_index(drop=True)
    b = oof_new.sort_values("order_id").reset_index(drop=True)
    assert a["order_id"].equals(b["order_id"]) and a["correct"].equals(b["correct"]), "The rows of the two OOF tables do not match"
    out = []
    for k in cut_points:
        mask = (a["t"] == k).to_numpy()
        y, s_old = to_wrong(a.loc[mask, "correct"], a.loc[mask, "p_correct"])
        _, s_new = to_wrong(b.loc[mask, "correct"], b.loc[mask, "p_correct"])
        codes, _ = pd.factorize(a.loc[mask, "user_id"].to_numpy())
        order = np.argsort(codes, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)
        rng = np.random.default_rng(seed)
        deltas, skipped = [], 0
        for _ in range(n_boot):
            idx = cluster_resample_indices(groups, rng)
            r_old = _auc_pair(y[idx], s_old[idx])[mi]
            r_new = _auc_pair(y[idx], s_new[idx])[mi]
            if np.isnan(r_old):
                skipped += 1
                continue
            deltas.append(r_new - r_old)
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        point = _auc_pair(y, s_new)[mi] - _auc_pair(y, s_old)[mi]
        out.append(dict(group=f"t={k}", delta_auc=point, ci_low=lo, ci_high=hi,
                        n_rows=int(mask.sum()), skipped=skipped))
    return pd.DataFrame(out)
