"""Basis for the estimate of the smoothing parameter m of item_diff (where skill 47 -> 5 and skill 311 -> 20 come from).

item_diff = (number correct + m * p_bar) / (number of answers + m); m is the "number of prior pseudo-answers" and is fixed, not tuned (a decided design parameter, see the "Protocol" section of README.md).
This script re-estimates m of each skill from the item correct rates of trainval, used only as a check, not to change m:

  * method of moments: the variance of the item correct rates = binomial sampling variance + the variance of the true item difficulty (tau2);
    solve for tau2, and a+b = p_bar(1-p_bar)/tau2 - 1 of the Beta prior is m.
  * MLE: assume the correct probability of each item follows Beta(a, b), the number of answers n and the number correct k follow a beta-binomial,
    maximize the log-likelihood directly, m = a + b.
  * In addition, the method of moments is recomputed for each of the 5 folds with the "training rows" (fold != k), to see whether m is stable.

Data range: only rows with role == "trainval" (30,516 rows). The first thing after loading is dropping the test rows,
confirmed with an assert; the 262 test students take no part in any statistic.
The output is aggregates only (one row per skill, one row per fold), with no student-level or item-level rows.

Usage (from the repository root):
    python3 src/report/check_smoothing_m.py
Output: prints the result and also stores it as results/01_preprocessing/smoothing_m_estimate.txt
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import betabinom

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # src/
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from features import MAIN_PATH, OUT_PATH  # noqa: E402
from features_r1 import ITEM_M  # noqa: E402

OUT_TXT = "results/01_preprocessing/smoothing_m_estimate.txt"
KEY = ["user_id", "skill_id", "order_id"]
N_TRAINVAL = 30516
SKILLS = ["47", "311"]


def assert_trainval_only(df: pd.DataFrame) -> None:
    """Guaranteed in the code: there are no test rows (fold of test = -1)."""
    assert (df["role"] == "trainval").all(), "contains rows with role != trainval (test must not be touched)"
    assert df["fold"].between(0, 4).all(), "fold is not in 0-4"


def load_trainval() -> pd.DataFrame:
    """Read features_r0.csv (role, fold) and main_s47_311.csv (problem_id), drop the test rows and return the rest.

    Note: features_r0.csv itself contains test rows, so it must be read first to filter by role; right after filtering only trainval is kept,
    and all later statistics are computed on the filtered data."""
    f = pd.read_csv(OUT_PATH, usecols=KEY + ["correct", "role", "fold"], dtype={"skill_id": str})
    m = pd.read_csv(MAIN_PATH, usecols=KEY + ["problem_id", "correct"], dtype={"skill_id": str})
    d = f.merge(m, on=KEY, validate="one_to_one", suffixes=("", "_m"))
    assert len(d) == 36048 and (d["correct"] == d["correct_m"]).all()
    tv = d[d["role"] == "trainval"].drop(columns="correct_m").reset_index(drop=True)
    del d, f, m
    assert_trainval_only(tv)
    assert len(tv) == N_TRAINVAL and tv["problem_id"].notna().all()
    return tv


def problem_counts(g: pd.DataFrame):
    """(number of answers n, number correct k) of each item."""
    s = g.groupby("problem_id")["correct"].agg(n="size", k="sum")
    return s["n"].to_numpy(float), s["k"].to_numpy(float)


def mom(n: np.ndarray, k: np.ndarray):
    """Method of moments: returns (p_bar, tau2, m). When tau2 <= 0, m cannot be estimated (returns NaN)."""
    pbar = k.sum() / n.sum()
    p = k / n
    # weighted variance of the item correct rates around p_bar - the variance expected from pure binomial sampling = the true variance of item difficulty, tau2
    tau2 = (n * (p - pbar) ** 2).sum() / n.sum() - pbar * (1 - pbar) * len(n) / n.sum()
    m = pbar * (1 - pbar) / tau2 - 1 if tau2 > 0 else np.nan
    return pbar, tau2, m


def mle(n: np.ndarray, k: np.ndarray, start):
    """Maximum likelihood of the beta-binomial (Nelder-Mead, searching over log(a), log(b)); returns ((a, b), whether it converged)."""
    nll = lambda th: -betabinom.logpmf(k, n, np.exp(th[0]), np.exp(th[1])).sum()
    r = minimize(nll, np.log(start), method="Nelder-Mead",
                 options=dict(xatol=1e-8, fatol=1e-10, maxiter=5000))
    return np.exp(r.x), bool(r.success)


def estimate(tv: pd.DataFrame):
    """Returns (overall estimate table per skill, method-of-moments table per fold). The data passed in must be trainval only."""
    assert_trainval_only(tv)
    rows = []
    for s in SKILLS:
        n, k = problem_counts(tv[tv["skill_id"] == s])
        pbar, tau2, mm = mom(n, k)
        (a, b), ok = mle(n, k, (pbar * 5, (1 - pbar) * 5))
        rows.append(dict(skill=s, n_rows=int(n.sum()), n_problems=len(n), p_bar=pbar, tau2=tau2,
                         m_moments=mm, m_MLE=a + b, a=a, b=b, mle_converged=ok,
                         m_adopted=ITEM_M[s]))
    overall = pd.DataFrame(rows)

    out = []
    for kf in range(5):
        r = dict(fold=kf)
        for s in SKILLS:
            n, k = problem_counts(tv[(tv["fold"] != kf) & (tv["skill_id"] == s)])
            _, tau2, mm = mom(n, k)
            r[f"m_{s}"], r[f"tau2_{s}"] = mm, tau2
        out.append(r)
    return overall, pd.DataFrame(out)


def main() -> None:
    tv = load_trainval()
    overall, per_fold = estimate(tv)
    lines = []
    lines.append("=== re-estimation of the smoothing parameter m of item_diff (trainval only) ===")
    lines.append(f"input rows: role == trainval, {len(tv):,} rows in total (skill 47: {(tv.skill_id == '47').sum():,}; "
                 f"skill 311: {(tv.skill_id == '311').sum():,}); fold 0-4; test rows were dropped, asserted in the code.")
    lines.append("\noverall per skill (all trainval rows):")
    lines.append(overall.round(4).to_string(index=False))
    lines.append("\neach fold: recompute the method of moments with the training rows (fold != k)")
    lines.append(per_fold.round(4).to_string(index=False))
    lines.append(per_fold.drop(columns="fold").agg(["mean", "std", "min", "max"]).round(4).to_string())
    lines.append("\ncurrently adopted: " + ", ".join(f"skill {s} -> m = {ITEM_M[s]}" for s in SKILLS)
                 + " (fixed, not tuned; this script only reports the re-estimated numbers and does not change m).")
    text = "\n".join(lines)
    print(text)
    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
