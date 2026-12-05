"""5-fold results of R0 + LR (W2). Uses only trainval students; test is never touched.

    python3 src/experiments/lr/run_r0_lr.py
Outputs:
    data/interim/oof_r0_lr.csv   OOF predictions (student level, not in git)
    results/02_analysis/r0_lr_cv.csv         summary table (aggregate numbers only)
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # src/
import _setup_path  # noqa: F401,E402  # add every subfolder of src/ to the import path
from cv import run_cv  # noqa: E402
from evaluate import evaluate  # noqa: E402
from features import OUT_PATH, R0_FEATURES  # noqa: E402

OOF_PATH = "data/interim/oof_r0_lr.csv"
RESULT_PATH = "results/02_analysis/r0_lr_cv.csv"


def make_model():
    # No regularization for the R0 LR: C=np.inf is equivalent to penalty=None, but does not trigger the deprecation warning of sklearn 1.8 and later
    return LogisticRegression(C=np.inf, max_iter=1000)


def main() -> None:
    df = pd.read_csv(OUT_PATH, dtype={"skill_id": str})
    n_test = int((df["role"] == "test").sum())
    df = df[df["role"] == "trainval"].reset_index(drop=True)   # explicitly drop the test rows
    print(f"[r0_lr] dropped {n_test:,} test rows; using {len(df):,} trainval rows")
    assert (df["role"] == "trainval").all() and df["fold"].between(0, 4).all()

    res = run_cv(df, R0_FEATURES, make_model)
    res.oof.to_csv(OOF_PATH, index=False)
    print(f"[r0_lr] OOF saved to {OOF_PATH} ({len(res.oof):,} rows)")

    table = evaluate(res.oof, res.thresholds)
    table.to_csv(RESULT_PATH, index=False)

    pd.set_option("display.width", 200)
    print("\n" + table.round(4).to_string(index=False))
    print(f"\n[r0_lr] summary table saved to {RESULT_PATH}")


if __name__ == "__main__":
    main()
