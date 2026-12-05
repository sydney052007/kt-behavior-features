"""5-fold cross-validation (uses the fold column of split_users.csv; never re-splits). Shared by R0 and R1.

Only rows with role == "trainval" are accepted; any test row makes the code fail immediately.
"""
from collections import namedtuple

import numpy as np
import pandas as pd

from evaluate import select_threshold

N_FOLDS = 5
# oof: predictions for the validation rows (student-level data; may only be stored under data/interim)
# thresholds: {fold: threshold}, chosen from that fold's training rows
# fold_users: {fold: (training students, validation students)}, for tests only; never written out
# models: the model trained in each fold (for coefficients and checks)
CVResult = namedtuple("CVResult", ["oof", "thresholds", "fold_users", "models"])


def run_cv(df, features, make_model, feature_builder=None) -> CVResult:
    """For each fold f: train on fold != f, predict fold == f, then merge into the OOF table.

    make_model: takes no arguments and returns a new sklearn classifier (every fold needs a fresh model).
    feature_builder: optional, (train, val) -> (train_feat, val_feat, ...).
        Features that need training-set statistics (R0d / R1) are computed with it once inside each fold;
        if it is not given, the ready-made feature columns of df are used (R0).
    """
    # Never touch test: the input may not contain test rows, and fold must be 0-4
    assert (df["role"] == "trainval").all(), "Input contains rows with role != trainval (test must not be touched)"
    assert set(df["fold"].unique()) == set(range(N_FOLDS)), "fold must be exactly 0-4"

    oof_parts, thresholds, fold_users, models = [], {}, {}, []
    for f in range(N_FOLDS):
        train = df[df["fold"] != f]
        val = df[df["fold"] == f]

        # A student may not be in both training and validation (rows of both skills are in the same fold)
        tr_users, va_users = set(train["user_id"]), set(val["user_id"])
        assert tr_users.isdisjoint(va_users), f"fold {f}: training and validation students overlap"
        fold_users[f] = (tr_users, va_users)

        if feature_builder is None:
            train_x, val_x = train, val
        else:
            train_x, val_x = feature_builder(train, val)[:2]
            assert train_x.index.equals(train.index) and val_x.index.equals(val.index)

        model = make_model()
        model.fit(train_x[features], train["correct"])
        models.append(model)
        classes = list(model.classes_)
        col = classes.index(1)                                # the P(correct) column

        # Training-row predictions are only used to choose the threshold (maximum F1); they are not saved
        p_train = model.predict_proba(train_x[features])[:, col]
        thresholds[f] = select_threshold(train["correct"].to_numpy(), p_train)

        part = val[["user_id", "skill_id", "order_id", "t", "fold", "correct"]].copy()
        part["p_correct"] = model.predict_proba(val_x[features])[:, col]
        oof_parts.append(part)

    oof = pd.concat(oof_parts, ignore_index=True)
    # The OOF table must cover every row exactly once
    assert len(oof) == len(df) and oof["order_id"].is_unique
    assert set(oof["order_id"]) == set(df["order_id"])
    return CVResult(oof, thresholds, fold_users, models)
