"""W1: split the test set and 5 folds by student. Prints aggregates only; the student lookup table is stored in data/interim/ (not in git).

Rules:
  1. Grouping unit = user_id; skills 47 and 311 are split together (443 students did both skills).
  2. First hold out 15% of the students as test (run only once at the end); the other 85% get a 5-fold GroupKFold.
  3. The random seed is fixed at SEED; the seed is never changed to make some score look better.
  4. Test is drawn by stratified sampling on "bins of each student's total number of questions", so that drawing a few students with 100+ questions does not skew the row share.
     Stratification uses only the number of questions, not correctness.
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, GroupKFold

SEED = 42
OUT = "data/interim/split_users.csv"
# Once the split exists it is the baseline of the whole project and must not be overwritten by accident (different scikit-learn versions may split differently)
if os.path.exists(OUT) and "--force" not in sys.argv:
    sys.exit(f"{OUT} already exists; stopping to avoid overwriting the existing split. To really re-split, pass --force.")
TEST_FRAC = 0.15
N_FOLDS = 5

m = pd.read_csv("data/interim/main_s47_311.csv", low_memory=False)
m["skill_id"] = m["skill_id"].astype(str)
users = m.groupby("user_id").size().rename("n_rows").reset_index()
users["bin"] = pd.qcut(users["n_rows"], 5, labels=False, duplicates="drop")

# ---- 1. test ----
trainval_u, test_u = train_test_split(users["user_id"], test_size=TEST_FRAC,
                                      stratify=users["bin"], random_state=SEED)
users["role"] = np.where(users["user_id"].isin(set(test_u)), "test", "trainval")
users["fold"] = -1

# ---- 2. The other students get a 5-fold split (grouped by student; one group per student) ----
tv = users[users.role == "trainval"].reset_index(drop=True)
gkf = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
for f, (_, va_idx) in enumerate(gkf.split(tv, groups=tv["user_id"])):
    tv.loc[va_idx, "fold"] = f
users = users.drop(columns="fold").merge(tv[["user_id", "fold"]], on="user_id", how="left")
users["fold"] = users["fold"].fillna(-1).astype(int)
users[["user_id", "role", "fold"]].to_csv(OUT, index=False)

# ---- 3. Verification and summary ----
d = m.merge(users[["user_id", "role", "fold"]], on="user_id")
d["wrong"] = 1 - d["correct"]
seq = d.groupby(["user_id", "skill_id"]).size().rename("L").reset_index().merge(users[["user_id", "role", "fold"]], on="user_id")
print(f"SEED={SEED}  test={TEST_FRAC}  folds={N_FOLDS}")
# (a) Each student has exactly one role; test and fold do not intersect; folds are disjoint and cover all of trainval
assert users["user_id"].is_unique
assert set(users[users.role == "test"].user_id).isdisjoint(set(users[users.role == "trainval"].user_id))
assert (users[users.role == "trainval"].fold.between(0, N_FOLDS - 1)).all()
assert (users[users.role == "test"].fold == -1).all()
assert len(d) == len(m) and d["role"].notna().all()
# Students who did both skills are not split: each student has only one role / fold
assert d.groupby("user_id")[["role", "fold"]].nunique().max().max() == 1
print("Check passed: each student belongs to exactly one role; test and trainval students do not intersect; students who did both skills were not split")

tot_u, tot_r = users.user_id.nunique(), len(d)
t = d[d.role == "test"]
print(f"\n[test] students {t.user_id.nunique()} ({t.user_id.nunique()/tot_u:.1%}) rows {len(t):,} ({len(t)/tot_r:.1%}) wrong rate {t.wrong.mean():.3f}")
for k in ("47", "311"):
    a = d[d.skill_id == k]; b = t[t.skill_id == k]
    print(f"  skill {k}: test students {b.user_id.nunique()}/{a.user_id.nunique()} ({b.user_id.nunique()/a.user_id.nunique():.1%}) rows {len(b):,}/{len(a):,} ({len(b)/len(a):.1%})")
print("\n[5-fold] (within trainval)")
tv_d = d[d.role == "trainval"]
rows = []
for f in range(N_FOLDS):
    g = tv_d[tv_d.fold == f]; s = seq[(seq.role == "trainval") & (seq.fold == f)]
    rows.append({"fold": f, "students": g.user_id.nunique(), "rows": len(g), "wrong_rate": round(g.wrong.mean(), 3),
                 "sequences": len(s), "sequences>=6": int((s.L >= 6).sum()), "sequences>=11": int((s.L >= 11).sum()),
                 "rows47": int((g.skill_id == "47").sum()), "rows311": int((g.skill_id == "311").sum())})
print(pd.DataFrame(rows).to_string(index=False))
print("\nfold max/min number of rows =", round(max(r["rows"] for r in rows) / min(r["rows"] for r in rows), 2),
      "| wrong-rate range", min(r["wrong_rate"] for r in rows), "–", max(r["wrong_rate"] for r in rows))
print(f"test sequences {len(seq[seq.role=='test'])}, of which >=6: {int((seq[seq.role=='test'].L>=6).sum())}, >=11: {int((seq[seq.role=='test'].L>=11).sum())}")
print("trainval rows", len(tv_d), "wrong rate", round(tv_d.wrong.mean(), 3), "| overall wrong rate", round(d.wrong.mean(), 3))
