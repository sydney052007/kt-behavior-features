"""W1 EDA (B): mastery rule, position, first question, multi-skill, scaffolding questions, opportunity inconsistency. Aggregates only."""
import pandas as pd, numpy as np
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)

c = pd.read_csv("data/interim/corrected_s47_311.csv", low_memory=False)
c["skill_id"] = c["skill_id"].astype(str)
T = c[(c.original == 1) & (~c.skill_id.str.contains("_"))].sort_values(["user_id", "skill_id", "order_id"]).copy()
T["pos"] = T.groupby(["user_id", "skill_id"]).cumcount() + 1
T["L"] = T.groupby(["user_id", "skill_id"]).pos.transform("max")
T["wrong"] = 1 - T.correct

# run of consecutive corrects ending at each row
def run_len(s):
    out, r = [], 0
    for v in s:
        r = r + 1 if v == 1 else 0
        out.append(r)
    return out
T["run"] = T.groupby(["user_id", "skill_id"]).correct.transform(lambda s: pd.Series(run_len(s.values), index=s.index))

seq = T.groupby(["user_id", "skill_id"]).agg(L=("pos", "max"), end_run=("run", "last"), max_run=("run", "max"))
first3 = T[T.run >= 3].groupby(["user_id", "skill_id"]).pos.min().rename("first3")
seq = seq.join(first3)
seq["rows_after_first3"] = seq.L - seq.first3
print("== 1. Mastery rule (single skill, original==1, sequence = student x skill) ==")
print("number of sequences:", len(seq))
print("distribution of the trailing run of correct answers end_run:\n", seq.end_run.clip(upper=6).value_counts(normalize=True).sort_index().round(3).to_string())
print("sequences that ever had >=3 correct in a row:", seq.first3.notna().mean().round(3),
      "| of these, sequences that kept answering after the first 3-in-a-row (rows_after_first3>0):", (seq.rows_after_first3 > 0).sum(),
      "(share of all 3-in-a-row sequences", ((seq.rows_after_first3 > 0).sum() / seq.first3.notna().sum()).round(3), ")")
print("distribution of the number of rows continuing after 3 in a row (only >0):\n", seq[seq.rows_after_first3 > 0].rows_after_first3.describe().round(1).to_string())
print("distribution of the longest run max_run:\n", seq.max_run.clip(upper=6).value_counts().sort_index().to_string())
print("sequences that never reached 3 in a row (stopped without mastery):", int((seq.first3.isna()).sum()), "; their length distribution:\n",
      seq[seq.first3.isna()].L.describe().round(1).to_string())
print("counts of sequence length L (1-25):\n", seq.L.clip(upper=25).value_counts().sort_index().to_string())
# share of sequences whose length is exactly = first3 (the sequence ends at the 3-in-a-row question)
print("L == first3 (the first 3-in-a-row is the last question), share of 3-in-a-row sequences:",
      (seq.L == seq.first3).sum() / seq.first3.notna().sum())
for k in (11, 6):
    sub = seq[seq.L >= k]
    # whether a 3-in-a-row already appeared within the first k-1 questions
    pre = T[(T.pos <= k - 1)].merge(sub.reset_index()[["user_id", "skill_id"]], on=["user_id", "skill_id"])
    has3 = pre.groupby(["user_id", "skill_id"]).run.max().ge(3)
    print(f"sequences with L>={k}: {len(sub)}; of these, sequences with a 3-in-a-row within the first {k-1} questions: {int(has3.sum())}")

print("\n== 1b. Position vs wrong rate (single-skill target rows) ==")
bins = pd.cut(T.pos, [0, 1, 4, 10, 10**6], labels=["1", "2-4", "5-10", "11+"])
print(T.groupby(bins, observed=True).agg(rows=("wrong", "size"), wrong=("wrong", "mean")).round(3).to_string())
for k in (11, 6):
    r = T[(T.pos == k)]
    print(f"row {k} (sequence length>={k}): n={len(r)}, wrong rate={r.wrong.mean():.3f}; "
          f"wrong rate of all rows of the same sequences={T[T.L>=k].wrong.mean():.3f}; all rows={T.wrong.mean():.3f}")
print("wrong rate by pos 1..15:\n", T[T.pos <= 15].groupby("pos").wrong.mean().round(3).to_string())

print("\n== 2. The first question has no history ==")
print("rows with pos==1:", (T.pos == 1).sum(), f"= {(T.pos==1).mean():.3f} of the target rows; wrong rate", T[T.pos==1].wrong.mean().round(3))
print("sequences with L==1:", int((seq.L == 1).sum()), f" ({(seq.L==1).mean():.3f}); L<=2: {(seq.L<=2).mean():.3f}")
# whether there are scaffolding / multi-skill rows before the first row (history exists but was filtered out by us)
allr = c.sort_values(["user_id", "order_id"]).copy()
firsts = T[T.pos == 1][["user_id", "skill_id", "order_id"]].rename(columns={"order_id": "o1"})
m = allr.merge(firsts, on="user_id")
m = m[(m.skill_id_x if "skill_id_x" in m else m.skill_id) is not None] if False else m
prior = m[m.order_id < m.o1]
sk = "skill_id_x" if "skill_id_x" in prior else "skill_id"
print("sequences where the same student has >0 other rows (any skill) within the 47/311 range before the first row:",
      prior.groupby(["user_id", "skill_id_y" if "skill_id_y" in prior else "skill_id"]).size().shape[0], "/", len(firsts))

print("\n== 3. Multi-skill rows ==")
M = c[c.skill_id.str.contains("_")]
print("multi-skill rows containing 47/311:", len(M), M.skill_id.value_counts().to_dict(), "| original:", M.original.value_counts().to_dict())
us = set(M.user_id)
for k in ("47", "311"):
    ss = T[(T.skill_id == k) & T.user_id.isin(us)]
    print(f"  rows of these students in the single skill {k}: {len(ss)}")
print("  share of multi-skill rows among (single + multi-skill) target rows:", len(M) / (len(T) + len(M)))

print("\n== 4. Scaffolding questions (original==0) ==")
S = c[c.original == 0]
print(S.groupby("skill_id").size().to_dict(), "| student x skill sequences with scaffolding:", S.groupby(["user_id", "skill_id"]).ngroups)
allr = c.sort_values(["user_id", "order_id"]).reset_index(drop=True)
allr["prev_orig"] = allr.groupby("user_id").original.shift()
allr["prev_correct"] = allr.groupby("user_id").correct.shift()
allr["prev_fa"] = allr.groupby("user_id").first_action.shift()
sc = allr[allr.original == 0]
print("row before a scaffolding row (same student, by order_id): original=1 and wrong:", ((sc.prev_orig == 1) & (sc.prev_correct == 0)).mean().round(3),
      "| original=0 (consecutive scaffolding):", (sc.prev_orig == 0).mean().round(3),
      "| original=1 and correct:", ((sc.prev_orig == 1) & (sc.prev_correct == 1)).mean().round(3))
print("distribution of correct in scaffolding rows:", sc.correct.value_counts().to_dict())
print("first_action by skill (target rows):\n", pd.crosstab(T.skill_id, T.first_action).to_string())
main = allr[allr.original == 1].copy()
main["next_orig"] = allr.groupby("user_id").original.shift(-1).loc[main.index]
main["next_user_same"] = True
print("share of main questions immediately followed by a scaffolding row, by first_action:\n", main.groupby("first_action").next_orig.apply(lambda s: (s == 0).mean()).round(3).to_string())
print("share of main questions immediately followed by a scaffolding row, by correct:\n", main.groupby("correct").next_orig.apply(lambda s: (s == 0).mean()).round(3).to_string())

print("\n== 5. opportunity_original inconsistent with the order_id rank ==")
T["gap"] = T.opportunity_original - T.pos
mis = T[T.gap != 0]
print("inconsistent rows:", len(mis), "| sequences involved:", mis.groupby(["user_id", "skill_id"]).ngroups, "| by skill:", mis.skill_id.value_counts().to_dict())
print("quantiles of gap (inconsistent rows):\n", mis.gap.describe().round(1).to_string())
sq = T.groupby(["user_id", "skill_id"]).gap.agg(["min", "max"])
print("is the gap within a sequence monotonically non-decreasing?", (T.groupby(["user_id", "skill_id"]).gap.apply(lambda s: s.diff().dropna().ge(0).all())).mean().round(4))
print("sequences whose gap at the first row is != 0:", int((T[T.pos == 1].gap != 0).sum()))
