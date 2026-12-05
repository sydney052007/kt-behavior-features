"""W1 EDA (A): reproduce the subset numbers, first_action, the definition of correct, order/opportunity.
Prints aggregate statistics only."""
import pandas as pd, numpy as np
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)

c = pd.read_csv("data/interim/corrected_s47_311.csv", low_memory=False)
c["skill_id"] = c["skill_id"].astype(str)
print("== 0. Subset overview (corrected version, all rows containing 47/311) ==", len(c))
print("order_id duplicates:", c.order_id.duplicated().sum(), "| fully duplicated rows:", c.duplicated().sum())
print("original values:\n", c.groupby(["skill_id", "original"]).size().unstack(fill_value=0).to_string())

T = c[(c.original == 1) & (~c.skill_id.str.contains("_"))].copy()
print("\n== 0b. Reproduce the subset numbers (single skill, original==1) ==")
g = T.groupby("skill_id")
print(pd.DataFrame({"students": g.user_id.nunique(), "rows": g.size(),
                    "schools": g.school_id.nunique(), "classes": g.student_class_id.nunique(),
                    "teachers": g.teacher_id.nunique(), "assign": g.assignment_id.nunique(),
                    "seq_ids": g.sequence_id.nunique(), "problems": g.problem_id.nunique(),
                    "wrong": (1 - g.correct.mean()).round(3)}).to_string())
print("total rows", len(T), "| students who did both skills:",
      len(set(T[T.skill_id=="47"].user_id) & set(T[T.skill_id=="311"].user_id)),
      "| all students", T.user_id.nunique())

print("\n== 1. Definition of correct: relation to attempt_count / hint_count / first_action (target rows) ==")
print("correct x attempt_count:\n", pd.crosstab(T.attempt_count.clip(upper=4), T.correct).to_string())
print("correct x (hint_count>0):\n", pd.crosstab(T.hint_count > 0, T.correct).to_string())
print("\n== 2. first_action (target rows, both skills) ==")
print(T.first_action.value_counts(dropna=False).to_string())
print("first_action x correct:\n", pd.crosstab(T.first_action, T.correct, dropna=False).to_string())
print("first_action x hint_count>0:\n", pd.crosstab(T.first_action, T.hint_count > 0).to_string())
print("first_action x attempt_count(clip 4):\n", pd.crosstab(T.first_action, T.attempt_count.clip(upper=4)).to_string())
print("first_action x bottom_hint:\n", pd.crosstab(T.first_action, T.bottom_hint.fillna(-1)).to_string())
print("rows with hint_count>0 but first_action==0:", ((T.hint_count > 0) & (T.first_action == 0)).sum())
print("hint_total distribution (top entries):\n", T.hint_total.value_counts().head(6).to_string())
print("hint_count distribution:\n", T.hint_count.clip(upper=5).value_counts().sort_index().to_string())
print("ms_first_response: missing", T.ms_first_response.isna().sum(), "| <=0", (T.ms_first_response <= 0).sum(),
      "| >1h", (T.ms_first_response > 3.6e6).sum())
print(T.ms_first_response.quantile([.01, .25, .5, .75, .95, .99]).round(0).to_string())

print("\n== 3. Order: order_id vs opportunity_original ==")
T = T.sort_values(["user_id", "skill_id", "order_id"])
T["rank_in_seq"] = T.groupby(["user_id", "skill_id"]).cumcount() + 1
print("opportunity_original == rank sorted by order_id:", (T.opportunity_original == T.rank_in_seq).mean().round(4))
d = (T.opportunity_original - T.rank_in_seq)
print("distribution of differences:\n", d.describe().round(2).to_string())
print("distribution of opportunity_original in the first row (first row of a sequence):\n",
      T[T.rank_in_seq == 1].opportunity_original.clip(upper=5).value_counts().sort_index().to_string())
# when sorting by opportunity_original itself, is order_id monotonic
T2 = T.sort_values(["user_id", "skill_id", "opportunity_original", "order_id"])
bad = T2.groupby(["user_id", "skill_id"]).order_id.apply(lambda s: (s.diff().dropna() < 0).sum())
print("total number of order_id regressions when sorting by opportunity_original:", int(bad.sum()),
      "| sequences involved:", int((bad > 0).sum()), "/", len(bad))
print("rows where opportunity_original is repeated (same value in the same sequence):",
      T.duplicated(["user_id", "skill_id", "opportunity_original"]).sum())
print("opportunity_original missing:", T.opportunity_original.isna().sum())
# is the sequence contiguous in order_id (no rows of the student's other skills in between)
allc = c.sort_values(["user_id", "order_id"])
allc["blk"] = (allc.skill_id != allc.groupby("user_id").skill_id.shift()).cumsum()
runs = allc.groupby(["user_id", "skill_id"]).blk.nunique()
print("number of segments a student-skill sequence is cut into by other rows (including scaffolding rows; distribution of segment counts):\n", runs.value_counts().sort_index().to_string())
